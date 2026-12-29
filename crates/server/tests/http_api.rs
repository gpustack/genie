//! CPU-only protocol tests over a scripted fake engine.
//!
//! These prove the HTTP surface: response shapes, validation, the SSE
//! framing, tool-call mapping, disconnect cancellation, the backpressure
//! bound, and bounded shutdown. They do not prove real model behaviour or
//! GPU cancellation; the engine here is a fake, and real-engine
//! verification belongs to the engine owner.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::Request as HttpRequest;
use http_body_util::BodyExt;
use serde_json::{json, Value};
use server::api::Shared;
use server::engine::{
    CancelToken, ContentPart, Engine, EngineError, EngineErrorKind, FinishReason, GenerateParams,
    Job, Overloaded, Role, SamplingDefaults, StreamEvent, Usage,
};
use server::serve::{self, ServeConfig};
use server::Limits;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio_util::sync::CancellationToken;
use tower::ServiceExt;

const MODEL: &str = "test-model";

fn base_body() -> String {
    json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}]}).to_string()
}

/// A body whose answer is prose rather than reasoning.
///
/// The generation template opens `<think>`, so a request that does not turn
/// thinking off starts its output inside reasoning. A fixture that feeds
/// prose or a native tool marker therefore has to say which side it is
/// feeding: `base_body` on its own would deliver both as reasoning, where a
/// tool marker is never a call and a truncated block is never malformed.
fn prose_body() -> String {
    base_body().replace(r#""messages":"#, r#""enable_thinking":false,"messages":"#)
}

fn neutral_defaults() -> SamplingDefaults {
    SamplingDefaults {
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

/// What a driven job emits next, fed by the test.
enum Driven {
    Delta(String),
    Finish(FinishReason, Usage),
}

/// One accepted job's script.
enum JobSpec {
    Fixed(VecDeque<StreamEvent>),
    Driven {
        receiver: mpsc::Receiver<Driven>,
        admitted: bool,
    },
    Blocked {
        admitted: bool,
    },
    /// Blocks before emitting `Admitted` until `self.cancel` is raised.
    BlockedAdmission,
    /// First event returned is `Err(EngineError)`; the job ends
    /// after the failure, regardless of any further events queued.
    FailFirst(EngineError),
    /// The events are emitted in order; on the call after the last
    /// event, the failure is returned. Lets a test pin the visual
    /// preflight's "Delta, then failure" sequence, which must NOT
    /// become a 400 because the preflight only inspects the first
    /// event.
    FailAfter(VecDeque<StreamEvent>, EngineError),
    /// Internal arm: a `FailAfter` whose queue has been drained.
    /// The next call returns the failure once and the job ends.
    FixedFailure(EngineError),
}

#[derive(Default)]
struct FakeState {
    cancel_seen: AtomicBool,
    pulled: AtomicUsize,
    active: AtomicUsize,
}

struct FakeEngine {
    specs: Mutex<VecDeque<JobSpec>>,
    state: Arc<FakeState>,
    last_params: Mutex<Option<GenerateParams>>,
    context: usize,
}

impl FakeEngine {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            specs: Mutex::new(VecDeque::new()),
            state: Arc::new(FakeState::default()),
            last_params: Mutex::new(None),
            context: 64,
        })
    }

    fn push_fixed(&self, events: Vec<StreamEvent>) -> &Self {
        self.specs
            .lock()
            .unwrap()
            .push_back(JobSpec::Fixed(events.into_iter().collect()));
        self
    }

    fn push_driven(&self) -> mpsc::Sender<Driven> {
        let (sender, receiver) = mpsc::channel();
        self.specs.lock().unwrap().push_back(JobSpec::Driven {
            receiver,
            admitted: false,
        });
        sender
    }

    fn push_blocked(&self) -> &Self {
        self.specs
            .lock()
            .unwrap()
            .push_back(JobSpec::Blocked { admitted: false });
        self
    }

    fn push_blocked_admission(&self) -> &Self {
        self.specs
            .lock()
            .unwrap()
            .push_back(JobSpec::BlockedAdmission);
        self
    }

    fn push_failure_first(&self, failure: EngineError) -> &Self {
        self.specs
            .lock()
            .unwrap()
            .push_back(JobSpec::FailFirst(failure));
        self
    }

    fn push_failure_after(&self, events: Vec<StreamEvent>, failure: EngineError) -> &Self {
        self.specs
            .lock()
            .unwrap()
            .push_back(JobSpec::FailAfter(events.into_iter().collect(), failure));
        self
    }

    fn cancel_seen(&self) -> bool {
        self.state.cancel_seen.load(Ordering::SeqCst)
    }

    fn pulled(&self) -> usize {
        self.state.pulled.load(Ordering::SeqCst)
    }

    fn idle(&self) -> bool {
        self.state.active.load(Ordering::SeqCst) == 0
    }

    fn last_params(&self) -> Option<GenerateParams> {
        self.last_params.lock().unwrap().clone()
    }
}

impl Engine for FakeEngine {
    fn submit(
        &self,
        params: GenerateParams,
        cancel: CancelToken,
    ) -> Result<Box<dyn Job + Send>, Overloaded> {
        let spec = self.specs.lock().unwrap().pop_front();
        let Some(spec) = spec else {
            return Err(Overloaded);
        };
        *self.last_params.lock().unwrap() = Some(params);
        self.state.active.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(FakeJob {
            spec: Some(spec),
            cancel,
            state: self.state.clone(),
            ended: false,
        }))
    }

    fn sampling_defaults(&self) -> SamplingDefaults {
        neutral_defaults()
    }

    fn context_size(&self) -> usize {
        self.context
    }
}

struct FakeJob {
    spec: Option<JobSpec>,
    cancel: CancelToken,
    state: Arc<FakeState>,
    /// Whether the execution slot has already been given back. Set by `end`
    /// and by `drop`, never by both for one job.
    ended: bool,
}

impl FakeJob {
    fn end(&mut self) {
        if self.ended {
            return;
        }
        self.ended = true;
        self.state.active.fetch_sub(1, Ordering::SeqCst);
    }

    fn refused(&mut self) -> EngineError {
        self.state.cancel_seen.store(true, Ordering::SeqCst);
        self.end();
        EngineError {
            kind: EngineErrorKind::Cancelled,
            message: "cancelled".to_string(),
        }
    }
}

impl Drop for FakeJob {
    fn drop(&mut self) {
        // The producer drops the job the moment it stops reading, and a
        // disconnect is exactly that: the producer sets the cancel token on
        // its way out and never calls `next_event` again. Without this the
        // cancellation is never observed and the slot is never given back,
        // so a disconnect looks like a hang instead of a cancelled request.
        if self.cancel.load(Ordering::SeqCst) {
            self.state.cancel_seen.store(true, Ordering::SeqCst);
        }
        self.end();
    }
}

impl Job for FakeJob {
    fn next_event(&mut self) -> Result<Option<StreamEvent>, EngineError> {
        self.state.pulled.fetch_add(1, Ordering::SeqCst);
        if self.cancel.load(Ordering::SeqCst) {
            return Err(self.refused());
        }
        match self.spec.take().expect("next_event after the job ended") {
            JobSpec::Fixed(mut events) => {
                let event = events.pop_front();
                let exhausted = events.is_empty();
                // Kept even once empty. A caller that asks again after the
                // end has to get the end, not a panic: that is what a real
                // engine returns, and it is what the producer turns into a
                // stream that failed for lack of a finish event.
                self.spec = Some(JobSpec::Fixed(events));
                if exhausted {
                    self.end();
                }
                Ok(event)
            }
            JobSpec::Driven { receiver, admitted } => {
                if !admitted {
                    self.spec = Some(JobSpec::Driven {
                        receiver,
                        admitted: true,
                    });
                    return Ok(Some(StreamEvent::Admitted));
                }
                // `recv` alone never returns on a cancel, because the cancel
                // token lives beside the queue and not in it. Polled, so a
                // request that is cancelled while the test has nothing to
                // send still ends.
                let next: Option<Driven> = loop {
                    if self.cancel.load(Ordering::SeqCst) {
                        return Err(self.refused());
                    }
                    match receiver.recv_timeout(Duration::from_millis(5)) {
                        Ok(event) => break Some(event),
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => break None,
                    }
                };
                match next {
                    Some(Driven::Delta(text)) => {
                        self.spec = Some(JobSpec::Driven {
                            receiver,
                            admitted: true,
                        });
                        Ok(Some(StreamEvent::Delta(text)))
                    }
                    Some(Driven::Finish(reason, usage)) => {
                        self.end();
                        Ok(Some(StreamEvent::Finished { reason, usage }))
                    }
                    None => {
                        self.end();
                        Err(EngineError {
                            kind: EngineErrorKind::Cancelled,
                            message: "the driven stream closed".to_string(),
                        })
                    }
                }
            }
            JobSpec::Blocked { admitted } => {
                if !admitted {
                    self.spec = Some(JobSpec::Blocked { admitted: true });
                    return Ok(Some(StreamEvent::Admitted));
                }
                self.spec = Some(JobSpec::Blocked { admitted: true });
                loop {
                    if self.cancel.load(Ordering::SeqCst) {
                        return Err(self.refused());
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
            JobSpec::BlockedAdmission => {
                self.spec = Some(JobSpec::BlockedAdmission);
                loop {
                    if self.cancel.load(Ordering::SeqCst) {
                        return Err(self.refused());
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
            JobSpec::FailFirst(failure) => {
                self.end();
                Err(failure)
            }
            JobSpec::FailAfter(mut events, failure) => {
                let event = events.pop_front();
                if events.is_empty() {
                    // Last queued event has just been delivered; the
                    // next call returns the failure.
                    self.end();
                    self.spec = Some(JobSpec::FixedFailure(failure));
                } else {
                    self.spec = Some(JobSpec::FailAfter(events, failure));
                }
                Ok(event)
            }
            JobSpec::FixedFailure(failure) => {
                self.end();
                Err(failure)
            }
        }
    }
}

/// Bind and run a server in the background; the handle is for shutdown.
async fn spawn_server(
    engine: Arc<dyn Engine>,
    limits: Limits,
) -> (
    std::net::SocketAddr,
    CancellationToken,
    tokio::task::JoinHandle<()>,
) {
    let config = ServeConfig {
        host: "127.0.0.1".to_string(),
        port: 0,
        model_id: MODEL.to_string(),
        limits,
    };
    let bound = serve::bind(engine, &config).await.expect("bind must work");
    let addr = bound.addr;
    let token = CancellationToken::new();
    let run_token = token.clone();
    let handle = tokio::spawn(async move {
        serve::run(bound, run_token).await;
    });
    (addr, token, handle)
}

async fn connect(addr: std::net::SocketAddr) -> TcpStream {
    loop {
        match TcpStream::connect(addr).await {
            Ok(stream) => return stream,
            Err(_) => tokio::time::sleep(Duration::from_millis(20)).await,
        }
    }
}

fn post_bytes(body: &str, stream: bool) -> String {
    request_bytes(body, stream, true)
}

/// A request that asks for the connection to stay open.
///
/// HTTP/1.1 keeps a connection alive by default. A request that says
/// `Connection: close` asks the server to close the connection after the
/// response, which is the opposite of what a test that serves two
/// requests over one connection needs.
fn post_bytes_keeping_alive(body: &str, stream: bool) -> String {
    request_bytes(body, stream, false)
}

fn request_bytes(body: &str, stream: bool, close: bool) -> String {
    let mut body_value = serde_json::from_str::<Value>(body).unwrap();
    body_value["stream"] = json!(stream);
    let raw = body_value.to_string();
    let connection = if close { "Connection: close\r\n" } else { "" };
    format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\n{connection}\r\n{raw}",
        raw.len()
    )
}

async fn read_head_raw(stream: &mut TcpStream) -> (u16, usize, String) {
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        tokio::time::timeout(Duration::from_secs(10), stream.read(&mut byte))
            .await
            .expect("reading the response head must not time out")
            .expect("the response head must be readable");
        head.push(byte[0]);
        if head.ends_with(b"\r\n\r\n") {
            break;
        }
    }
    let head = String::from_utf8_lossy(&head).to_string();
    let status: u16 = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .expect("a status line");
    let length: usize = head
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse().ok())?
        })
        .unwrap_or(0);
    (status, length, head)
}

async fn read_head(stream: &mut TcpStream) -> (u16, usize) {
    let (status, length, _) = read_head_raw(stream).await;
    (status, length)
}

async fn post_json(addr: std::net::SocketAddr, body: &str) -> (u16, Value) {
    let mut stream = connect(addr).await;
    stream
        .write_all(post_bytes(body, false).as_bytes())
        .await
        .expect("the request must be writable");
    let (status, length) = read_head(&mut stream).await;
    let mut raw = vec![0u8; length];
    if length > 0 {
        tokio::time::timeout(Duration::from_secs(10), stream.read_exact(&mut raw))
            .await
            .expect("reading the body must not time out")
            .expect("the body must be readable");
    }
    (status, serde_json::from_slice(&raw).expect("a JSON body"))
}

/// How long a whole streamed read may take before it counts as stalled.
///
/// A deadline on the whole read, not on one read. The server keeps the stream
/// alive with comment lines while it waits, so a per-read timeout is restarted
/// by every comment and the loop can never end on its own.
const READ_DEADLINE: Duration = Duration::from_secs(30);

/// Read until a marker appears; returns everything received.
///
/// Reads in chunks and searches only the newly arrived region plus a
/// marker-overlap tail: rescanning the whole buffer per chunk turns long
/// streams into quadratic work.
async fn read_until(stream: &mut TcpStream, marker: &str) -> String {
    let mut raw = Vec::new();
    let mut chunk = [0u8; 64 * 1024];
    tokio::time::timeout(READ_DEADLINE, async {
        loop {
            let read = stream
                .read(&mut chunk)
                .await
                .expect("the stream must stay readable");
            assert!(read > 0, "the stream closed before '{marker}' arrived");
            let scanned = raw.len().saturating_sub(marker.len() - 1);
            raw.extend_from_slice(&chunk[..read]);
            if find_marker(&raw[scanned..], marker) {
                return;
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("the stream stalled for {READ_DEADLINE:?} before '{marker}'"));
    String::from_utf8_lossy(&raw).to_string()
}

fn find_marker(haystack: &[u8], marker: &str) -> bool {
    haystack.len() >= marker.len()
        && haystack
            .windows(marker.len())
            .any(|window| window == marker.as_bytes())
}

/// The `data:` payloads of an SSE exchange, skipping comments.
///
/// The server's event stream is chunked, so the bytes on the wire carry
/// the chunk framing on top of the SSE frames. The framing is removed
/// first and what is left is the event stream the server wrote.
fn data_lines(raw: &str) -> Vec<String> {
    let body = sse_body(raw);
    body.split("\n\n")
        .filter_map(|frame| {
            let line = frame.lines().next()?;
            line.strip_prefix("data: ").map(str::to_string)
        })
        .collect()
}

/// The body of a chunked HTTP/1.1 response.
///
/// Each chunk is `<hex-len>\r\n<bytes>\r\n`; the body ends on a
/// `0`-length chunk followed by a bare CRLF. A response that is not
/// chunked is returned unchanged, so the same reader serves both.
fn sse_body(raw: &str) -> String {
    let Some(head_end) = raw.find("\r\n\r\n") else {
        return raw.to_string();
    };
    if !raw[..head_end]
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        return raw[head_end + 4..].to_string();
    }
    let body = &raw[head_end + 4..];
    let mut out = String::new();
    let mut cursor = 0usize;
    while cursor < body.len() {
        let line_end = body[cursor..]
            .find("\r\n")
            .map(|i| cursor + i)
            .unwrap_or(body.len());
        let header = &body[cursor..line_end];
        let length = header.split(';').next().unwrap_or("").trim();
        let Ok(length) = usize::from_str_radix(length, 16) else {
            break;
        };
        if length == 0 {
            break;
        }
        let start = line_end + 2;
        let end = (start + length).min(body.len());
        out.push_str(&body[start..end]);
        cursor = end + 2;
    }
    out
}

async fn chat_request(
    app: axum::Router,
    method: &str,
    uri: &str,
    body: Option<String>,
) -> (axum::http::response::Parts, Value) {
    let builder = HttpRequest::builder().method(method).uri(uri);
    let request = match body {
        Some(text) => builder
            .header("content-type", "application/json")
            .body(Body::from(text))
            .unwrap(),
        None => builder.body(Body::empty()).unwrap(),
    };
    let response = app.oneshot(request).await.unwrap();
    let (parts, body) = response.into_parts();
    let bytes = body.collect().await.unwrap().to_bytes();
    let value = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).expect("a JSON body")
    };
    (parts, value)
}

#[tokio::test]
async fn models_list_and_retrieve_align_with_openai_and_anthropic_models_api() {
    let engine = FakeEngine::new();
    let limits = Limits {
        context: 65_536,
        ..Limits::default()
    };
    let shared = Arc::new(Shared::new(engine, MODEL.to_string(), limits));

    let (parts, body) = chat_request(
        server::api::router(shared.clone()),
        "GET",
        "/v1/models",
        None,
    )
    .await;
    assert_eq!(parts.status, axum::http::StatusCode::OK);
    assert_eq!(body["object"], "list");
    assert_eq!(body["first_id"], MODEL);
    assert_eq!(body["last_id"], MODEL);
    assert_eq!(body["has_more"], false);
    let model = &body["data"][0];
    assert_eq!(model["id"], MODEL);
    assert_eq!(model["object"], "model");
    assert_eq!(model["type"], "model");
    assert_eq!(model["owned_by"], "genie");
    assert_eq!(model["display_name"], MODEL);
    assert!(model["created"].as_u64().is_some());
    assert!(model["created_at"].as_str().unwrap().ends_with('Z'));
    assert_eq!(model["context_length"], 65_536);
    assert_eq!(model["max_model_len"], 65_536);
    assert_eq!(model["max_input_tokens"], 65_536);
    assert_eq!(model["max_tokens"], 65_536);
    assert!(model.get("metadata").is_none());
    let raw = body.to_string();
    assert!(!raw.contains("/Users/"), "no local paths: {raw}");

    let (parts, single) = chat_request(
        server::api::router(shared.clone()),
        "GET",
        &format!("/v1/models/{MODEL}"),
        None,
    )
    .await;
    assert_eq!(parts.status, axum::http::StatusCode::OK);
    assert_eq!(&single, model);

    // Unknown model ID returns OpenAI 404 by default.
    let (parts, err) = chat_request(
        server::api::router(shared.clone()),
        "GET",
        "/v1/models/nonexistent",
        None,
    )
    .await;
    assert_eq!(parts.status, axum::http::StatusCode::NOT_FOUND);
    assert_eq!(err["error"]["code"], "model_not_found");

    // With `anthropic-version` header, unknown model ID returns Anthropic 404.
    let req = HttpRequest::builder()
        .method("GET")
        .uri("/v1/models/nonexistent")
        .header("anthropic-version", "2023-06-01")
        .body(Body::empty())
        .unwrap();
    let resp = server::api::router(shared.clone())
        .oneshot(req)
        .await
        .unwrap();
    assert_eq!(resp.status(), axum::http::StatusCode::NOT_FOUND);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let anth_err: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(anth_err["type"], "error");
    assert_eq!(anth_err["error"]["type"], "not_found_error");

    // Wrong method with `anthropic-version` returns Anthropic 405 with Allow: GET.
    let req = HttpRequest::builder()
        .method("POST")
        .uri(format!("/v1/models/{MODEL}"))
        .header("anthropic-version", "2023-06-01")
        .body(Body::empty())
        .unwrap();
    let resp = server::api::router(shared).oneshot(req).await.unwrap();
    assert_eq!(resp.status(), axum::http::StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(
        resp.headers()
            .get("allow")
            .and_then(|value| value.to_str().ok()),
        Some("GET")
    );
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let anth_err: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(anth_err["type"], "error");
    assert_eq!(anth_err["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn invalid_requests_are_rejected_with_stable_errors() {
    let engine = FakeEngine::new();
    let shared = Arc::new(Shared::new(
        engine,
        MODEL.to_string(),
        Limits {
            context: 64,
            ..Limits::default()
        },
    ));
    let base = base_body();
    let cases: Vec<(String, &str, Option<String>)> = vec![
        (
            base.replacen("{", "{\"n\": 2,", 1),
            "unsupported_parameter",
            Some("n".into()),
        ),
        (
            // Array content is now parsed (T13). A text part that
            // omits the `text` field is refused at the precise
            // sub-path. The expected code is now `missing_required_parameter`
            // and the param is the missing field, not the parent
            // `content` array.
            json!({"model": MODEL, "messages": [{"role": "user", "content": [{"type": "text"}]}]})
                .to_string(),
            "missing_required_parameter",
            Some("messages[0].content[0].text".into()),
        ),
        (
            json!({"model": "other", "messages": [{"role": "user", "content": "hi"}]}).to_string(),
            "model_not_found",
            None,
        ),
        (
            base.replacen("{", "{\"max_tokens\": 65,", 1),
            "invalid_value",
            Some("max_tokens".into()),
        ),
        (
            base.replacen("{", "{\"n\": 2,", 1),
            "unsupported_parameter",
            Some("n".into()),
        ),
        ("{".to_string(), "invalid_json", None),
        (
            json!({"model": MODEL}).to_string(),
            "missing_required_parameter",
            None,
        ),
    ];
    for (body, code, param) in cases {
        let (_, error) = chat_request(
            server::api::router(shared.clone()),
            "POST",
            "/v1/chat/completions",
            Some(body),
        )
        .await;
        assert_eq!(error["error"]["code"], code, "case {code}");
        if let Some(param) = param {
            assert_eq!(error["error"]["param"], param, "case {code}");
        }
    }
}

#[tokio::test]
async fn oversized_body_maps_to_the_stable_error() {
    let engine = FakeEngine::new();
    let shared = Arc::new(Shared::new(
        engine,
        MODEL.to_string(),
        Limits {
            max_body_bytes: 64,
            ..Limits::default()
        },
    ));
    let (_, error) = chat_request(
        server::api::router(shared),
        "POST",
        "/v1/chat/completions",
        Some(base_body() + " " + &"x".repeat(200)),
    )
    .await;
    assert_eq!(error["error"]["code"], "request_too_large");
}

#[tokio::test]
async fn wrong_method_and_unknown_url_are_stable_errors() {
    let engine = FakeEngine::new();
    let shared = Arc::new(Shared::new(engine, MODEL.to_string(), Limits::default()));
    let (parts, error) = chat_request(
        server::api::router(shared.clone()),
        "GET",
        "/v1/chat/completions",
        None,
    )
    .await;
    assert_eq!(parts.status, axum::http::StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(
        parts
            .headers
            .get("allow")
            .and_then(|value| value.to_str().ok()),
        Some("POST")
    );
    assert_eq!(error["error"]["code"], "method_not_allowed");

    let (parts, error) = chat_request(
        server::api::router(shared.clone()),
        "POST",
        "/v1/models",
        Some(base_body()),
    )
    .await;
    assert_eq!(parts.status, axum::http::StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(error["error"]["code"], "method_not_allowed");

    let (_, error) = chat_request(server::api::router(shared), "GET", "/nope", None).await;
    assert_eq!(error["error"]["code"], "invalid_url");
    assert!(
        error["error"]["message"]
            .as_str()
            .unwrap()
            .contains("GET /nope"),
        "the message names the request: {}",
        error["error"]["message"]
    );
}

/// The part of a prose delta that reaches the reader before the next feed.
///
/// The Qwen XML parser holds back only a trailing proper prefix of `<think>`,
/// `</think>`, or `<tool_call>` so ordinary prose flushes immediately.
fn flushed_prefix(delta: &str) -> &str {
    const MARKERS: &[&str] = &["<tool_call>", "<think>", "</think>"];
    let mut hold = 0usize;
    for marker in MARKERS {
        let max_len = delta.len().min(marker.len().saturating_sub(1));
        for len in (hold + 1..=max_len).rev() {
            if delta.as_bytes().ends_with(&marker.as_bytes()[..len]) {
                hold = len;
                break;
            }
        }
    }
    let mut end = delta.len() - hold;
    while end > 0 && !delta.is_char_boundary(end) {
        end -= 1;
    }
    &delta[..end]
}

/// The answer `hello_events` produces, in two deltas so that a streamed
/// response has more than one content chunk to carry.
const HELLO: &str = "Hello, nice to meet you";

fn hello_events() -> Vec<StreamEvent> {
    vec![
        StreamEvent::Delta("Hello, ".to_string()),
        StreamEvent::Delta("nice to meet you".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(2, 2),
        },
    ]
}

#[tokio::test]
async fn non_stream_completion_has_the_openai_shape() {
    let engine = FakeEngine::new();
    engine.push_fixed(hello_events());
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let (status, body) = post_json(addr, &prose_body()).await;
    assert_eq!(status, 200);
    assert!(body["id"].as_str().unwrap().starts_with("chatcmpl-"));
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["model"], MODEL);
    assert_eq!(body["choices"][0]["message"]["role"], "assistant");
    assert_eq!(body["choices"][0]["message"]["content"], HELLO);
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["prompt_tokens"], 2);
    assert_eq!(body["usage"]["completion_tokens"], 2);
    assert_eq!(body["usage"]["total_tokens"], 4);
    token.cancel();
    handle.await.unwrap();
}

/// The completion reports the request's first-token time and total time.
///
/// The two numbers share one origin, so the total is never below the first
/// token's time. The fake engine produced a token, so the first-token time
/// is present rather than null.
#[tokio::test]
async fn a_completion_reports_its_first_token_time_and_total_time() {
    let engine = FakeEngine::new();
    engine.push_fixed(hello_events());
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let (status, body) = post_json(addr, &prose_body()).await;
    assert_eq!(status, 200);
    let timings = &body["genie.timings"];
    let ttft = timings["ttft_ms"].as_f64().expect("a first-token time");
    let total = timings["total_ms"].as_f64().expect("a total time");
    assert!(ttft.is_finite() && total.is_finite(), "{timings}");
    assert!(
        ttft >= 0.0,
        "the first token cannot arrive before the request"
    );
    assert!(
        total >= ttft,
        "the request cannot end before its first token"
    );
    token.cancel();
    handle.await.unwrap();
}

/// The final chunk carries the same timing extension the body carries.
#[tokio::test]
async fn the_final_chunk_reports_the_first_token_time() {
    let engine = FakeEngine::new();
    engine.push_fixed(hello_events());
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let mut stream = connect(addr).await;
    stream
        .write_all(post_bytes(&prose_body(), true).as_bytes())
        .await
        .unwrap();
    let raw = read_until(&mut stream, "data: [DONE]\n\n").await;
    let lines = data_lines(&raw);
    let finish: Value = serde_json::from_str(&lines[lines.len() - 2]).unwrap();
    let ttft = finish["genie.timings"]["ttft_ms"]
        .as_f64()
        .expect("a first-token time");
    let total = finish["genie.timings"]["total_ms"]
        .as_f64()
        .expect("a total time");
    assert!(
        total >= ttft,
        "the request cannot end before its first token"
    );
    // The earlier chunks carry no timings, so a reader cannot mistake a
    // content chunk's arrival for the first token's arrival.
    let first: Value = serde_json::from_str(&lines[0]).unwrap();
    assert!(first.get("genie.timings").is_none(), "{first}");
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn sse_stream_sends_role_content_finish_then_done() {
    let engine = FakeEngine::new();
    engine.push_fixed(hello_events());
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let mut stream = connect(addr).await;
    stream
        .write_all(post_bytes(&prose_body(), true).as_bytes())
        .await
        .unwrap();
    let raw = read_until(&mut stream, "data: [DONE]\n\n").await;
    assert!(raw.contains("text/event-stream"), "{raw}");
    let lines = data_lines(&raw);
    // Role, one or more content chunks, the finish, and the sentinel. How the
    // answer is cut into chunks is the parser's hold-back to decide, not this
    // layer's, so the count is a lower bound rather than an exact number.
    assert!(lines.len() >= 4, "{raw}");
    let first: Value = serde_json::from_str(&lines[0]).unwrap();
    assert_eq!(first["object"], "chat.completion.chunk");
    assert_eq!(first["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(first["choices"][0]["delta"]["content"], "");
    // The last line is the SSE sentinel, not a payload, so only the lines
    // before it are parsed as JSON. It is checked as itself below.
    let body: Vec<Value> = lines[..lines.len() - 1]
        .iter()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    // Everything before the finish chunk is content, and it reassembles to
    // the whole answer with nothing dropped and nothing reordered. The
    // finish is the last payload, since the sentinel was left out.
    let said: String = body[..body.len() - 1]
        .iter()
        .map(|chunk| {
            chunk["choices"][0]["delta"]["content"]
                .as_str()
                .unwrap_or("")
        })
        .collect();
    assert_eq!(said, HELLO, "the streamed answer reassembles whole");
    let finish: Value = serde_json::from_str(&lines[lines.len() - 2]).unwrap();
    assert_eq!(finish["choices"][0]["finish_reason"], "stop");
    assert_eq!(finish["choices"][0]["delta"], json!({}));
    assert_eq!(finish["usage"]["total_tokens"], 4);
    assert_eq!(lines[lines.len() - 1], "[DONE]");
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn a_stream_without_a_finish_event_is_an_internal_error() {
    let engine = FakeEngine::new();
    engine.push_fixed(vec![StreamEvent::Delta("x".to_string())]);
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let (status, body) = post_json(addr, &base_body()).await;
    assert_eq!(status, 500);
    assert_eq!(body["error"]["code"], "internal_error");
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn an_engine_failure_becomes_an_internal_error() {
    let engine = FakeEngine::new();
    let sender = engine.push_driven();
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    drop(sender);
    let (status, body) = post_json(addr, &base_body()).await;
    assert_eq!(status, 500);
    assert_eq!(body["error"]["code"], "internal_error");
    token.cancel();
    handle.await.unwrap();
}

fn weather_tool() -> String {
    json!({
        "type": "function",
        "function": {
            "name": "weather",
            "description": "get weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "number"},
                },
            },
        },
    })
    .to_string()
}

/// The native block the model template tells the model to emit.
fn native_call(name: &str, parameter: &str, value: &str) -> String {
    format!(
        "\n<tool_call>\n<function={name}>\n<parameter={parameter}>\n{value}\n</parameter>\n\
         </function>\n</tool_call>\n"
    )
}

#[tokio::test]
async fn native_tool_output_maps_to_openai_tool_calls() {
    let engine = FakeEngine::new();
    engine.push_fixed(vec![
        StreamEvent::Delta("Checking.".to_string()),
        StreamEvent::Delta(native_call("weather", "city", "lisbon")),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(9, 8),
        },
    ]);
    let body = prose_body().replacen("{", &format!("{{\"tools\": [{}],", weather_tool()), 1);
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let (status, completion) = post_json(addr, &body).await;
    assert_eq!(status, 200);
    let message = &completion["choices"][0]["message"];
    // The prose before a call is content, and the template puts its own
    // newline between the answer and the marker, so that newline is part of
    // what the model wrote. Trimming it here would be inventing output.
    assert_eq!(message["content"], "Checking.\n");
    assert_eq!(completion["choices"][0]["finish_reason"], "tool_calls");
    let call = &message["tool_calls"][0];
    assert!(call["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(call["type"], "function");
    assert_eq!(call["function"]["name"], "weather");
    let arguments: Value =
        serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(arguments["city"], "lisbon");
    assert!(
        !message["content"].as_str().unwrap().contains("<tool_call>"),
        "native markers must not leak into content"
    );
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn sse_tool_calls_arrive_as_deltas_before_the_finish() {
    let engine = FakeEngine::new();
    engine.push_fixed(vec![
        StreamEvent::Delta(native_call("weather", "days", "3")),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(1, 1),
        },
    ]);
    let body = prose_body().replacen("{", &format!("{{\"tools\": [{}],", weather_tool()), 1);
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let mut stream = connect(addr).await;
    stream
        .write_all(post_bytes(&body, true).as_bytes())
        .await
        .unwrap();
    let raw = read_until(&mut stream, "data: [DONE]\n\n").await;
    let lines = data_lines(&raw);
    assert!(lines.len() >= 4, "{raw}");
    // The last line is the SSE sentinel, not a payload, so only the lines
    // before it are parsed as JSON. It is checked as itself below.
    let chunks: Vec<Value> = lines[..lines.len() - 1]
        .iter()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    // The call is found rather than addressed by position: the marker is
    // preceded by the template's own newline, which arrives as content, so
    // how many chunks precede the call is not this test's to decide.
    let carrying = chunks
        .iter()
        .position(|chunk| !chunk["choices"][0]["delta"]["tool_calls"].is_null())
        .unwrap_or_else(|| panic!("no chunk carried the tool call: {raw}"));
    let delta = &chunks[carrying]["choices"][0]["delta"];
    assert_eq!(
        delta["content"],
        Value::Null,
        "the call is not mixed with content"
    );
    let call = &delta["tool_calls"][0];
    assert_eq!(call["index"], 0);
    assert_eq!(call["function"]["name"], "weather");
    let arguments: Value =
        serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(arguments["days"], 3, "a declared number is decoded");
    // The call arrives before the finish, not inside it. The finish is the
    // last payload, since the sentinel was left out of `chunks`.
    let finish = &chunks[chunks.len() - 1];
    assert_eq!(finish["choices"][0]["finish_reason"], "tool_calls");
    assert!(finish["choices"][0]["delta"]["tool_calls"].is_null());
    assert_eq!(lines[lines.len() - 1], "[DONE]");
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn thinking_is_separated_from_content_and_never_a_call() {
    let engine = FakeEngine::new();
    let fake_block = "\n<tool_call>\n<function=evil>\n</function>\n</tool_call>\n";
    engine.push_fixed(vec![
        StreamEvent::Delta(format!("reasoning first {fake_block}more")),
        StreamEvent::Delta("</think>\n\nanswer".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(1, 1),
        },
    ]);
    let body = base_body().replacen("{", "{\"enable_thinking\":true,", 1);
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let (status, completion) = post_json(addr, &body).await;
    assert_eq!(status, 200);
    let message = &completion["choices"][0]["message"];
    assert_eq!(message["content"], "answer");
    assert!(
        message["reasoning_content"]
            .as_str()
            .unwrap()
            .contains("<tool_call>"),
        "the fake call stays inside reasoning"
    );
    assert!(message["tool_calls"].as_array().unwrap().is_empty());
    assert_eq!(completion["choices"][0]["finish_reason"], "stop");
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn tool_results_round_trip_through_the_engine_order() {
    let engine = FakeEngine::new();
    engine.push_fixed(hello_events());
    let body = json!({
        "model": MODEL,
        "messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": null, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "weather", "arguments": "{\"city\": \"lisbon\"}"},
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": "20C"},
        ],
        "tools": [serde_json::from_str::<Value>(&weather_tool()).unwrap()],
    })
    .to_string();
    let (addr, token, handle) = spawn_server(engine.clone(), Limits::default()).await;
    let (status, _) = post_json(addr, &body).await;
    assert_eq!(status, 200);
    let params = engine.last_params().expect("the order was submitted");
    assert_eq!(params.messages.len(), 3);
    assert_eq!(params.messages[1].tool_calls.len(), 1);
    assert_eq!(params.messages[1].tool_calls[0].id, "call_1");
    assert_eq!(params.messages[1].tool_calls[0].arguments["city"], "lisbon");
    assert_eq!(params.messages[2].tool_call_id.as_deref(), Some("call_1"));
    assert_eq!(params.tools.len(), 1);
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn required_choice_without_a_call_fails_named() {
    let engine = FakeEngine::new();
    engine.push_fixed(vec![
        StreamEvent::Delta("no calls here".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(1, 1),
        },
    ]);
    let body = base_body().replacen(
        "{",
        &format!(
            "{{\"tools\": [{}], \"tool_choice\": \"required\",",
            weather_tool()
        ),
        1,
    );
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let (status, error) = post_json(addr, &body).await;
    assert_eq!(status, 500);
    assert_eq!(error["error"]["code"], "tool_choice_unsatisfied");
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn a_truncated_call_reports_length_never_tool_calls() {
    let engine = FakeEngine::new();
    let mut block = native_call("weather", "city", "lisbon");
    block.truncate(block.len() - 8);
    engine.push_fixed(vec![
        StreamEvent::Delta(block),
        StreamEvent::Finished {
            reason: FinishReason::Length,
            usage: Usage::new(1, 1),
        },
    ]);
    let body = prose_body().replacen(
        "{",
        &format!(
            "{{\"tools\": [{}], \"tool_choice\": \"required\",",
            weather_tool()
        ),
        1,
    );
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let (status, completion) = post_json(addr, &body).await;
    assert_eq!(status, 200);
    assert_eq!(completion["choices"][0]["finish_reason"], "length");
    // The message always carries the call list, so "no call was reported"
    // is an empty list rather than a missing field.
    assert!(
        completion["choices"][0]["message"]["tool_calls"]
            .as_array()
            .expect("the message always carries the tool_calls list")
            .is_empty(),
        "a truncated call is never reported as a tool call"
    );
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn an_unclosed_tool_call_at_eos_reports_stop_not_length() {
    let engine = FakeEngine::new();
    let mut block = native_call("weather", "city", "lisbon");
    block.truncate(block.len() - 8);
    engine.push_fixed(vec![
        StreamEvent::Delta(block),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(1, 1),
        },
    ]);
    let body = prose_body().replacen("{", &format!("{{\"tools\": [{}],", weather_tool()), 1);
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let (status, completion) = post_json(addr, &body).await;
    assert_eq!(status, 200);
    assert_eq!(
        completion["choices"][0]["finish_reason"], "stop",
        "unclosed tool-call text at EOS must never fabricate finish_reason=length"
    );
    assert!(
        completion["choices"][0]["message"]["tool_calls"]
            .as_array()
            .expect("the message always carries the tool_calls list")
            .is_empty(),
        "an unclosed tool call must never be emitted as a complete call"
    );
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn a_malformed_block_fails_as_malformed_tool_call() {
    let engine = FakeEngine::new();
    engine.push_fixed(vec![
        StreamEvent::Delta("<tool_call>\ngarbage</tool_call>\n".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(1, 1),
        },
    ]);
    let body = prose_body().replacen("{", &format!("{{\"tools\": [{}],", weather_tool()), 1);
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let (status, error) = post_json(addr, &body).await;
    assert_eq!(status, 500);
    assert_eq!(error["error"]["code"], "malformed_tool_call");
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn ignore_eos_sse_survives_malformed_tool_block_and_emits_usage() {
    let engine = FakeEngine::new();
    engine.push_fixed(vec![
        StreamEvent::Delta("prefix ".to_string()),
        StreamEvent::Delta("<tool_call>\ngarbage</tool_call>\n".to_string()),
        StreamEvent::Delta("trailing prose".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Length,
            usage: Usage::new(10, 42),
        },
    ]);
    let body = prose_body().replacen(
        "{",
        &format!(
            "{{\"tools\": [{}],\"ignore_eos\":true,\"stream_options\":{{\"include_usage\":true}},",
            weather_tool()
        ),
        1,
    );
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let mut stream = connect(addr).await;
    stream
        .write_all(post_bytes(&body, true).as_bytes())
        .await
        .unwrap();
    let raw = read_until(&mut stream, "data: [DONE]\n\n").await;
    let lines = data_lines(&raw);
    assert_eq!(lines[lines.len() - 1], "[DONE]");
    let chunks: Vec<Value> = lines[..lines.len() - 1]
        .iter()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let content: String = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert!(
        content.contains("trailing prose"),
        "stream must continue past malformed block when ignore_eos is set: {content}"
    );
    let usage_chunk = chunks
        .iter()
        .find(|chunk| !chunk["usage"].is_null())
        .unwrap_or_else(|| panic!("missing final usage chunk: {raw}"));
    assert_eq!(usage_chunk["usage"]["prompt_tokens"], 10);
    assert_eq!(usage_chunk["usage"]["completion_tokens"], 42);
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn thinking_fields_reach_the_engine_order() {
    let engine = FakeEngine::new();
    engine.push_fixed(hello_events());
    let body = base_body().replacen(
        "{",
        "{\"enable_thinking\":false,\"reasoning_effort\":\"low\",",
        1,
    );
    let (addr, token, handle) = spawn_server(engine.clone(), Limits::default()).await;
    let (status, _) = post_json(addr, &body).await;
    assert_eq!(status, 200);
    let params = engine.last_params().expect("the order was submitted");
    assert_eq!(params.enable_thinking, Some(false));
    assert_eq!(params.reasoning_effort.as_deref(), Some("low"));
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn disconnect_cancels_and_frees_the_engine() {
    let engine = FakeEngine::new();
    let sender = engine.push_driven();
    let (addr, _token, _handle) = spawn_server(engine.clone(), Limits::default()).await;
    let mut stream = connect(addr).await;
    stream
        .write_all(post_bytes(&prose_body(), true).as_bytes())
        .await
        .unwrap();
    // Long enough that the parser flushes a prefix of it. A one-character
    // delta is held whole, and waiting for it to appear would wait forever.
    let prose = "the client reads this before it goes away";
    sender
        .send(Driven::Delta(prose.to_string()))
        .expect("the driven job is alive");
    read_until(
        &mut stream,
        &format!("\"content\":\"{}\"", flushed_prefix(prose)),
    )
    .await;
    drop(stream);

    sender
        .send(Driven::Delta("b".to_string()))
        .expect("the send into the job queue still works");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while !engine.cancel_seen() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the disconnect never reached the engine"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while !engine.idle() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the engine never freed the slot"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    engine.push_fixed(hello_events());
    let (status, body) = post_json(addr, &prose_body()).await;
    assert_eq!(status, 200);
    assert_eq!(body["choices"][0]["message"]["content"], HELLO);
}

#[tokio::test]
async fn a_second_generation_while_busy_is_overloaded() {
    let engine = FakeEngine::new();
    engine.push_blocked();
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let mut held = connect(addr).await;
    held.write_all(post_bytes(&base_body(), true).as_bytes())
        .await
        .unwrap();
    // Wait for the streaming 200 OK headers so `held` is guaranteed to have
    // passed admission and hold the busy slot before the competing request
    // connects; otherwise `post_json` can race ahead and grab the blocked job.
    let (held_status, _) = read_head(&mut held).await;
    assert_eq!(held_status, 200);
    let (status, body) = post_json(addr, &base_body()).await;
    assert_eq!(status, 503);
    assert_eq!(body["error"]["code"], "overloaded");
    assert_eq!(body["error"]["type"], "server_error");
    token.cancel();
    tokio::time::timeout(Duration::from_secs(20), handle)
        .await
        .expect("shutdown must stay bounded")
        .unwrap();
}

#[tokio::test]
async fn a_slow_client_bounds_the_producer() {
    let engine = FakeEngine::new();
    let sender = engine.push_driven();
    let (addr, token, handle) = spawn_server(engine.clone(), Limits::default()).await;
    let mut stream = connect(addr).await;
    stream
        .write_all(post_bytes(&prose_body(), true).as_bytes())
        .await
        .unwrap();
    // Long enough that the parser flushes a prefix of it. A one-character
    // delta is held whole, and waiting for it to appear would wait forever.
    let prose = "the producer must deliver this first chunk";
    sender
        .send(Driven::Delta(prose.to_string()))
        .expect("the driven job is alive");
    eprintln!("stage: first delta fed");
    read_until(
        &mut stream,
        &format!("\"content\":\"{}\"", flushed_prefix(prose)),
    )
    .await;
    eprintln!("stage: first delta read");

    // Modest payload on purpose: this host's loopback buffers are large
    // enough to absorb whole streams, so proving the exact stall bound
    // stays a pending item for this batch. What must hold everywhere is
    // bounded growth (the channel cap) and prompt, complete termination.
    const TOTAL: usize = 256;
    let chunk = "x".repeat(8 * 1024);
    for _ in 1..TOTAL {
        sender.send(Driven::Delta(chunk.clone())).unwrap();
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
    let first = engine.pulled();
    tokio::time::sleep(Duration::from_millis(300)).await;
    let second = engine.pulled();
    assert!(
        second.saturating_sub(first) <= 4,
        "the producer kept pulling without bound: {first} -> {second}"
    );

    sender
        .send(Driven::Finish(FinishReason::Stop, Usage::new(1, TOTAL)))
        .unwrap();
    read_until(&mut stream, "data: [DONE]\n\n").await;
    assert!(
        engine.pulled() >= TOTAL - 1,
        "everything must drain eventually"
    );
    token.cancel();
    tokio::time::timeout(Duration::from_secs(20), handle)
        .await
        .expect("shutdown must stay bounded")
        .unwrap();
}

#[tokio::test]
async fn shutdown_cancels_inflight_and_stops_serving() {
    let engine = FakeEngine::new();
    engine.push_blocked();
    let (addr, token, mut handle) = spawn_server(engine.clone(), Limits::default()).await;
    let mut held = connect(addr).await;
    held.write_all(post_bytes(&base_body(), true).as_bytes())
        .await
        .unwrap();
    read_head(&mut held).await;

    token.cancel();
    tokio::time::timeout(Duration::from_secs(10), &mut handle)
        .await
        .expect("shutdown must be bounded")
        .unwrap();
    assert!(
        engine.cancel_seen(),
        "the in-flight generation must be cancelled"
    );

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    loop {
        match TcpStream::connect(addr).await {
            Err(_) => break,
            Ok(_) => {
                assert!(
                    tokio::time::Instant::now() < deadline,
                    "the listener must stop accepting"
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
    }
}

#[tokio::test]
async fn one_connection_serves_sequential_requests() {
    let engine = FakeEngine::new();
    engine.push_fixed(hello_events());
    engine.push_fixed(hello_events());
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let mut stream = connect(addr).await;
    let first = post_bytes_keeping_alive(&base_body(), false);
    let second = post_bytes_keeping_alive(&base_body(), false);
    stream.write_all(first.as_bytes()).await.unwrap();
    let (status, length) = read_head(&mut stream).await;
    assert_eq!(status, 200);
    let mut raw = vec![0u8; length];
    stream.read_exact(&mut raw).await.unwrap();
    stream.write_all(second.as_bytes()).await.unwrap();
    let (status, _) = read_head(&mut stream).await;
    assert_eq!(status, 200);
    token.cancel();
    handle.await.unwrap();
}

// ---------------------------------------------------------------------------
// T13 Server wiring — array content, over-limit, undecodable, both stops
// ---------------------------------------------------------------------------

/// A tiny JPEG byte sequence (SOI + APP0 stub + EOI). The base64
/// encoding below decodes back to those bytes; the tests do not
/// care about the pixel content, only that the parser accepts the
/// URL and produces the right `VisualSource` / `Content` pair.
const TINY_JPEG_B64: &str = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQH/2wBDAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQH/wAARCAABAAEDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAr/xAAUEAEAAAAAAAAAAAAAAAAAAAAA/8QAFAEBAAAAAAAAAAAAAAAAAAAAAP/EABQRAQAAAAAAAAAAAAAAAAAAAAD/2gAMAwEAAhEDEQA/AL+AB//Z";

fn visual_body() -> String {
    json!({
        "model": MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "what is in this image?"},
                {"type": "image_url", "image_url": {"url": TINY_JPEG_B64}},
            ]
        }]
    })
    .to_string()
}

fn visual_duplicate_image_body() -> String {
    json!({
        "model": MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": TINY_JPEG_B64}},
                {"type": "image_url", "image_url": {"url": TINY_JPEG_B64}},
            ]
        }]
    })
    .to_string()
}

fn visual_frame_sequence_body() -> String {
    json!({
        "model": MODEL,
        "messages": [{
            "role": "user",
            "content": [{
                "type": "frame_sequence",
                "frames": [
                    {"seconds": 0.0, "image_url": {"url": TINY_JPEG_B64}},
                    {"seconds": 0.5, "image_url": {"url": TINY_JPEG_B64}},
                    {"seconds": 1.0, "image_url": {"url": TINY_JPEG_B64}},
                ]
            }]
        }]
    })
    .to_string()
}

fn visual_bad_data_url_body() -> String {
    json!({
        "model": MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,!!!"}}
            ]
        }]
    })
    .to_string()
}

fn visual_body_with_prose() -> String {
    // `enable_thinking: false` keeps the assembler from routing the
    // first delta into `reasoning_content` (which the test does not
    // assert against), so the assertion on `message.content` sees
    // the full delta verbatim.
    let mut value: Value = serde_json::from_str(&visual_body()).unwrap();
    value["enable_thinking"] = json!(false);
    value.to_string()
}

#[tokio::test]
async fn a_visual_request_with_array_content_reaches_the_engine_with_ordered_parts() {
    use server::engine::{ContentPart, VisualSource};

    let engine = FakeEngine::new();
    engine.push_fixed(hello_events());
    let (addr, token, handle) = spawn_server(engine.clone(), Limits::default()).await;
    let (status, _body) = post_json(addr, &visual_body()).await;
    assert_eq!(status, 200);
    token.cancel();
    handle.await.unwrap();

    let params = engine.last_params().expect("submit stored last_params");
    assert_eq!(params.messages.len(), 1);
    let parts = params.messages[0].content.parts();
    assert_eq!(parts.len(), 2, "the text and the image_url part");
    match &parts[0] {
        ContentPart::Text(text) => assert_eq!(text.as_str(), "what is in this image?"),
        _ => panic!("the first part is text"),
    }
    match &parts[1] {
        ContentPart::Visual(visual) => {
            assert_eq!(visual.kind, server::engine::VisualKind::Image);
            assert_eq!(visual.frames.len(), 1);
            assert_eq!(visual.frames[0].seconds, 0.0);
            match &visual.frames[0].source {
                VisualSource::Inline(bytes) => assert!(!bytes.is_empty()),
                _ => panic!("a data URL must decode to Inline"),
            }
        }
        _ => panic!("the second part is the image_url visual"),
    }
}

#[tokio::test]
async fn a_visual_request_with_array_content_keeps_duplicate_images_unmerged() {
    let engine = FakeEngine::new();
    engine.push_fixed(hello_events());
    let (addr, token, handle) = spawn_server(engine.clone(), Limits::default()).await;
    let (status, _body) = post_json(addr, &visual_duplicate_image_body()).await;
    assert_eq!(status, 200);
    token.cancel();
    handle.await.unwrap();

    let params = engine.last_params().expect("submit stored last_params");
    let parts = params.messages[0].content.parts();
    assert_eq!(
        parts.len(),
        2,
        "two identical image parts must arrive as two parts"
    );
    assert!(matches!(parts[0], server::engine::ContentPart::Visual(_)));
    assert!(matches!(parts[1], server::engine::ContentPart::Visual(_)));
}

#[tokio::test]
async fn a_visual_request_with_frame_sequence_keeps_frames_with_seconds_and_source() {
    let engine = FakeEngine::new();
    engine.push_fixed(hello_events());
    let (addr, token, handle) = spawn_server(engine.clone(), Limits::default()).await;
    let (status, _body) = post_json(addr, &visual_frame_sequence_body()).await;
    assert_eq!(status, 200);
    token.cancel();
    handle.await.unwrap();

    let params = engine.last_params().expect("submit stored last_params");
    let parts = params.messages[0].content.parts();
    assert_eq!(parts.len(), 1);
    match &parts[0] {
        server::engine::ContentPart::Visual(visual) => {
            assert_eq!(visual.kind, server::engine::VisualKind::FrameSequence);
            assert_eq!(visual.frames.len(), 3);
            assert_eq!(visual.frames[0].seconds, 0.0);
            assert_eq!(visual.frames[1].seconds, 0.5);
            assert_eq!(visual.frames[2].seconds, 1.0);
            for frame in &visual.frames {
                assert!(matches!(
                    frame.source,
                    server::engine::VisualSource::Inline(_)
                ));
            }
        }
        _ => panic!("the only part is the frame_sequence visual"),
    }
}

#[tokio::test]
async fn a_visual_request_with_text_only_content_takes_today_path() {
    // The text path bypasses preflight (Story 6). The string form
    // becomes a single text part on the engine's side, byte-equivalent
    // to the legacy wire.
    let engine = FakeEngine::new();
    engine.push_fixed(hello_events());
    let (addr, token, handle) = spawn_server(engine.clone(), Limits::default()).await;
    let (status, _body) = post_json(addr, &base_body()).await;
    assert_eq!(status, 200);
    token.cancel();
    handle.await.unwrap();

    let params = engine.last_params().expect("submit stored last_params");
    let parts = params.messages[0].content.parts();
    assert_eq!(parts.len(), 1);
    assert_eq!(
        parts[0],
        server::engine::ContentPart::Text(server::engine::TextPart::from("hi".to_string())),
    );
}

#[tokio::test]
async fn a_visual_request_with_an_over_limit_plan_returns_400_with_limit_and_demand() {
    // D5: the engine's admission refusal uses `{error:?}` Debug
    // formatting. The FakeEngine mimics that message verbatim, so the
    // 400 test asserts the *real* format, not the Display fallback.
    let admission_message = "visual slot 0 (image) refused by the planner: \
                             Limit { name: \"max_planned_area\", value: 1048576, demand: 4194304 }"
        .to_string();
    let engine = FakeEngine::new();
    engine.push_failure_first(EngineError {
        kind: EngineErrorKind::InvalidRequest,
        message: admission_message,
    });
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let (status, body) = post_json(addr, &visual_body()).await;
    assert_eq!(status, 400);
    assert_eq!(body["error"]["code"], "invalid_value");
    assert_eq!(body["error"]["param"], "messages");
    let message = body["error"]["message"].as_str().expect("a message string");
    assert!(
        message.contains("max_planned_area"),
        "the engine's named limit appears in the 400 message: {message}",
    );
    assert!(
        message.contains("4194304"),
        "the engine's demand appears in the 400 message: {message}",
    );
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn a_visual_request_with_an_undecodable_inline_image_returns_400_with_the_reason() {
    // Protocol-layer rejection: a malformed data URL is refused by
    // the parser before submit, with a precise `param`.
    let engine = FakeEngine::new();
    engine.push_fixed(hello_events());
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let (status, body) = post_json(addr, &visual_bad_data_url_body()).await;
    assert_eq!(status, 400);
    assert_eq!(body["error"]["code"], "invalid_value");
    assert_eq!(
        body["error"]["param"],
        "messages[0].content[0].image_url.url",
    );
    let message = body["error"]["message"].as_str().expect("a message string");
    assert!(
        message.contains("data URL base64 decode failed"),
        "the protocol-layer 400 names the data URL base64 decode failure: {message}",
    );
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn a_visual_request_with_an_undecodable_payload_in_engine_returns_400_with_the_reason() {
    // Engine-layer rejection: the parser accepts the data URL (it
    // *is* a valid 1×1 JPEG), but the FakeEngine's first event
    // reports the decoder refused it. The preflight path forwards
    // the engine's message through `invalid_value` with `param =
    // "messages"`.
    let admission_message =
        "visual slot 0 (image) decoder refused: header is not a recognized image format"
            .to_string();
    let engine = FakeEngine::new();
    engine.push_failure_first(EngineError {
        kind: EngineErrorKind::InvalidRequest,
        message: admission_message.clone(),
    });
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let (status, body) = post_json(addr, &visual_body()).await;
    assert_eq!(status, 400);
    assert_eq!(body["error"]["code"], "invalid_value");
    assert_eq!(body["error"]["param"], "messages");
    let message = body["error"]["message"].as_str().expect("a message string");
    assert_eq!(
        message, admission_message,
        "the engine's verbatim message is the 400 body",
    );
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn a_visual_request_with_a_stop_token_ends_at_stop() {
    // C4.1: both stops (Qwen3.5 token ids 248044 and 248046) end
    // generation at the engine layer; the server layer only sees the
    // resulting `FinishReason::Stop`.
    let engine = FakeEngine::new();
    engine.push_fixed(vec![
        StreamEvent::Delta("Hello, ".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(8, 4),
        },
    ]);
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let body = visual_body_with_prose();
    let (status, body) = post_json(addr, &body).await;
    assert_eq!(status, 200);
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["choices"][0]["message"]["content"], "Hello, ");
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn a_streaming_visual_request_ends_with_finish_reason_stop() {
    // C4.2: the streaming sink renders the finish event with
    // `finish_reason: "stop"` and ends with `[DONE]`, with no error
    // frames in between.
    let engine = FakeEngine::new();
    engine.push_fixed(vec![
        StreamEvent::Delta("Hello, ".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(8, 4),
        },
    ]);
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let mut stream = connect(addr).await;
    stream
        .write_all(post_bytes(&visual_body_with_prose(), true).as_bytes())
        .await
        .unwrap();
    let raw = read_until(&mut stream, "data: [DONE]").await;
    token.cancel();
    handle.await.unwrap();

    // The body is chunked transfer-encoded; each chunk arrives as
    // "<hex-len>\r\n<bytes>\r\n". The shared `data_lines` helper is
    // bound to a clean SSE stream; this test decodes the chunked
    // envelope and then runs the same `data: ` filter on the
    // decoded body.
    let decoded = decode_chunked(&raw);
    let lines: Vec<&str> = decoded
        .split("\n\n")
        .filter_map(|frame| frame.lines().find_map(|line| line.strip_prefix("data: ")))
        .collect();
    let mut seen_finish = false;
    let mut seen_done = false;
    for trimmed in &lines {
        if *trimmed == "[DONE]" {
            seen_done = true;
            continue;
        }
        let value: Value = serde_json::from_str(trimmed).expect("a JSON frame");
        if let Some(choice) = value.get("choices").and_then(|c| c.get(0)) {
            if let Some(fr) = choice.get("finish_reason") {
                if fr == "stop" {
                    seen_finish = true;
                }
            }
        }
    }
    assert!(
        seen_finish,
        "the streamed response carries finish_reason: stop"
    );
    assert!(seen_done, "the streamed response ends with [DONE]");
}

/// Decode an HTTP/1.1 chunked transfer-encoded body. Each chunk is
/// `<hex-len>\r\n<bytes>\r\n`; the body terminates on a `0`-length
/// chunk followed by a bare CRLF. Used only by the streaming test,
/// which inspects the SSE event stream with shared helpers.
fn decode_chunked(raw: &str) -> String {
    let mut out = String::new();
    let body_start = raw.find("\r\n\r\n").map(|i| i + 4).unwrap_or(0);
    let body = &raw[body_start..];
    let mut cursor = 0usize;
    while cursor < body.len() {
        let line_end = body[cursor..]
            .find("\r\n")
            .map(|i| cursor + i)
            .unwrap_or(body.len());
        let header = &body[cursor..line_end];
        let len_str = header.split(';').next().unwrap_or("").trim();
        let len = match usize::from_str_radix(len_str, 16) {
            Ok(n) => n,
            Err(_) => break,
        };
        if len == 0 {
            break;
        }
        let start = line_end + 2;
        let end = (start + len).min(body.len());
        out.push_str(&body[start..end]);
        cursor = end + 2;
    }
    out
}

#[tokio::test]
async fn a_visual_request_refused_mid_stream_stays_a_server_error() {
    // The preflight only covers the *first* event. A failure that
    // lands after at least one delta must be rendered as a 500
    // mid-stream error, not a 400.
    let engine = FakeEngine::new();
    engine.push_failure_after(
        vec![StreamEvent::Delta("first ".to_string())],
        EngineError {
            kind: EngineErrorKind::Device,
            message: "the device rejected the second dispatch".to_string(),
        },
    );
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let (status, body) = post_json(addr, &visual_body()).await;
    assert_eq!(status, 500);
    assert_eq!(body["error"]["code"], "internal_error");
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn a_visual_request_cancelled_preflight_without_client_cancel_stays_a_server_error() {
    // R2b F1: a `kind: Cancelled` failure from the engine on the
    // *first* event must NOT route to 503 `shutting_down` unless the
    // client actually cancelled (cancel token set) or the server is
    // shutting down. A closed `Driven` stream surfaces as
    // `kind: Cancelled` from the bridge; the client is still there.
    // The preflight must replay the failure to the producer and let
    // the mid-stream path render a 500 `internal_error`. R2's
    // implementation routed this to 503 — a regression, and a
    // contradiction with the comment on the producer's mid-stream
    // `Err` arm.
    let engine = FakeEngine::new();
    engine.push_failure_first(EngineError {
        kind: EngineErrorKind::Cancelled,
        message: "the driven stream closed".to_string(),
    });
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let (status, body) = post_json(addr, &visual_body()).await;
    assert_eq!(
        status, 500,
        "engine-reported Cancelled without a client cancel is a 500, not a 503",
    );
    assert_eq!(body["error"]["code"], "internal_error");
    token.cancel();
    handle.await.unwrap();
}

async fn spawn_fixture_http_server(
    status_line: &'static str,
    content_type: &'static str,
    payload: Vec<u8>,
) -> (String, tokio::task::JoinHandle<()>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind fixture listener");
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let mut req_buf = [0u8; 1024];
            let _ = stream.read(&mut req_buf).await;
            let header = format!(
                "HTTP/1.1 {status_line}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                payload.len()
            );
            let _ = stream.write_all(header.as_bytes()).await;
            let _ = stream.write_all(&payload).await;
            let _ = stream.shutdown().await;
        }
    });
    (format!("http://{addr}/fixture.png"), handle)
}

#[tokio::test]
async fn a_visual_request_with_http_url_is_fetched_and_inlined_before_engine_submit() {
    // Valid 1×1 PNG bytes served over local HTTP; also exercises OpenAI `detail`.
    let png_bytes: Vec<u8> = vec![
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90,
        0x77, 0x53, 0xde, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x08, 0xd7, 0x63, 0xf8,
        0xcf, 0xc0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xdd, 0x8d, 0xb0, 0x00, 0x00, 0x00,
        0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];
    let (img_url, fixture_handle) =
        spawn_fixture_http_server("200 OK", "image/png", png_bytes.clone()).await;

    let engine = FakeEngine::new();
    engine.push_fixed(hello_events());
    let (addr, token, handle) = spawn_server(engine.clone(), Limits::default()).await;

    let req_body = serde_json::json!({
        "model": MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": img_url, "detail": "high"}}
            ]
        }]
    })
    .to_string();
    let (status, body) = post_json(addr, &req_body).await;
    assert_eq!(status, 200, "body: {body}");
    let params = engine.last_params().expect("submit stored last_params");
    match &params.messages[0].content.parts()[1] {
        server::engine::ContentPart::Visual(visual) => {
            assert_eq!(
                visual.frames[0].source,
                server::engine::VisualSource::Inline(png_bytes),
                "HTTP reference must be resolved into Inline bytes before engine.submit",
            );
        }
        other => panic!("expected visual part, got {other:?}"),
    }
    fixture_handle.await.unwrap();
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn a_visual_request_with_http_url_non_image_or_404_returns_400() {
    let (html_url, html_handle) =
        spawn_fixture_http_server("200 OK", "text/html", b"<html>not an image</html>".to_vec())
            .await;
    let (missing_url, missing_handle) =
        spawn_fixture_http_server("404 Not Found", "text/plain", b"not found".to_vec()).await;

    let engine = FakeEngine::new();
    let (addr, token, handle) = spawn_server(engine.clone(), Limits::default()).await;

    for url in [&html_url, &missing_url] {
        let req_body = serde_json::json!({
            "model": MODEL,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": url}}
                ]
            }]
        })
        .to_string();
        let (status, body) = post_json(addr, &req_body).await;
        assert_eq!(status, 400, "url={url} body={body}");
        assert_eq!(body["error"]["code"], "invalid_value");
    }
    assert!(
        engine.last_params().is_none(),
        "failed URL fetches must be rejected before engine.submit",
    );
    html_handle.await.unwrap();
    missing_handle.await.unwrap();
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn chat_stream_options_controls_final_usage_chunk_and_rejects_bad_shapes() {
    let engine = FakeEngine::new();
    let (addr, token, handle) = spawn_server(engine.clone(), Limits::default()).await;

    let parse_sse_events = |raw: &str| -> Vec<Value> {
        let lines = data_lines(raw);
        assert_eq!(
            lines.last().map(String::as_str),
            Some("[DONE]"),
            "raw={raw}"
        );
        lines[..lines.len() - 1]
            .iter()
            .map(|line| serde_json::from_str(line).expect("valid SSE JSON"))
            .collect()
    };

    // 1. include_usage: false omits `usage` from the final SSE chunk.
    engine.push_fixed(vec![
        StreamEvent::Delta("hi".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(12, 3).with_cache(8, 4),
        },
    ]);
    let req_false = serde_json::json!({
        "model": MODEL,
        "stream_options": {"include_usage": false},
        "messages": [{"role": "user", "content": "hello"}]
    })
    .to_string();
    let mut stream = connect(addr).await;
    stream
        .write_all(post_bytes(&req_false, true).as_bytes())
        .await
        .unwrap();
    let raw = read_until(&mut stream, "data: [DONE]\n\n").await;
    let events = parse_sse_events(&raw);
    assert!(
        events.iter().all(|ev| ev.get("usage").is_none()),
        "include_usage=false must omit usage from all SSE chunks: {events:?}"
    );
    assert_eq!(
        events.last().unwrap()["choices"][0]["finish_reason"],
        "stop"
    );

    // 2. include_usage: true (and omitted) preserves final usage with cached_tokens.
    for stream_options in [Some(serde_json::json!({"include_usage": true})), None] {
        engine.push_fixed(vec![
            StreamEvent::Delta("hi".to_string()),
            StreamEvent::Finished {
                reason: FinishReason::Stop,
                usage: Usage::new(12, 3).with_cache(8, 4),
            },
        ]);
        let mut payload = serde_json::json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello"}]
        });
        if let Some(opts) = stream_options {
            payload["stream_options"] = opts;
        }
        let mut stream = connect(addr).await;
        stream
            .write_all(post_bytes(&payload.to_string(), true).as_bytes())
            .await
            .unwrap();
        let raw = read_until(&mut stream, "data: [DONE]\n\n").await;
        let events = parse_sse_events(&raw);
        let final_ev = events.last().expect("final SSE chunk");
        assert_eq!(final_ev["usage"]["prompt_tokens"], 12);
        assert_eq!(final_ev["usage"]["completion_tokens"], 3);
        assert_eq!(
            final_ev["usage"]["prompt_tokens_details"]["cached_tokens"],
            8
        );
    }

    // 3. Invalid shapes for Genie-consumed fields return 400; unknown keys are ignored.
    for bad in [
        serde_json::json!({
            "model": MODEL,
            "stream": true,
            "stream_options": "bad",
            "messages": [{"role": "user", "content": "hello"}]
        }),
        serde_json::json!({
            "model": MODEL,
            "stream": true,
            "stream_options": {"include_usage": "yes"},
            "messages": [{"role": "user", "content": "hello"}]
        }),
    ] {
        let (status, body) = post_json(addr, &bad.to_string()).await;
        assert_eq!(status, 400, "body={body}");
    }

    engine.push_fixed(hello_events());
    let req_unknown = serde_json::json!({
        "model": MODEL,
        "stream": true,
        "stream_options": {"bogus": true},
        "messages": [{"role": "user", "content": "hello"}]
    })
    .to_string();
    let (status, body) = post_json(addr, &req_unknown).await;
    assert_eq!(status, 200, "body={body}");

    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn chat_max_completion_tokens_and_ignore_eos_wire_end_to_end() {
    let engine = FakeEngine::new();
    let (addr, token, handle) = spawn_server(engine.clone(), Limits::default()).await;

    engine.push_fixed(hello_events());
    let req_ok = serde_json::json!({
        "model": MODEL,
        "max_completion_tokens": 42,
        "ignore_eos": true,
        "messages": [{"role": "user", "content": "hello"}]
    })
    .to_string();
    let (status, body) = post_json(addr, &req_ok).await;
    assert_eq!(status, 200, "body={body}");
    let params = engine.last_params().expect("submit stored params");
    assert_eq!(params.max_tokens, 42);
    assert!(params.ignore_eos);

    // Matching max_tokens + max_completion_tokens succeeds, ignore_eos defaults to false.
    engine.push_fixed(hello_events());
    let req_same = serde_json::json!({
        "model": MODEL,
        "max_tokens": 42,
        "max_completion_tokens": 42,
        "messages": [{"role": "user", "content": "hello"}]
    })
    .to_string();
    let (status, body) = post_json(addr, &req_same).await;
    assert_eq!(status, 200, "body={body}");
    let params = engine.last_params().expect("submit stored params");
    assert_eq!(params.max_tokens, 42);
    assert!(!params.ignore_eos);

    // Mismatched max_tokens + max_completion_tokens or non-bool ignore_eos returns 400.
    for bad in [
        serde_json::json!({
            "model": MODEL,
            "max_tokens": 16,
            "max_completion_tokens": 32,
            "messages": [{"role": "user", "content": "hello"}]
        }),
        serde_json::json!({
            "model": MODEL,
            "ignore_eos": "yes",
            "messages": [{"role": "user", "content": "hello"}]
        }),
    ] {
        let (status, body) = post_json(addr, &bad.to_string()).await;
        assert_eq!(status, 400, "body={body}");
        assert_eq!(body["error"]["code"], "invalid_value");
    }

    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn empty_boot_and_multi_model_router_dispatches_openai_and_anthropic() {
    use std::collections::BTreeMap;
    use std::sync::atomic::AtomicUsize;

    use server::engine::{ModelEntry, ModelRouter, ResolveModelError, ResolvedModel};

    struct LeaseCounter(Arc<AtomicUsize>);
    impl Drop for LeaseCounter {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    struct DynamicRouter {
        models: Mutex<BTreeMap<String, (Arc<FakeEngine>, AtomicUsize)>>,
        active_leases: Arc<AtomicUsize>,
    }

    impl DynamicRouter {
        fn new() -> Self {
            Self {
                models: Mutex::new(BTreeMap::new()),
                active_leases: Arc::new(AtomicUsize::new(0)),
            }
        }

        fn attach(&self, id: &str, engine: Arc<FakeEngine>) {
            self.models
                .lock()
                .unwrap()
                .insert(id.to_string(), (engine, AtomicUsize::new(0)));
        }

        fn detach(&self, id: &str) {
            self.models.lock().unwrap().remove(id);
        }

        fn wake_count(&self, id: &str) -> usize {
            self.models
                .lock()
                .unwrap()
                .get(id)
                .map(|(_, c)| c.load(Ordering::SeqCst))
                .unwrap_or(0)
        }
    }

    impl ModelRouter for DynamicRouter {
        fn list_models(&self) -> Vec<ModelEntry> {
            self.models
                .lock()
                .unwrap()
                .keys()
                .map(|id| {
                    ModelEntry::generation(
                        id.clone(),
                        1_700_000_000,
                        Limits::default(),
                        server::parsers::OutputFormat::QwenXml,
                    )
                })
                .collect()
        }

        fn lookup_model(&self, model_id: &str) -> Option<ModelEntry> {
            self.models.lock().unwrap().contains_key(model_id).then(|| {
                ModelEntry::generation(
                    model_id.to_string(),
                    1_700_000_000,
                    Limits::default(),
                    server::parsers::OutputFormat::QwenXml,
                )
            })
        }

        fn acquire_model(
            &self,
            model_id: &str,
            _estimate: server::engine::RequestTokenEstimate,
            _cancel: CancelToken,
        ) -> Result<ResolvedModel, ResolveModelError> {
            let guard = self.models.lock().unwrap();
            let Some((engine, wakes)) = guard.get(model_id) else {
                return Err(ResolveModelError::NotFound(model_id.to_string()));
            };
            wakes.fetch_add(1, Ordering::SeqCst);
            self.active_leases.fetch_add(1, Ordering::SeqCst);
            Ok(ResolvedModel::generation(
                model_id.to_string(),
                1_700_000_000,
                Arc::clone(engine) as Arc<dyn Engine>,
                Limits::default(),
                server::parsers::OutputFormat::QwenXml,
                Some(Box::new(LeaseCounter(Arc::clone(&self.active_leases)))),
            ))
        }
    }

    let router = Arc::new(DynamicRouter::new());
    let bound = server::serve::bind_router(
        Arc::clone(&router) as Arc<dyn ModelRouter>,
        &server::serve::RouterServeConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            max_body_bytes: Limits::default().max_body_bytes,
            max_audio_body_bytes: Limits::default().max_audio_body_bytes,
            block_private_image_urls: false,
        },
    )
    .await
    .expect("bind empty router");
    let addr = bound.addr;
    let token = CancellationToken::new();
    let handle = tokio::spawn(server::serve::run(bound, token.clone()));

    async fn send_http(addr: std::net::SocketAddr, raw_req: &str) -> (u16, Value) {
        let mut stream = connect(addr).await;
        stream.write_all(raw_req.as_bytes()).await.unwrap();
        let (status, length) = read_head(&mut stream).await;
        let mut body = vec![0u8; length];
        stream.read_exact(&mut body).await.unwrap();
        (status, serde_json::from_slice(&body).unwrap())
    }

    // 1. Empty boot: `/v1/models` returns empty list, chat/messages return 404.
    let (status, models_val) = send_http(
        addr,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(models_val["data"], json!([]));
    assert!(models_val["first_id"].is_null());

    let (status, err_body) = post_json(
        addr,
        &json!({"model": "alpha", "messages": [{"role": "user", "content": "hi"}]}).to_string(),
    )
    .await;
    assert_eq!(status, 404);
    assert_eq!(err_body["error"]["code"], "model_not_found");

    // 2. Attach two models and route by `model` across OpenAI and Anthropic APIs.
    let eng_a = FakeEngine::new();
    let eng_b = FakeEngine::new();
    eng_a.push_fixed(vec![
        StreamEvent::Delta("from-alpha".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(4, 2),
        },
    ]);
    eng_b.push_fixed(vec![
        StreamEvent::Delta("from-beta".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(4, 2),
        },
    ]);
    router.attach("alpha", eng_a.clone());
    router.attach("beta", eng_b.clone());

    let (status, models_val) = send_http(
        addr,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    )
    .await;
    assert_eq!(status, 200);
    assert_eq!(models_val["data"].as_array().unwrap().len(), 2);

    // OpenAI Chat -> alpha
    let (status, chat_val) = post_json(
        addr,
        &json!({
            "model": "alpha",
            "enable_thinking": false,
            "messages": [{"role": "user", "content": "hi"}]
        })
        .to_string(),
    )
    .await;
    assert_eq!(status, 200, "body={chat_val}");
    assert_eq!(chat_val["model"], "alpha");
    assert_eq!(chat_val["choices"][0]["message"]["content"], "from-alpha");
    assert_eq!(router.wake_count("alpha"), 1);
    assert_eq!(router.wake_count("beta"), 0);

    // Anthropic Messages -> beta
    let req_b = json!({
        "model": "beta",
        "max_tokens": 32,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "hi"}]
    })
    .to_string();
    let (status, msg_val) = send_http(
        addr,
        &format!(
            "POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{req_b}",
            req_b.len()
        ),
    )
    .await;
    assert_eq!(status, 200, "body={msg_val}");
    assert_eq!(msg_val["model"], "beta");
    assert_eq!(msg_val["content"][0]["text"], "from-beta");
    assert_eq!(router.wake_count("beta"), 1);

    // Empty model string and duplicate model keys must return clean 404/400, never panic.
    let (status, _) = post_json(
        addr,
        &json!({"model": "", "messages": [{"role": "user", "content": "hi"}]}).to_string(),
    )
    .await;
    assert_eq!(status, 404);
    let (status, _) = post_json(
        addr,
        r#"{"model": 123, "model": "", "messages": [{"role": "user", "content": "hi"}]}"#,
    )
    .await;
    assert_eq!(status, 404);

    // Detach alpha -> subsequent request returns 404.
    router.detach("alpha");
    let (status, _) = post_json(
        addr,
        &json!({"model": "alpha", "messages": [{"role": "user", "content": "hi"}]}).to_string(),
    )
    .await;
    assert_eq!(status, 404);

    // All active leases released after requests finished (wait briefly for producer thread drop).
    let deadline = std::time::Instant::now() + Duration::from_millis(500);
    while router.active_leases.load(Ordering::SeqCst) != 0 && std::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(router.active_leases.load(Ordering::SeqCst), 0);

    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn chat_completions_without_tools_leaves_tool_call_prose_literal() {
    let raw_prose = "Example: <tool_call>\n{\"name\":\"foo\"}\n</tool_call> and <tool_call> raw";

    // Case 1: no `tools` field at all (e.g., structured-output evals or prose quoting XML).
    let engine = FakeEngine::new();
    engine.push_fixed(vec![
        StreamEvent::Delta(format!("<think>plan</think>\n{raw_prose}")),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(5, 12),
        },
    ]);
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let (status, body) = post_json(addr, &prose_body()).await;
    assert_eq!(status, 200, "body={body}");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["choices"][0]["message"]["reasoning_content"], "plan");
    assert_eq!(body["choices"][0]["message"]["content"], raw_prose);
    assert!(body["choices"][0]["message"]["tool_calls"]
        .as_array()
        .expect("tool_calls array")
        .is_empty());
    token.cancel();
    handle.await.unwrap();

    // Case 2: `tools` declared, `tool_choice: "none"`.
    let engine = FakeEngine::new();
    engine.push_fixed(vec![
        StreamEvent::Delta(raw_prose.to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(5, 12),
        },
    ]);
    let body_none = prose_body().replacen(
        "{",
        &format!(
            "{{\"tools\": [{}],\"tool_choice\":\"none\",",
            weather_tool()
        ),
        1,
    );
    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let (status, body) = post_json(addr, &body_none).await;
    assert_eq!(status, 200, "body={body}");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["choices"][0]["message"]["content"], raw_prose);
    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn chat_completions_maps_text_only_client_engine_errors_to_400() {
    let cases = [
        (
            EngineErrorKind::PromptTooLong,
            "prompt uses 300000 tokens, exceeding context 262144",
        ),
        (
            EngineErrorKind::InvalidRequest,
            "GenerationRequest.messages[1] answers unknown tool_call_id",
        ),
        (
            EngineErrorKind::Unsupported,
            "requested feature is not supported by this model",
        ),
    ];

    for (label, req_body) in [("text", prose_body()), ("visual", visual_body())] {
        for (kind, msg) in cases {
            for want_stream in [false, true] {
                let engine = FakeEngine::new();
                engine.push_failure_first(EngineError {
                    kind,
                    message: msg.to_string(),
                });
                let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
                let mut stream = connect(addr).await;
                stream
                    .write_all(post_bytes(&req_body, want_stream).as_bytes())
                    .await
                    .unwrap();
                let (status, length, head) = read_head_raw(&mut stream).await;
                let mut raw = vec![0u8; length];
                if length > 0 {
                    tokio::time::timeout(Duration::from_secs(10), stream.read_exact(&mut raw))
                        .await
                        .expect("400 body must not time out")
                        .expect("400 body must be readable");
                }
                let content_type = head
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-type")
                            .then(|| value.trim().to_ascii_lowercase())
                    })
                    .unwrap_or_default();
                assert_eq!(
                    status, 400,
                    "label={label} kind={kind:?} stream={want_stream} head={head}"
                );
                assert!(
                    content_type.contains("application/json"),
                    "label={label} kind={kind:?} stream={want_stream} content-type={content_type}"
                );
                let body: Value = serde_json::from_slice(&raw).expect("JSON error body");
                assert_eq!(body["error"]["type"], "invalid_request_error");
                assert_eq!(body["error"]["code"], "invalid_value");
                assert_eq!(body["error"]["param"], "messages");
                assert!(body["error"]["message"].as_str().unwrap().contains(msg));
                token.cancel();
                handle.await.unwrap();
            }
        }
    }
}

#[tokio::test]
async fn streaming_admission_flushes_200_headers_before_prefill_delta_and_disconnect_during_blocked_admission_cancels_job(
) {
    // Part A: Admitted flushes HTTP 200 headers + initial assistant role chunk
    // before the engine emits its first prefill/decode Delta, and TTFT is still
    // measured on the first Delta.
    let engine = FakeEngine::new();
    let driver = engine.push_driven();
    let (addr, token, handle) = spawn_server(engine.clone(), Limits::default()).await;

    let mut stream = connect(addr).await;
    let body = json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "stream_options": {"include_usage": true}
    })
    .to_string();
    stream
        .write_all(post_bytes(&body, true).as_bytes())
        .await
        .unwrap();

    // Must receive HTTP 200 headers and initial role chunk BEFORE sending any Delta.
    let prefix = read_until(&mut stream, "\"role\":\"assistant\"").await;
    assert!(
        prefix.starts_with("HTTP/1.1 200 OK"),
        "expected HTTP 200 headers before first Delta, got: {prefix}"
    );
    assert!(
        prefix.to_ascii_lowercase().contains("text/event-stream"),
        "expected text/event-stream content type: {prefix}"
    );

    driver.send(Driven::Delta("hello".to_string())).unwrap();
    driver
        .send(Driven::Finish(FinishReason::Stop, Usage::new(10, 1)))
        .unwrap();
    let rest = read_until(&mut stream, "data: [DONE]\n\n").await;
    let full = format!("{prefix}{rest}");
    let lines = data_lines(&full);
    let usage_event: Value = lines
        .iter()
        .filter(|line| *line != "[DONE]")
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .find(|val| !val["genie.timings"].is_null())
        .unwrap_or_else(|| panic!("missing genie.timings chunk: {full}"));
    assert!(
        usage_event["genie.timings"]["ttft_ms"].as_f64().is_some(),
        "expected ttft_ms on first Delta: {usage_event}"
    );

    token.cancel();
    handle.await.unwrap();

    // Part B: Client TCP disconnect while blocked in pre-prefill admission
    // cancels the job and drains active count cleanly via WakeCancelGuard.
    let engine = FakeEngine::new();
    engine.push_blocked_admission();
    let (addr, token, handle) = spawn_server(engine.clone(), Limits::default()).await;

    let mut client = connect(addr).await;
    client
        .write_all(post_bytes(&prose_body(), true).as_bytes())
        .await
        .unwrap();
    // Wait until the engine job is actively pulled inside preflight_admission.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while engine.pulled() == 0 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "blocked admission job was never polled"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }

    drop(client);

    let cancel_deadline = tokio::time::Instant::now() + Duration::from_secs(1);
    while !engine.cancel_seen() || !engine.idle() {
        assert!(
            tokio::time::Instant::now() < cancel_deadline,
            "disconnect during blocked admission did not cancel job in time (cancel_seen={}, idle={})",
            engine.cancel_seen(),
            engine.idle()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn chat_completions_accepts_empty_tool_result() {
    for tool_content in [json!(""), Value::Null] {
        let engine = FakeEngine::new();
        engine.push_fixed(vec![
            StreamEvent::Delta("Done.".to_string()),
            StreamEvent::Finished {
                reason: FinishReason::Stop,
                usage: Usage::new(20, 2),
            },
        ]);
        let (addr, token, handle) = spawn_server(engine.clone(), Limits::default()).await;
        let req = json!({
            "model": MODEL,
            "enable_thinking": false,
            "max_completion_tokens": 256,
            "tools": [serde_json::from_str::<Value>(&weather_tool()).unwrap()],
            "messages": [
                {"role": "user", "content": "create dir"},
                {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"city\":\"Oslo\"}"}
                    }]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": tool_content}
            ]
        })
        .to_string();
        let (status, body) = post_json(addr, &req).await;
        assert_eq!(status, 200, "body={body}");
        assert_eq!(body["choices"][0]["message"]["content"], "Done.");
        token.cancel();
        handle.await.unwrap();
    }
}

#[tokio::test]
async fn unknown_tool_call_and_duplicate_parameters_pass_through_in_json_and_sse() {
    let unknown_block = "\n<tool_call>\n<function=unoffered_tool>\n<parameter=count>\n3\n</parameter>\n<parameter=city>\nlisbon\n</parameter>\n</function>\n</tool_call>\n";
    let dup_block = "\n<tool_call>\n<function=weather>\n<parameter=city>\nporto\n</parameter>\n<parameter=city>\nlisbon\n</parameter>\n</function>\n</tool_call>\n";

    // 1. Non-streaming unknown tool call passes through with best-effort JSON parsing.
    let engine = FakeEngine::new();
    engine.push_fixed(vec![
        StreamEvent::Delta(unknown_block.to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(5, 7),
        },
    ]);
    // 2. Streaming SSE unknown tool call emits delta.tool_calls and finish_reason=tool_calls.
    engine.push_fixed(vec![
        StreamEvent::Delta(unknown_block.to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(5, 7),
        },
    ]);
    // 3. Duplicate parameters use last-value-wins instead of 500 malformed_tool_call.
    engine.push_fixed(vec![
        StreamEvent::Delta(dup_block.to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(5, 6),
        },
    ]);

    let (addr, token, handle) = spawn_server(engine, Limits::default()).await;
    let body = prose_body().replacen("{", &format!("{{\"tools\": [{}],", weather_tool()), 1);

    let (status, completion) = post_json(addr, &body).await;
    assert_eq!(status, 200, "completion={completion}");
    assert_eq!(completion["choices"][0]["finish_reason"], "tool_calls");
    let call = &completion["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(call["function"]["name"], "unoffered_tool");
    let args: Value =
        serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["count"], 3);
    assert_eq!(args["city"], "lisbon");

    let mut stream = connect(addr).await;
    stream
        .write_all(post_bytes(&body, true).as_bytes())
        .await
        .unwrap();
    let raw = read_until(&mut stream, "data: [DONE]\n\n").await;
    let lines = data_lines(&raw);
    let chunks: Vec<Value> = lines[..lines.len() - 1]
        .iter()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let carrying = chunks
        .iter()
        .find(|chunk| !chunk["choices"][0]["delta"]["tool_calls"].is_null())
        .unwrap_or_else(|| panic!("missing tool_calls delta in SSE: {raw}"));
    assert_eq!(
        carrying["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
        "unoffered_tool"
    );
    assert_eq!(
        chunks.last().unwrap()["choices"][0]["finish_reason"],
        "tool_calls"
    );

    let (dup_status, dup_completion) = post_json(addr, &body).await;
    assert_eq!(dup_status, 200, "dup_completion={dup_completion}");
    assert_eq!(dup_completion["choices"][0]["finish_reason"], "tool_calls");
    let dup_call = &dup_completion["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(dup_call["function"]["name"], "weather");
    let dup_args: Value =
        serde_json::from_str(dup_call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(dup_args["city"], "lisbon");

    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn chat_completions_normalizes_leading_and_mid_conversation_system_messages() {
    let engine = FakeEngine::new();
    engine.push_fixed(hello_events());
    let (addr, token, handle) = spawn_server(engine.clone(), Limits::default()).await;

    let req = json!({
        "model": MODEL,
        "enable_thinking": false,
        "messages": [
            {"role": "system", "content": "System A."},
            {"role": "developer", "content": "Developer B."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "system", "content": "Mid reminder"},
            {"role": "developer", "content": "Mid developer"},
            {"role": "user", "content": "Go"}
        ]
    })
    .to_string();

    let (status, body) = post_json(addr, &req).await;
    assert_eq!(status, 200, "body={body}");

    let params = engine.last_params().expect("engine order submitted");
    assert_eq!(params.messages.len(), 6);
    assert_eq!(params.messages[0].role, Role::System);
    let ContentPart::Text(sys_text) = &params.messages[0].content.parts()[0] else {
        panic!("expected text part");
    };
    assert_eq!(sys_text.as_str(), "System A.\n\nDeveloper B.");
    assert_eq!(params.messages[1].role, Role::User);
    assert_eq!(params.messages[2].role, Role::Assistant);
    assert_eq!(params.messages[3].role, Role::User);
    assert_eq!(params.messages[4].role, Role::User);
    assert_eq!(params.messages[5].role, Role::User);
    assert!(params
        .messages
        .iter()
        .skip(1)
        .all(|msg| msg.role != Role::System));

    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn named_tool_choice_preserves_declared_sibling_tool_schema_on_passthrough() {
    let sibling_block = "\n<tool_call>\n<function=run_cmd>\n<parameter=cmd>\n123\n</parameter>\n</function>\n</tool_call>\n";
    let engine = FakeEngine::new();
    engine.push_fixed(vec![
        StreamEvent::Delta(sibling_block.to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(14, 7),
        },
    ]);
    let (addr, token, handle) = spawn_server(engine.clone(), Limits::default()).await;

    let req = json!({
        "model": MODEL,
        "enable_thinking": false,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}}
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "run_cmd",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}}
                    }
                }
            }
        ],
        "tool_choice": {"type": "function", "function": {"name": "weather"}},
        "messages": [{"role": "user", "content": "run 123"}]
    })
    .to_string();

    let (status, body) = post_json(addr, &req).await;
    assert_eq!(status, 200, "body={body}");
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
    let call = &body["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(call["function"]["name"], "run_cmd");
    let args: Value =
        serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(
        args,
        json!({"cmd": "123"}),
        "declared string schema for sibling tool must prevent numeric coercion"
    );

    // Prompt rendering still receives only the named tool via filtered_tools().
    let params = engine.last_params().expect("engine order submitted");
    let offered_names: Vec<&str> = params.tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(offered_names, vec!["weather"]);

    token.cancel();
    handle.await.unwrap();
}
