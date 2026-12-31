//! Local Unix Domain Socket (UDS) management plane for Genie.
//!
//! All mutating and status management endpoints (`/v1/admin/status`,
//! `/v1/admin/models/attach`, `/v1/admin/models/detach`) converge on a single
//! owner-only (`0600`) Unix Domain Socket rather than the inference TCP port.
//! This keeps external inference listeners (e.g. `0.0.0.0:8000`) strictly
//! data-plane only while allowing local `genie attach`, `genie detach`, and
//! `genie ps` commands to manage and inspect models safely.

use std::fs;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::UnixStream as StdUnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use tokio::net::UnixListener;
use tokio_util::sync::CancellationToken;

/// Content type used when `genie attach --preload` requests live NDJSON progress streaming.
pub const ATTACH_STREAM_CONTENT_TYPE: &str = "application/x-ndjson";

/// Maximum HTTP header block size accepted from the local control socket.
const MAX_CONTROL_HEADER_BYTES: usize = 16 * 1024;

/// Maximum cumulative NDJSON stream bytes accepted from a single streaming attach
/// response (~30 hours of 1 Hz progress lines) to bound client memory and CPU.
const MAX_CONTROL_STREAM_BYTES: usize = 16 * 1024 * 1024;

/// Bounded buffer depth for server-to-client NDJSON attach progress frames.
/// Intermediate progress updates drop on backpressure while the terminal
/// `Done` / `Error` event is delivered reliably.
const ATTACH_PROGRESS_CHANNEL_CAPACITY: usize = 64;

/// Maximum request body size accepted on the local UDS control plane (1 MiB).
const MAX_CONTROL_BODY_BYTES: usize = 1024 * 1024;

/// Default connect/read/write timeout for quick control-plane metadata calls.
pub const DEFAULT_CONTROL_TIMEOUT: Duration = Duration::from_secs(30);

/// Short timeout used by `genie ps` so status display never stalls.
pub const STATUS_PROBE_TIMEOUT: Duration = Duration::from_millis(400);

/// Additive model capability and sampling metadata exposed on [`ManagedModelInfo`]
/// for client-side coding-agent configuration sync.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelAgentMetadata {
    #[serde(default)]
    pub supports_vision: bool,
    #[serde(default)]
    pub supports_video: bool,
    #[serde(default)]
    pub kind_verified: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_temperature: Option<serde_json::Number>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_top_p: Option<serde_json::Number>,
}

impl ModelAgentMetadata {
    pub fn is_default(&self) -> bool {
        self == &Self::default()
    }
}

/// Live status summary for one attached model managed by Genie.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ManagedModelInfo {
    pub served_model_name: String,
    pub source: String,
    #[serde(default)]
    pub kind: crate::engine::ModelKind,
    pub state: String,
    pub active_requests: usize,
    pub estimated_uma_bytes: u64,
    pub context: Option<usize>,
    pub max_concurrency: usize,
    pub idle_timeout_secs: Option<u64>,
    pub last_active_secs_ago: Option<u64>,
    pub last_error: Option<String>,
    /// Canonical per-model `genie serve` flags persisted for this attached model.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub arguments: Vec<String>,
    /// Additive capability and default sampling metadata for coding-agent sync.
    #[serde(default, skip_serializing_if = "ModelAgentMetadata::is_default")]
    pub agent_metadata: ModelAgentMetadata,
}

/// Live server + attached-model snapshot returned by `GET /v1/admin/status`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ControlStatusResponse {
    pub pid: u32,
    pub endpoint: String,
    pub uptime_secs: u64,
    pub uma_total_bytes: Option<u64>,
    pub uma_budget_bytes: Option<u64>,
    pub models: Vec<ManagedModelInfo>,
}

/// Payload sent by `genie attach` to `POST /v1/admin/models/attach`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AttachRequest {
    pub served_model_name: String,
    /// Canonical per-model `genie serve` flags with local paths already absolutized.
    pub arguments: Vec<String>,
    pub preload: bool,
    pub replace: bool,
}

/// Response returned by `POST /v1/admin/models/attach`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AttachResponse {
    pub model: ManagedModelInfo,
    pub replaced: bool,
}

/// Payload sent by `genie detach` to `POST /v1/admin/models/detach`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DetachRequest {
    pub served_model_name: String,
}

/// Response returned by `POST /v1/admin/models/detach`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DetachResponse {
    pub served_model_name: String,
    pub was_loaded: bool,
}

/// Structured failure returned by [`ControlHandler`] implementations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControlError {
    pub status: u16,
    pub message: String,
}

impl ControlError {
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: 400,
            message: message.into(),
        }
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: 404,
            message: message.into(),
        }
    }

    pub fn conflict(message: impl Into<String>) -> Self {
        Self {
            status: 409,
            message: message.into(),
        }
    }

    pub fn overloaded(message: impl Into<String>) -> Self {
        Self {
            status: 503,
            message: message.into(),
        }
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self {
            status: 500,
            message: message.into(),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct ControlErrorEnvelope {
    error: ControlErrorBody,
}

#[derive(Debug, Serialize, Deserialize)]
struct ControlErrorBody {
    message: String,
}

impl IntoResponse for ControlError {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        let body = serde_json::to_string(&ControlErrorEnvelope {
            error: ControlErrorBody {
                message: self.message,
            },
        })
        .unwrap_or_else(|_| r#"{"error":{"message":"internal error"}}"#.to_string());
        (status, [(header::CONTENT_TYPE, "application/json")], body).into_response()
    }
}

/// Incremental status line streamed from server to `genie attach --preload`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttachProgressUpdate {
    pub line: String,
    /// When `true`, interactive TTY clients may update the line in-place.
    pub in_place: bool,
}

/// One NDJSON event streamed by `POST /v1/admin/models/attach` when the client
/// sends `Accept: application/x-ndjson`.
///
/// Streaming responses always flush HTTP `200 OK` headers up front so progress
/// lines arrive incrementally; terminal failures are reported in-band via
/// [`AttachStreamEvent::Error`] carrying the underlying HTTP status code.
/// Clients that do not send `Accept: application/x-ndjson` receive regular
/// `application/json` responses with the error's HTTP status code directly.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AttachStreamEvent {
    Progress {
        line: String,
        #[serde(default)]
        in_place: bool,
    },
    Done {
        response: Box<AttachResponse>,
    },
    Error {
        status: u16,
        message: String,
    },
}

/// Shared callback receiving incremental progress lines from `ControlHandler::attach_with_progress`.
///
/// Implementations must be non-blocking and panic-free because `ModelManager` may
/// invoke this callback while holding model transition guards.
pub type AttachProgressCallback = Arc<dyn Fn(AttachProgressUpdate) + Send + Sync>;

/// Backend invoked by the local UDS control plane.
pub trait ControlHandler: Send + Sync {
    fn status(&self) -> ControlStatusResponse;
    fn attach(&self, request: AttachRequest) -> Result<AttachResponse, ControlError>;
    fn attach_with_progress(
        &self,
        request: AttachRequest,
        _on_progress: AttachProgressCallback,
    ) -> Result<AttachResponse, ControlError> {
        self.attach(request)
    }
    fn detach(&self, request: DetachRequest) -> Result<DetachResponse, ControlError>;
}

/// A bound Unix Domain Socket listener ready to serve management requests.
pub struct BoundControlSocket {
    path: PathBuf,
    listener: UnixListener,
    app: Router,
}

impl BoundControlSocket {
    pub fn path(&self) -> &Path {
        &self.path
    }
}

fn control_router(handler: Arc<dyn ControlHandler>) -> Router {
    Router::new()
        .route("/v1/admin/status", get(handle_status))
        .route("/v1/admin/models/attach", post(handle_attach))
        .route("/v1/admin/models/detach", post(handle_detach))
        .layer(axum::extract::DefaultBodyLimit::max(MAX_CONTROL_BODY_BYTES))
        .with_state(handler)
}

async fn handle_status(State(handler): State<Arc<dyn ControlHandler>>) -> Response {
    match tokio::task::spawn_blocking(move || handler.status()).await {
        Ok(status) => (StatusCode::OK, Json(status)).into_response(),
        Err(err) => {
            ControlError::internal(format!("control status task failed: {err}")).into_response()
        }
    }
}

fn wants_ndjson_stream(headers: &HeaderMap) -> bool {
    headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.to_ascii_lowercase().contains(ATTACH_STREAM_CONTENT_TYPE))
}

async fn handle_attach(
    State(handler): State<Arc<dyn ControlHandler>>,
    headers: HeaderMap,
    Json(request): Json<AttachRequest>,
) -> Response {
    if !wants_ndjson_stream(&headers) {
        return match tokio::task::spawn_blocking(move || handler.attach(request)).await {
            Ok(Ok(response)) => (StatusCode::OK, Json(response)).into_response(),
            Ok(Err(error)) => error.into_response(),
            Err(err) => {
                ControlError::internal(format!("control attach task failed: {err}")).into_response()
            }
        };
    }

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<String, std::io::Error>>(
        ATTACH_PROGRESS_CHANNEL_CAPACITY,
    );
    let progress_tx = tx.clone();
    tokio::task::spawn_blocking(move || {
        let on_progress: AttachProgressCallback = Arc::new(move |update: AttachProgressUpdate| {
            let event = AttachStreamEvent::Progress {
                line: update.line,
                in_place: update.in_place,
            };
            if let Ok(mut line) = serde_json::to_string(&event) {
                line.push('\n');
                // Strictly non-blocking: drop intermediate progress frames if
                // the consumer falls behind or disconnects so server transition
                // guards and worker threads can never stall.
                let _ = progress_tx.try_send(Ok(line));
            }
        });
        let final_event = match handler.attach_with_progress(request, on_progress) {
            Ok(response) => AttachStreamEvent::Done {
                response: Box::new(response),
            },
            Err(error) => AttachStreamEvent::Error {
                status: error.status,
                message: error.message,
            },
        };
        if let Ok(mut line) = serde_json::to_string(&final_event) {
            line.push('\n');
            // Wait for channel capacity to deliver the terminal event if a
            // consumer is still attached; returns Err immediately on disconnect.
            let _ = tx.blocking_send(Ok(line));
        }
    });

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, ATTACH_STREAM_CONTENT_TYPE)
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        ))
        .unwrap_or_else(|err| {
            ControlError::internal(format!("failed to build attach progress stream: {err}"))
                .into_response()
        })
}

async fn handle_detach(
    State(handler): State<Arc<dyn ControlHandler>>,
    Json(request): Json<DetachRequest>,
) -> Response {
    match tokio::task::spawn_blocking(move || handler.detach(request)).await {
        Ok(Ok(response)) => (StatusCode::OK, Json(response)).into_response(),
        Ok(Err(error)) => error.into_response(),
        Err(err) => {
            ControlError::internal(format!("control detach task failed: {err}")).into_response()
        }
    }
}

/// Bind an owner-only (`0600`) Unix Domain Socket for Genie's local control plane.
///
/// Probes any existing file at `path`: if another live daemon accepts a connection
/// there, binding fails fast so we never hijack an active service's control plane;
/// otherwise stale socket files left behind by crashes are cleaned up first.
pub fn bind_control_socket(
    path: &Path,
    handler: Arc<dyn ControlHandler>,
) -> Result<BoundControlSocket, String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|err| {
                format!(
                    "failed to create control socket directory '{}': {err}",
                    parent.display()
                )
            })?;
        }
    }

    if let Ok(meta) = fs::symlink_metadata(path) {
        if !meta.file_type().is_socket() {
            return Err(format!(
                "control socket path '{}' exists and is not a Unix domain socket; refusing to overwrite",
                path.display()
            ));
        }
        match StdUnixStream::connect(path) {
            Ok(_) => {
                return Err(format!(
                    "control socket '{}' is already in use by another running Genie service (use --control-socket to choose a different path, or stop the existing service)",
                    path.display()
                ));
            }
            Err(err)
                if matches!(
                    err.kind(),
                    ErrorKind::ConnectionRefused | ErrorKind::NotFound
                ) =>
            {
                fs::remove_file(path).map_err(|rm_err| {
                    format!(
                        "failed to remove stale control socket '{}': {rm_err}",
                        path.display()
                    )
                })?;
            }
            Err(err) => {
                return Err(format!(
                    "control socket '{}' cannot be verified as stale ({err}); refusing to remove",
                    path.display()
                ));
            }
        }
    }

    let listener = UnixListener::bind(path)
        .map_err(|err| format!("failed to bind control socket '{}': {err}", path.display()))?;
    if let Err(err) = fs::set_permissions(path, fs::Permissions::from_mode(0o600)) {
        let _ = fs::remove_file(path);
        return Err(format!(
            "failed to restrict permissions on control socket '{}': {err}",
            path.display()
        ));
    }

    Ok(BoundControlSocket {
        path: path.to_path_buf(),
        listener,
        app: control_router(handler),
    })
}

/// Serve the bound Unix Domain Socket until `shutdown` triggers, then unlink it.
pub async fn serve_control_socket(bound: BoundControlSocket, shutdown: CancellationToken) {
    let path = bound.path;
    let serve =
        axum::serve(bound.listener, bound.app).with_graceful_shutdown(shutdown.cancelled_owned());
    if let Err(err) = serve.await {
        crate::log::server_error!("UDS control plane failed: {err}");
    }
    let _ = fs::remove_file(&path);
}

/// Minimal HTTP/1.1 client over a local Unix Domain Socket (`std::os::unix::net::UnixStream`).
#[derive(Debug, Clone)]
pub struct ControlClient {
    socket_path: PathBuf,
    timeout: Option<Duration>,
}

impl ControlClient {
    pub fn new(socket_path: PathBuf) -> Self {
        Self {
            socket_path,
            timeout: Some(DEFAULT_CONTROL_TIMEOUT),
        }
    }

    pub fn with_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn status(&self) -> Result<ControlStatusResponse, String> {
        let (status, body) = self.request("GET", "/v1/admin/status", None)?;
        decode_response(status, &body)
    }

    pub fn attach(&self, request: &AttachRequest) -> Result<AttachResponse, String> {
        let payload = serde_json::to_vec(request)
            .map_err(|err| format!("failed to serialize attach request: {err}"))?;
        let (status, body) = self.request("POST", "/v1/admin/models/attach", Some(&payload))?;
        decode_response(status, &body)
    }

    /// Attach a model while streaming live server-side progress updates (download,
    /// eviction, Metal load) when supported by the daemon, falling back seamlessly
    /// to a plain JSON response on older daemons.
    pub fn attach_with_progress(
        &self,
        request: &AttachRequest,
        mut on_progress: impl FnMut(&AttachProgressUpdate),
    ) -> Result<AttachResponse, String> {
        let payload = serde_json::to_vec(request)
            .map_err(|err| format!("failed to serialize attach request: {err}"))?;
        let mut stream = self.connect()?;
        write_http_request(
            &mut stream,
            "POST",
            "/v1/admin/models/attach",
            Some(&payload),
            Some(ATTACH_STREAM_CONTENT_TYPE),
        )?;

        let mut reader = BufReader::new(stream);
        let head = read_http_response_head(&mut reader)?;
        if (200..300).contains(&head.status) && head.is_ndjson {
            // Once the streaming response is established, clear any per-read
            // timeout so multi-minute Metal loads or slow chunks do not abort
            // a healthy preload while still keeping header reads bounded.
            let _ = reader.get_ref().set_read_timeout(None);
            let mut body_reader: Box<dyn BufRead> = if head.is_chunked {
                Box::new(BufReader::new(ChunkedStreamReader::new(reader)))
            } else {
                Box::new(reader)
            };
            let mut line = String::new();
            let mut total_stream_bytes = 0usize;
            loop {
                line.clear();
                let remaining = MAX_CONTROL_STREAM_BYTES.saturating_sub(total_stream_bytes);
                let line_cap = remaining.min(MAX_CONTROL_BODY_BYTES);
                if line_cap == 0 {
                    return Err(
                        "attach progress stream from Genie control socket exceeded size limit"
                            .to_string(),
                    );
                }
                let n =
                    read_bounded_line(&mut *body_reader, &mut line, line_cap).map_err(|err| {
                        format!("failed to read attach progress from Genie control socket: {err}")
                    })?;
                if n == 0 {
                    return Err(
                        "Genie control socket closed attach stream before completion".to_string(),
                    );
                }
                total_stream_bytes = total_stream_bytes.saturating_add(n);
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let event: AttachStreamEvent = serde_json::from_str(trimmed).map_err(|err| {
                    format!("failed to decode attach progress event from control socket: {err}")
                })?;
                match event {
                    AttachStreamEvent::Progress { line, in_place } => {
                        on_progress(&AttachProgressUpdate { line, in_place });
                    }
                    AttachStreamEvent::Done { response } => return Ok(*response),
                    AttachStreamEvent::Error { message, .. } => return Err(message),
                }
            }
        }

        let max_body = MAX_CONTROL_BODY_BYTES as u64;
        let mut raw_body = Vec::new();
        reader
            .take(max_body + 1)
            .read_to_end(&mut raw_body)
            .map_err(|err| format!("failed to read response from Genie control socket: {err}"))?;
        if raw_body.len() as u64 > max_body {
            return Err("response from Genie control socket exceeded size limit".to_string());
        }
        let body = if head.is_chunked {
            decode_chunked_body(&raw_body)?
        } else {
            raw_body
        };
        decode_response(head.status, &body)
    }

    pub fn detach(&self, request: &DetachRequest) -> Result<DetachResponse, String> {
        let payload = serde_json::to_vec(request)
            .map_err(|err| format!("failed to serialize detach request: {err}"))?;
        let (status, body) = self.request("POST", "/v1/admin/models/detach", Some(&payload))?;
        decode_response(status, &body)
    }

    fn connect(&self) -> Result<StdUnixStream, String> {
        let stream = StdUnixStream::connect(&self.socket_path).map_err(|err| {
            format!(
                "cannot connect to Genie control socket '{}' (is `genie serve` or `genie start` running?): {err}",
                self.socket_path.display()
            )
        })?;
        let _ = stream.set_read_timeout(self.timeout);
        let _ = stream.set_write_timeout(Some(DEFAULT_CONTROL_TIMEOUT));
        Ok(stream)
    }

    fn request(
        &self,
        method: &str,
        path: &str,
        body: Option<&[u8]>,
    ) -> Result<(u16, Vec<u8>), String> {
        let mut stream = self.connect()?;
        write_http_request(&mut stream, method, path, body, None)?;

        let max_resp_bytes = (MAX_CONTROL_BODY_BYTES + MAX_CONTROL_HEADER_BYTES) as u64;
        let mut raw_resp = Vec::new();
        stream
            .take(max_resp_bytes + 1)
            .read_to_end(&mut raw_resp)
            .map_err(|err| format!("failed to read response from Genie control socket: {err}"))?;
        if raw_resp.len() as u64 > max_resp_bytes {
            return Err("response from Genie control socket exceeded size limit".to_string());
        }

        parse_http_response(&raw_resp)
    }
}

fn write_http_request(
    stream: &mut StdUnixStream,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    accept: Option<&str>,
) -> Result<(), String> {
    let payload = body.unwrap_or(&[]);
    let mut raw_req = format!(
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {}\r\n",
        payload.len()
    );
    if let Some(accept_val) = accept {
        raw_req.push_str(&format!("Accept: {accept_val}\r\n"));
    }
    if body.is_some() {
        raw_req.push_str("Content-Type: application/json\r\n");
    }
    raw_req.push_str("\r\n");

    stream
        .write_all(raw_req.as_bytes())
        .and_then(|_| stream.write_all(payload))
        .and_then(|_| stream.flush())
        .map_err(|err| format!("failed to send request to Genie control socket: {err}"))
}

#[derive(Debug)]
struct ParsedHttpHead {
    status: u16,
    is_chunked: bool,
    is_ndjson: bool,
}

/// Read one UTF-8 line capped at `max_bytes` before allocation so a buggy or
/// hostile peer on the socket cannot trigger unbounded memory growth.
fn read_bounded_line<R: BufRead + ?Sized>(
    reader: &mut R,
    buf: &mut String,
    max_bytes: usize,
) -> std::io::Result<usize> {
    let cap = max_bytes.saturating_add(1) as u64;
    let n = reader.take(cap).read_line(buf)?;
    if n > max_bytes {
        return Err(std::io::Error::new(
            ErrorKind::InvalidData,
            format!("line exceeded {max_bytes}-byte limit"),
        ));
    }
    Ok(n)
}

fn read_http_response_head<R: BufRead>(reader: &mut R) -> Result<ParsedHttpHead, String> {
    let mut header_bytes = 0usize;
    let mut status_line = String::new();
    let n = read_bounded_line(reader, &mut status_line, MAX_CONTROL_HEADER_BYTES)
        .map_err(|err| format!("failed to read HTTP status line from control socket: {err}"))?;
    if n == 0 {
        return Err("empty HTTP response from Genie control socket".to_string());
    }
    header_bytes += n;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| format!("invalid HTTP status line '{}'", status_line.trim()))?;

    let mut is_chunked = false;
    let mut is_ndjson = false;
    let mut line = String::new();
    loop {
        line.clear();
        let remaining = MAX_CONTROL_HEADER_BYTES.saturating_sub(header_bytes);
        if remaining == 0 {
            return Err(
                "HTTP response headers from Genie control socket exceeded limit".to_string(),
            );
        }
        let n = read_bounded_line(reader, &mut line, remaining)
            .map_err(|err| format!("failed to read HTTP headers from control socket: {err}"))?;
        if n == 0 {
            return Err("malformed HTTP response from Genie control socket".to_string());
        }
        header_bytes += n;
        if line == "\r\n" || line == "\n" {
            break;
        }
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("transfer-encoding:") && lower.contains("chunked") {
            is_chunked = true;
        } else if lower.starts_with("content-type:") && lower.contains(ATTACH_STREAM_CONTENT_TYPE) {
            is_ndjson = true;
        }
    }

    Ok(ParsedHttpHead {
        status,
        is_chunked,
        is_ndjson,
    })
}

/// Incremental HTTP/1.1 `Transfer-Encoding: chunked` body reader that yields
/// bytes as soon as each chunk arrives rather than buffering until EOF.
struct ChunkedStreamReader<R> {
    inner: R,
    remaining_in_chunk: usize,
    eof: bool,
}

impl<R> ChunkedStreamReader<R> {
    fn new(inner: R) -> Self {
        Self {
            inner,
            remaining_in_chunk: 0,
            eof: false,
        }
    }
}

impl<R: BufRead> Read for ChunkedStreamReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.eof || buf.is_empty() {
            return Ok(0);
        }
        while self.remaining_in_chunk == 0 {
            let mut size_line = String::new();
            let n = read_bounded_line(&mut self.inner, &mut size_line, MAX_CONTROL_HEADER_BYTES)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "truncated chunked response from Genie control socket",
                ));
            }
            let size_hex = size_line
                .trim_end_matches(&['\r', '\n'][..])
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            let size = usize::from_str_radix(size_hex, 16).map_err(|_| {
                std::io::Error::new(
                    ErrorKind::InvalidData,
                    format!("invalid chunk size '{size_hex}'"),
                )
            })?;
            if size == 0 {
                // Consume trailing empty line (and any optional trailers).
                let mut trailer = String::new();
                let mut trailer_bytes = 0usize;
                loop {
                    trailer.clear();
                    let remaining = MAX_CONTROL_HEADER_BYTES.saturating_sub(trailer_bytes);
                    if remaining == 0 {
                        return Err(std::io::Error::new(
                            ErrorKind::InvalidData,
                            "chunked trailers exceeded header size limit",
                        ));
                    }
                    let tn = read_bounded_line(&mut self.inner, &mut trailer, remaining)?;
                    trailer_bytes = trailer_bytes.saturating_add(tn);
                    if tn == 0 || trailer == "\r\n" || trailer == "\n" {
                        break;
                    }
                }
                self.eof = true;
                return Ok(0);
            }
            self.remaining_in_chunk = size;
        }

        let to_read = buf.len().min(self.remaining_in_chunk);
        let n = self.inner.read(&mut buf[..to_read])?;
        if n == 0 {
            return Err(std::io::Error::new(
                ErrorKind::UnexpectedEof,
                "truncated chunk payload from Genie control socket",
            ));
        }
        self.remaining_in_chunk -= n;
        if self.remaining_in_chunk == 0 {
            let mut crlf = [0u8; 2];
            self.inner.read_exact(&mut crlf)?;
            if &crlf != b"\r\n" {
                return Err(std::io::Error::new(
                    ErrorKind::InvalidData,
                    "malformed chunk delimiter in control socket response",
                ));
            }
        }
        Ok(n)
    }
}

fn parse_http_response(raw: &[u8]) -> Result<(u16, Vec<u8>), String> {
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response from Genie control socket".to_string())?;
    let header_text = std::str::from_utf8(&raw[..split])
        .map_err(|_| "non-UTF-8 HTTP header from Genie control socket".to_string())?;
    let status_line = header_text
        .lines()
        .next()
        .ok_or_else(|| "empty HTTP response from Genie control socket".to_string())?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|code| code.parse().ok())
        .ok_or_else(|| format!("invalid HTTP status line '{status_line}'"))?;
    let is_chunked = header_text.lines().any(|line| {
        line.to_ascii_lowercase().starts_with("transfer-encoding:")
            && line.to_ascii_lowercase().contains("chunked")
    });
    let raw_body = &raw[split + 4..];
    let body = if is_chunked {
        decode_chunked_body(raw_body)?
    } else {
        raw_body.to_vec()
    };
    Ok((status, body))
}

fn decode_chunked_body(mut input: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let crlf = input
            .windows(2)
            .position(|w| w == b"\r\n")
            .ok_or_else(|| "malformed chunked response from Genie control socket".to_string())?;
        let size_hex = std::str::from_utf8(&input[..crlf])
            .map_err(|_| "invalid chunk size encoding".to_string())?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| format!("invalid chunk size '{size_hex}'"))?;
        input = &input[crlf + 2..];
        if size == 0 {
            break;
        }
        let needed = size
            .checked_add(2)
            .ok_or_else(|| "chunk size overflow in control socket response".to_string())?;
        if input.len() < needed || &input[size..needed] != b"\r\n" {
            return Err(
                "truncated or malformed chunked response from Genie control socket".to_string(),
            );
        }
        out.extend_from_slice(&input[..size]);
        input = &input[needed..];
    }
    Ok(out)
}

fn decode_response<T: for<'de> Deserialize<'de>>(status: u16, body: &[u8]) -> Result<T, String> {
    if (200..300).contains(&status) {
        serde_json::from_slice(body)
            .map_err(|err| format!("failed to decode control response JSON: {err}"))
    } else {
        if let Ok(env) = serde_json::from_slice::<ControlErrorEnvelope>(body) {
            return Err(env.error.message);
        }
        let text = String::from_utf8_lossy(body).trim().to_string();
        if text.is_empty() {
            Err(format!("control socket returned HTTP {status}"))
        } else {
            Err(format!("control socket returned HTTP {status}: {text}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    struct FakeControl {
        models: Mutex<BTreeMap<String, ManagedModelInfo>>,
    }

    impl FakeControl {
        fn new() -> Self {
            Self {
                models: Mutex::new(BTreeMap::new()),
            }
        }
    }

    impl ControlHandler for FakeControl {
        fn status(&self) -> ControlStatusResponse {
            let models = self.models.lock().unwrap().values().cloned().collect();
            ControlStatusResponse {
                pid: 42,
                endpoint: "http://127.0.0.1:8000".to_string(),
                uptime_secs: 10,
                uma_total_bytes: Some(64 * 1024 * 1024 * 1024),
                uma_budget_bytes: Some(48 * 1024 * 1024 * 1024),
                models,
            }
        }

        fn attach(&self, request: AttachRequest) -> Result<AttachResponse, ControlError> {
            let mut map = self.models.lock().unwrap();
            let existed = map.contains_key(&request.served_model_name);
            if existed && !request.replace {
                return Err(ControlError::conflict(format!(
                    "model '{}' is already attached (pass --replace to overwrite)",
                    request.served_model_name
                )));
            }
            let info = ManagedModelInfo {
                served_model_name: request.served_model_name.clone(),
                source: request.arguments.join(" "),
                kind: crate::engine::ModelKind::Generation,
                state: if request.preload {
                    "loaded".to_string()
                } else {
                    "sleeping".to_string()
                },
                active_requests: 0,
                estimated_uma_bytes: 1024,
                context: Some(4096),
                max_concurrency: 1,
                idle_timeout_secs: Some(600),
                last_active_secs_ago: None,
                last_error: None,
                arguments: request.arguments,
                agent_metadata: ModelAgentMetadata::default(),
            };
            map.insert(request.served_model_name, info.clone());
            Ok(AttachResponse {
                model: info,
                replaced: existed,
            })
        }

        fn detach(&self, request: DetachRequest) -> Result<DetachResponse, ControlError> {
            let mut map = self.models.lock().unwrap();
            let Some(removed) = map.remove(&request.served_model_name) else {
                return Err(ControlError::not_found(format!(
                    "model '{}' is not attached",
                    request.served_model_name
                )));
            };
            Ok(DetachResponse {
                served_model_name: request.served_model_name,
                was_loaded: removed.state == "loaded",
            })
        }
    }

    #[tokio::test]
    async fn uds_control_plane_roundtrips_status_attach_replace_and_detach() {
        let dir = std::env::temp_dir().join(format!(
            "genie-uds-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sock = dir.join("control.sock");
        let handler = Arc::new(FakeControl::new());
        let bound = bind_control_socket(&sock, handler.clone()).expect("bind uds");
        let shutdown = CancellationToken::new();
        let server_shutdown = shutdown.clone();
        let task = tokio::spawn(async move {
            serve_control_socket(bound, server_shutdown).await;
        });

        // Second bind on the same live socket must fail fast.
        assert!(bind_control_socket(&sock, handler).is_err());

        let client = ControlClient::new(sock.clone());
        let status0 = tokio::task::spawn_blocking({
            let c = client.clone();
            move || c.status()
        })
        .await
        .unwrap()
        .expect("initial status");
        assert!(status0.models.is_empty());

        let attach_resp = tokio::task::spawn_blocking({
            let c = client.clone();
            move || {
                c.attach(&AttachRequest {
                    served_model_name: "qwen4".to_string(),
                    arguments: vec!["--model".to_string(), "/tmp/m1".to_string()],
                    preload: false,
                    replace: false,
                })
            }
        })
        .await
        .unwrap()
        .expect("attach");
        assert_eq!(attach_resp.model.state, "sleeping");
        assert!(!attach_resp.replaced);

        // Duplicate attach without --replace fails with clear conflict message.
        let dup_err = tokio::task::spawn_blocking({
            let c = client.clone();
            move || {
                c.attach(&AttachRequest {
                    served_model_name: "qwen4".to_string(),
                    arguments: vec!["--model".to_string(), "/tmp/m2".to_string()],
                    preload: true,
                    replace: false,
                })
            }
        })
        .await
        .unwrap()
        .unwrap_err();
        assert!(dup_err.contains("already attached"));

        // --replace succeeds and updates state.
        let rep_resp = tokio::task::spawn_blocking({
            let c = client.clone();
            move || {
                c.attach(&AttachRequest {
                    served_model_name: "qwen4".to_string(),
                    arguments: vec!["--model".to_string(), "/tmp/m2".to_string()],
                    preload: true,
                    replace: true,
                })
            }
        })
        .await
        .unwrap()
        .expect("replace");
        assert!(rep_resp.replaced);
        assert_eq!(rep_resp.model.state, "loaded");

        // Detach removes the model and reports was_loaded = true.
        let detach_resp = tokio::task::spawn_blocking({
            let c = client.clone();
            move || {
                c.detach(&DetachRequest {
                    served_model_name: "qwen4".to_string(),
                })
            }
        })
        .await
        .unwrap()
        .expect("detach");
        assert!(detach_resp.was_loaded);

        // Detaching again returns 404 error.
        let missing_err = tokio::task::spawn_blocking({
            let c = client.clone();
            move || {
                c.detach(&DetachRequest {
                    served_model_name: "qwen4".to_string(),
                })
            }
        })
        .await
        .unwrap()
        .unwrap_err();
        assert!(missing_err.contains("not attached"));

        shutdown.cancel();
        task.await.unwrap();
        assert!(!sock.exists(), "socket file must be unlinked on shutdown");
        let _ = fs::remove_dir_all(&dir);
    }

    struct ProgressControl {
        fail_after_progress: bool,
    }

    impl ControlHandler for ProgressControl {
        fn status(&self) -> ControlStatusResponse {
            ControlStatusResponse {
                pid: 42,
                endpoint: "http://127.0.0.1:8000".to_string(),
                uptime_secs: 1,
                uma_total_bytes: None,
                uma_budget_bytes: None,
                models: Vec::new(),
            }
        }

        fn attach(&self, request: AttachRequest) -> Result<AttachResponse, ControlError> {
            self.attach_with_progress(request, Arc::new(|_| {}))
        }

        fn attach_with_progress(
            &self,
            request: AttachRequest,
            on_progress: AttachProgressCallback,
        ) -> Result<AttachResponse, ControlError> {
            on_progress(AttachProgressUpdate {
                line: "resolving owner/repo...".to_string(),
                in_place: false,
            });
            on_progress(AttachProgressUpdate {
                line: "downloading owner/repo (1/2 files):  50% |████| 1.0 GiB/2.0 GiB".to_string(),
                in_place: true,
            });
            if self.fail_after_progress {
                return Err(ControlError::internal("download failed"));
            }
            on_progress(AttachProgressUpdate {
                line: format!(
                    "loading model '{}' into Metal memory...",
                    request.served_model_name
                ),
                in_place: false,
            });
            Ok(AttachResponse {
                model: ManagedModelInfo {
                    served_model_name: request.served_model_name,
                    source: "hf:owner/repo".to_string(),
                    kind: crate::engine::ModelKind::Generation,
                    state: "loaded".to_string(),
                    active_requests: 0,
                    estimated_uma_bytes: 2048,
                    context: Some(8192),
                    max_concurrency: 1,
                    idle_timeout_secs: Some(600),
                    last_active_secs_ago: None,
                    last_error: None,
                    arguments: request.arguments,
                    agent_metadata: ModelAgentMetadata::default(),
                },
                replaced: false,
            })
        }

        fn detach(&self, request: DetachRequest) -> Result<DetachResponse, ControlError> {
            Ok(DetachResponse {
                served_model_name: request.served_model_name,
                was_loaded: true,
            })
        }
    }

    #[tokio::test]
    async fn attach_with_progress_streams_ndjson_events_and_errors() {
        let dir = std::env::temp_dir().join(format!(
            "gp-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        let sock = dir.join("c.sock");
        let bound = bind_control_socket(
            &sock,
            Arc::new(ProgressControl {
                fail_after_progress: false,
            }),
        )
        .expect("bind uds");
        let shutdown = CancellationToken::new();
        let task = tokio::spawn(serve_control_socket(bound, shutdown.clone()));

        let client = ControlClient::new(sock.clone());
        let (resp, updates) = tokio::task::spawn_blocking(move || {
            let mut seen = Vec::new();
            let resp = client.attach_with_progress(
                &AttachRequest {
                    served_model_name: "qwen4".to_string(),
                    arguments: vec!["--model-hf".to_string(), "owner/repo".to_string()],
                    preload: true,
                    replace: false,
                },
                |u| seen.push(u.clone()),
            );
            (resp, seen)
        })
        .await
        .unwrap();

        let resp = resp.expect("streaming attach must succeed");
        assert_eq!(resp.model.served_model_name, "qwen4");
        assert_eq!(resp.model.state, "loaded");
        assert_eq!(updates.len(), 3);
        assert_eq!(updates[0].line, "resolving owner/repo...");
        assert!(!updates[0].in_place);
        assert!(updates[1].in_place);
        assert!(updates[1].line.contains("50%"));
        assert!(updates[2].line.contains("Metal memory"));
        assert!(!updates[2].in_place);

        shutdown.cancel();
        task.await.unwrap();

        // Also verify mid-stream error propagation.
        let sock_err = dir.join("e.sock");
        let bound_err = bind_control_socket(
            &sock_err,
            Arc::new(ProgressControl {
                fail_after_progress: true,
            }),
        )
        .expect("bind err uds");
        let shutdown_err = CancellationToken::new();
        let task_err = tokio::spawn(serve_control_socket(bound_err, shutdown_err.clone()));

        let client_err = ControlClient::new(sock_err.clone());
        let (err, updates_err) = tokio::task::spawn_blocking(move || {
            let mut seen = Vec::new();
            let res = client_err.attach_with_progress(
                &AttachRequest {
                    served_model_name: "qwen4".to_string(),
                    arguments: vec!["--model-hf".to_string(), "owner/repo".to_string()],
                    preload: true,
                    replace: false,
                },
                |u| seen.push(u.clone()),
            );
            (res.unwrap_err(), seen)
        })
        .await
        .unwrap();
        assert_eq!(err, "download failed");
        assert_eq!(updates_err.len(), 2);

        shutdown_err.cancel();
        task_err.await.unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn chunked_stream_reader_decodes_multi_chunk_and_rejects_truncation() {
        let payload = b"5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let mut reader = ChunkedStreamReader::new(std::io::Cursor::new(&payload[..]));
        let mut out = String::new();
        reader.read_to_string(&mut out).expect("decode chunks");
        assert_eq!(out, "hello world");

        let truncated = b"5\r\nhel";
        let mut bad_reader = ChunkedStreamReader::new(std::io::Cursor::new(&truncated[..]));
        let mut bad_out = String::new();
        assert!(bad_reader.read_to_string(&mut bad_out).is_err());
    }

    #[test]
    fn bounded_line_and_header_reader_reject_oversized_lines_before_allocation() {
        let mut line = String::new();
        let oversized = [b'a'; 64];
        let err = read_bounded_line(&mut std::io::Cursor::new(&oversized[..]), &mut line, 32)
            .expect_err("line exceeding cap must be rejected");
        assert_eq!(err.kind(), ErrorKind::InvalidData);
        assert!(
            line.len() <= 33,
            "buffered bytes ({}) must stay bounded by cap + 1",
            line.len()
        );

        let mut huge_header = b"HTTP/1.1 200 OK\r\nX-Huge: ".to_vec();
        huge_header.extend(std::iter::repeat_n(b'x', MAX_CONTROL_HEADER_BYTES + 128));
        huge_header.extend_from_slice(b"\r\n\r\n");
        let head_err = read_http_response_head(&mut std::io::Cursor::new(&huge_header[..]))
            .expect_err("oversized header line must be rejected");
        assert!(head_err.contains("exceeded"));
    }

    #[test]
    fn model_agent_metadata_roundtrips_and_omits_default_on_wire() {
        let default_info = ManagedModelInfo {
            served_model_name: "qwen4".to_string(),
            source: "hf:org/qwen4".to_string(),
            kind: crate::engine::ModelKind::Generation,
            state: "sleeping".to_string(),
            active_requests: 0,
            estimated_uma_bytes: 0,
            context: Some(262_144),
            max_concurrency: 2,
            idle_timeout_secs: Some(600),
            last_active_secs_ago: None,
            last_error: None,
            arguments: Vec::new(),
            agent_metadata: ModelAgentMetadata::default(),
        };
        assert!(default_info.agent_metadata.is_default());
        let wire_default = serde_json::to_string(&default_info).expect("serialize default");
        assert!(
            !wire_default.contains("agent_metadata"),
            "default agent_metadata must be skipped on the wire: {wire_default}"
        );
        let decoded_default: ManagedModelInfo =
            serde_json::from_str(&wire_default).expect("deserialize default");
        assert_eq!(decoded_default, default_info);

        let meta = ModelAgentMetadata {
            supports_vision: true,
            supports_video: true,
            kind_verified: true,
            default_temperature: Some(serde_json::from_str("0.6").unwrap()),
            default_top_p: Some(serde_json::from_str("0.95").unwrap()),
        };
        assert!(!meta.is_default());
        let populated_info = ManagedModelInfo {
            agent_metadata: meta,
            ..default_info
        };
        let wire_populated = serde_json::to_string(&populated_info).expect("serialize populated");
        assert!(wire_populated.contains("\"agent_metadata\""));
        assert!(wire_populated.contains("\"default_temperature\":0.6"));
        assert!(wire_populated.contains("\"default_top_p\":0.95"));
        let decoded_populated: ManagedModelInfo =
            serde_json::from_str(&wire_populated).expect("deserialize populated");
        assert_eq!(decoded_populated, populated_info);
    }

    #[test]
    fn managed_model_info_deserializes_legacy_payload_without_agent_metadata() {
        let legacy_json = r#"{
            "served_model_name": "legacy-model",
            "source": "/tmp/legacy",
            "state": "loaded",
            "active_requests": 1,
            "estimated_uma_bytes": 4096,
            "context": 32768,
            "max_concurrency": 2,
            "idle_timeout_secs": 600,
            "last_active_secs_ago": 5,
            "last_error": null
        }"#;
        let decoded: ManagedModelInfo =
            serde_json::from_str(legacy_json).expect("legacy ManagedModelInfo must deserialize");
        assert_eq!(decoded.served_model_name, "legacy-model");
        assert_eq!(decoded.kind, crate::engine::ModelKind::Generation);
        assert!(decoded.arguments.is_empty());
        assert_eq!(decoded.agent_metadata, ModelAgentMetadata::default());
        assert!(decoded.agent_metadata.is_default());
    }
}
