//! Local Unix Domain Socket (UDS) management plane for Genie.
//!
//! All mutating and status management endpoints (`/v1/admin/status`,
//! `/v1/admin/models/attach`, `/v1/admin/models/detach`) converge on a single
//! owner-only (`0600`) Unix Domain Socket rather than the inference TCP port.
//! This keeps external inference listeners (e.g. `0.0.0.0:8000`) strictly
//! data-plane only while allowing local `genie attach`, `genie detach`, and
//! `genie ps` commands to manage and inspect models safely.

use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::{FileTypeExt, PermissionsExt};
use std::os::unix::net::UnixStream as StdUnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use tokio::net::UnixListener;
use tokio_util::sync::CancellationToken;

/// Maximum request body size accepted on the local UDS control plane (1 MiB).
const MAX_CONTROL_BODY_BYTES: usize = 1024 * 1024;

/// Default connect/read/write timeout for quick control-plane metadata calls.
pub const DEFAULT_CONTROL_TIMEOUT: Duration = Duration::from_secs(30);

/// Short timeout used by `genie ps` so status display never stalls.
pub const STATUS_PROBE_TIMEOUT: Duration = Duration::from_millis(400);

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

/// Backend invoked by the local UDS control plane.
pub trait ControlHandler: Send + Sync {
    fn status(&self) -> ControlStatusResponse;
    fn attach(&self, request: AttachRequest) -> Result<AttachResponse, ControlError>;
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

async fn handle_attach(
    State(handler): State<Arc<dyn ControlHandler>>,
    Json(request): Json<AttachRequest>,
) -> Response {
    match tokio::task::spawn_blocking(move || handler.attach(request)).await {
        Ok(Ok(response)) => (StatusCode::OK, Json(response)).into_response(),
        Ok(Err(error)) => error.into_response(),
        Err(err) => {
            ControlError::internal(format!("control attach task failed: {err}")).into_response()
        }
    }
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

    pub fn detach(&self, request: &DetachRequest) -> Result<DetachResponse, String> {
        let payload = serde_json::to_vec(request)
            .map_err(|err| format!("failed to serialize detach request: {err}"))?;
        let (status, body) = self.request("POST", "/v1/admin/models/detach", Some(&payload))?;
        decode_response(status, &body)
    }

    fn request(
        &self,
        method: &str,
        path: &str,
        body: Option<&[u8]>,
    ) -> Result<(u16, Vec<u8>), String> {
        let mut stream = StdUnixStream::connect(&self.socket_path).map_err(|err| {
            format!(
                "cannot connect to Genie control socket '{}' (is `genie serve` or `genie start` running?): {err}",
                self.socket_path.display()
            )
        })?;
        let _ = stream.set_read_timeout(self.timeout);
        let _ = stream.set_write_timeout(Some(DEFAULT_CONTROL_TIMEOUT));

        let payload = body.unwrap_or(&[]);
        let mut raw_req = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {}\r\n",
            payload.len()
        );
        if body.is_some() {
            raw_req.push_str("Content-Type: application/json\r\n");
        }
        raw_req.push_str("\r\n");

        stream
            .write_all(raw_req.as_bytes())
            .and_then(|_| stream.write_all(payload))
            .and_then(|_| stream.flush())
            .map_err(|err| format!("failed to send request to Genie control socket: {err}"))?;

        let max_resp_bytes = (MAX_CONTROL_BODY_BYTES + 16 * 1024) as u64;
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
}
