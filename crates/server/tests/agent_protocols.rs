//! HTTP integration tests for Coding Agent protocols:
//! - Anthropic Messages API (`POST /v1/messages` & `POST /v1/messages/count_tokens`)
//! - Stateless OpenAI Responses API (`POST /v1/responses`)
//! - SSE keep-alive during long prefills and disconnect cancellation across
//!   `/v1/chat/completions`, `/v1/messages`, and `/v1/responses`.

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use server::api::{self, Shared};
use server::engine::{
    CancelToken, Engine, EngineError, EngineErrorKind, FinishReason, GenerateParams, Job,
    Overloaded, Role, SamplingDefaults, StreamEvent, Usage,
};
use server::Limits;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_util::sync::CancellationToken;

const MODEL: &str = "test-model";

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

enum Driven {
    Delta(String),
    Finish(FinishReason, Usage),
}

enum JobSpec {
    Fixed(VecDeque<StreamEvent>),
    Driven {
        rx: mpsc::Receiver<Driven>,
        admitted: bool,
    },
    FailFirst(EngineError),
    FailAfter(VecDeque<StreamEvent>, EngineError),
}

#[derive(Default)]
struct FakeState {
    cancel_seen: AtomicBool,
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
            context: 512,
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
        let (tx, rx) = mpsc::channel();
        self.specs.lock().unwrap().push_back(JobSpec::Driven {
            rx,
            admitted: false,
        });
        tx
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
        let Some(spec) = self.specs.lock().unwrap().pop_front() else {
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
    ended: bool,
}

impl FakeJob {
    fn end(&mut self) {
        if !self.ended {
            self.ended = true;
            self.state.active.fetch_sub(1, Ordering::SeqCst);
        }
    }

    fn cancelled_err(&mut self) -> EngineError {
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
        if self.cancel.load(Ordering::SeqCst) {
            self.state.cancel_seen.store(true, Ordering::SeqCst);
        }
        self.end();
    }
}

impl Job for FakeJob {
    fn next_event(&mut self) -> Result<Option<StreamEvent>, EngineError> {
        if self.cancel.load(Ordering::SeqCst) {
            return Err(self.cancelled_err());
        }
        match self.spec.take().expect("next_event after job ended") {
            JobSpec::Fixed(mut events) => {
                let event = events.pop_front();
                let exhausted = events.is_empty();
                self.spec = Some(JobSpec::Fixed(events));
                if exhausted {
                    self.end();
                }
                Ok(event)
            }
            JobSpec::Driven { rx, admitted } => {
                if !admitted {
                    self.spec = Some(JobSpec::Driven { rx, admitted: true });
                    return Ok(Some(StreamEvent::Admitted));
                }
                let next = loop {
                    if self.cancel.load(Ordering::SeqCst) {
                        return Err(self.cancelled_err());
                    }
                    match rx.recv_timeout(Duration::from_millis(5)) {
                        Ok(item) => break Some(item),
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => break None,
                    }
                };
                match next {
                    Some(Driven::Delta(text)) => {
                        self.spec = Some(JobSpec::Driven { rx, admitted: true });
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
                            message: "driven stream disconnected".to_string(),
                        })
                    }
                }
            }
            JobSpec::FailFirst(failure) => {
                self.end();
                Err(failure)
            }
            JobSpec::FailAfter(mut events, failure) => {
                let event = events.pop_front();
                if events.is_empty() {
                    self.spec = Some(JobSpec::FailFirst(failure));
                } else {
                    self.spec = Some(JobSpec::FailAfter(events, failure));
                }
                Ok(event)
            }
        }
    }
}

async fn spawn_test_server(
    engine: Arc<dyn Engine>,
    limits: Limits,
    keep_alive: Duration,
) -> (
    SocketAddr,
    Arc<Shared>,
    CancellationToken,
    tokio::task::JoinHandle<()>,
) {
    let shared = Arc::new(
        Shared::new(engine, MODEL.to_string(), limits).with_keep_alive_interval(keep_alive),
    );
    let app = api::router(shared.clone());
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let token = CancellationToken::new();
    let shutdown = token.clone();
    let server_shared = shared.clone();
    let handle = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown.cancelled_owned())
            .await
            .unwrap();
        server_shared.shutdown.store(true, Ordering::SeqCst);
    });
    (addr, shared, token, handle)
}

async fn connect(addr: SocketAddr) -> TcpStream {
    loop {
        match TcpStream::connect(addr).await {
            Ok(s) => return s,
            Err(_) => tokio::time::sleep(Duration::from_millis(10)).await,
        }
    }
}

async fn http_post_json(addr: SocketAddr, path: &str, body: &Value) -> (u16, Value) {
    let raw = body.to_string();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{raw}",
        raw.len()
    );
    let mut stream = connect(addr).await;
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut resp = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), stream.read_to_end(&mut resp))
        .await
        .expect("http read timeout")
        .unwrap();
    let text = String::from_utf8_lossy(&resp);
    let (head, body_part) = text.split_once("\r\n\r\n").expect("HTTP head/body split");
    let status: u16 = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse().ok())
        .expect("HTTP status");
    let parsed: Value = serde_json::from_str(body_part).expect("JSON response body");
    (status, parsed)
}

async fn http_open_sse(addr: SocketAddr, path: &str, body: &Value) -> TcpStream {
    let raw = body.to_string();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{raw}",
        raw.len()
    );
    let mut stream = connect(addr).await;
    stream.write_all(req.as_bytes()).await.unwrap();
    stream
}

async fn read_sse_until(stream: &mut TcpStream, marker: &str) -> String {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let n = stream.read(&mut chunk).await.unwrap();
            assert!(n > 0, "stream closed before marker '{marker}'");
            buf.extend_from_slice(&chunk[..n]);
            let text = String::from_utf8_lossy(&buf);
            if text.contains(marker) {
                return text.into_owned();
            }
        }
    })
    .await
    .expect("SSE read timeout")
}

async fn read_sse_to_end(stream: &mut TcpStream) -> String {
    let mut buf = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), stream.read_to_end(&mut buf))
        .await
        .expect("SSE close timeout")
        .unwrap();
    let raw = String::from_utf8_lossy(&buf);
    let (_head, body) = raw.split_once("\r\n\r\n").expect("HTTP head/body");
    decode_chunked_if_needed(raw.as_ref(), body)
}

fn decode_chunked_if_needed(head_and_body: &str, body: &str) -> String {
    let is_chunked = head_and_body
        .split("\r\n\r\n")
        .next()
        .unwrap_or("")
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked");
    if !is_chunked {
        return body.to_string();
    }
    let mut out = String::new();
    let mut rest = body;
    while let Some((len_line, tail)) = rest.split_once("\r\n") {
        let len = usize::from_str_radix(len_line.trim(), 16).unwrap_or(0);
        if len == 0 {
            break;
        }
        out.push_str(&tail[..len]);
        rest = &tail[len + 2..];
    }
    out
}

fn parse_sse_events(raw_body: &str) -> Vec<(Option<String>, Value)> {
    let mut out = Vec::new();
    for block in raw_body.split("\n\n") {
        let mut event_name: Option<String> = None;
        let mut data_lines: Vec<&str> = Vec::new();
        for line in block.lines() {
            if let Some(name) = line.strip_prefix("event:") {
                event_name = Some(name.trim().to_string());
            } else if let Some(data) = line.strip_prefix("data:") {
                data_lines.push(data.trim());
            }
        }
        if !data_lines.is_empty() {
            let joined = data_lines.join("\n");
            if let Ok(json) = serde_json::from_str::<Value>(&joined) {
                out.push((event_name, json));
            }
        }
    }
    out
}

// ===========================================================================
// 1. Anthropic Messages API (/v1/messages & /v1/messages/count_tokens)
// ===========================================================================

#[tokio::test]
async fn anthropic_messages_non_streaming_text_and_thinking_lift() {
    let engine = FakeEngine::new();
    engine.push_fixed(vec![
        StreamEvent::Delta("step one</think>\n\nHello from Genie!".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(14, 9),
        },
    ]);

    let (addr, _shared, token, handle) =
        spawn_test_server(engine.clone(), Limits::default(), Duration::from_secs(15)).await;

    let req = json!({
        "model": MODEL,
        "max_tokens": 128,
        "system": [
            {"type": "text", "text": "Be helpful.", "cache_control": {"type": "ephemeral"}}
        ],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Hi", "cache_control": {"type": "ephemeral"}}]}
        ],
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "metadata": {"user_id": "claude-code-user"},
        "betas": ["interleaved-thinking-2025-05-14"]
    });

    let (status, resp) = http_post_json(addr, "/v1/messages", &req).await;
    assert_eq!(status, 200);
    assert!(resp["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(resp["type"], "message");
    assert_eq!(resp["role"], "assistant");
    assert_eq!(resp["model"], MODEL);
    assert_eq!(resp["stop_reason"], "end_turn");
    assert_eq!(resp["usage"]["input_tokens"], 14);
    assert_eq!(resp["usage"]["output_tokens"], 9);

    let content = resp["content"].as_array().unwrap();
    assert_eq!(content.len(), 2);
    assert_eq!(content[0]["type"], "thinking");
    assert_eq!(content[0]["thinking"], "step one");
    assert_eq!(content[1]["type"], "text");
    assert_eq!(content[1]["text"], "Hello from Genie!");

    let params = engine.last_params().unwrap();
    assert_eq!(params.enable_thinking, Some(true));
    assert_eq!(params.messages[0].role, Role::System);
    assert_eq!(params.messages[1].role, Role::User);

    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn anthropic_messages_tool_use_and_multi_turn_tool_result_round_trip() {
    let engine = FakeEngine::new();
    engine.push_fixed(vec![
        StreamEvent::Delta(
            "<tool_call>\n<function=read_file>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n</tool_call>\n"
                .to_string(),
        ),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(20, 12),
        },
    ]);
    engine.push_fixed(vec![
        StreamEvent::Delta("The package is server.".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(42, 5),
        },
    ]);

    let (addr, _shared, token, handle) =
        spawn_test_server(engine.clone(), Limits::default(), Duration::from_secs(15)).await;

    let tools = json!([
        {
            "name": "read_file",
            "description": "Read a file from disk",
            "input_schema": {
                "type": "object",
                "properties": { "path": {"type": "string"} },
                "required": ["path"]
            },
            "cache_control": {"type": "ephemeral"}
        }
    ]);

    // Turn 1: model emits tool_use
    let turn1 = json!({
        "model": MODEL,
        "max_tokens": 20000, // deliberately > Limits::default().context (512) -> clamped, not 400
        "thinking": {"type": "disabled"},
        "tools": tools,
        "tool_choice": {"type": "auto"},
        "messages": [
            {"role": "user", "content": "Read Cargo.toml"}
        ]
    });
    let (status1, resp1) = http_post_json(addr, "/v1/messages", &turn1).await;
    assert_eq!(status1, 200);
    assert_eq!(resp1["stop_reason"], "tool_use");
    let tool_block = &resp1["content"][0];
    assert_eq!(tool_block["type"], "tool_use");
    let tool_id = tool_block["id"].as_str().unwrap().to_string();
    assert!(tool_id.starts_with("toolu_"));
    assert_eq!(tool_block["name"], "read_file");
    assert_eq!(tool_block["input"], json!({"path": "Cargo.toml"}));

    // Turn 2: multi-turn round trip with thinking + tool_use + tool_result
    let turn2 = json!({
        "model": MODEL,
        "max_tokens": 256,
        "thinking": {"type": "disabled"},
        "tools": tools,
        "messages": [
            {"role": "user", "content": "Read Cargo.toml"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Checking Cargo.toml", "signature": "sig1"},
                {"type": "tool_use", "id": tool_id, "name": "read_file", "input": {"path": "Cargo.toml"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": tool_id, "content": [{"type": "text", "text": "[package]\nname = \"server\""}]},
                {"type": "text", "text": "Summarize it."}
            ]}
        ]
    });
    let (status2, resp2) = http_post_json(addr, "/v1/messages", &turn2).await;
    assert_eq!(status2, 200);
    assert_eq!(resp2["stop_reason"], "end_turn");
    assert_eq!(resp2["content"][0]["text"], "The package is server.");

    let params = engine.last_params().unwrap();
    assert_eq!(params.messages.len(), 4);
    assert_eq!(params.messages[1].role, Role::Assistant);
    assert_eq!(
        params.messages[1].reasoning_content.as_deref(),
        Some("Checking Cargo.toml")
    );
    assert_eq!(params.messages[1].tool_calls[0].id, tool_id);
    assert_eq!(params.messages[2].role, Role::Tool);
    assert_eq!(
        params.messages[2].tool_call_id.as_deref(),
        Some(tool_id.as_str())
    );
    assert_eq!(params.messages[3].role, Role::User);

    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn anthropic_messages_streaming_sse_sequence() {
    let engine = FakeEngine::new();
    engine.push_fixed(vec![
        StreamEvent::Delta("let me think about this</think>\nSure, ".to_string()),
        StreamEvent::Delta("checking now.\n".to_string()),
        StreamEvent::Delta(
            "<tool_call>\n<function=search>\n<parameter=q>\nrust\n</parameter>\n</function>\n</tool_call>\n"
                .to_string(),
        ),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(30, 18),
        },
    ]);

    let (addr, _shared, token, handle) =
        spawn_test_server(engine, Limits::default(), Duration::from_secs(15)).await;

    let req = json!({
        "model": MODEL,
        "max_tokens": 256,
        "stream": true,
        "tools": [{
            "name": "search",
            "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}
        }],
        "messages": [{"role": "user", "content": "search rust"}]
    });

    let mut stream = http_open_sse(addr, "/v1/messages", &req).await;
    let body = read_sse_to_end(&mut stream).await;
    let events = parse_sse_events(&body);

    let names: Vec<String> = events.iter().filter_map(|(name, _)| name.clone()).collect();
    assert_eq!(names.first().map(String::as_str), Some("message_start"));
    assert_eq!(names.last().map(String::as_str), Some("message_stop"));
    assert!(names.contains(&"content_block_start".to_string()));
    assert!(names.contains(&"content_block_delta".to_string()));
    assert!(names.contains(&"content_block_stop".to_string()));
    assert!(names.contains(&"message_delta".to_string()));

    let deltas: Vec<&Value> = events
        .iter()
        .filter(|(n, _)| n.as_deref() == Some("content_block_delta"))
        .map(|(_, v)| v)
        .collect();
    assert!(deltas
        .iter()
        .any(|d| d["delta"]["type"] == "thinking_delta"));
    assert!(deltas.iter().any(|d| d["delta"]["type"] == "text_delta"));
    assert!(deltas
        .iter()
        .any(|d| d["delta"]["type"] == "input_json_delta"));

    let msg_delta = events
        .iter()
        .find(|(n, _)| n.as_deref() == Some("message_delta"))
        .map(|(_, v)| v)
        .unwrap();
    assert_eq!(msg_delta["delta"]["stop_reason"], "tool_use");
    assert_eq!(msg_delta["usage"]["output_tokens"], 18);

    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn anthropic_errors_prompt_too_long_overloaded_and_not_found() {
    let engine = FakeEngine::new();
    engine.push_failure_first(EngineError {
        kind: EngineErrorKind::PromptTooLong,
        message: "the prompt needs 900 tokens but the context admits 512".to_string(),
    });
    let (addr, _shared, token, handle) =
        spawn_test_server(engine.clone(), Limits::default(), Duration::from_secs(15)).await;

    // 1. Prompt too long -> 400 invalid_request_error containing "prompt is too long"
    let base = json!({
        "model": MODEL,
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}]
    });
    let (status, err) = http_post_json(addr, "/v1/messages", &base).await;
    assert_eq!(status, 400);
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["type"], "invalid_request_error");
    assert!(err["error"]["message"]
        .as_str()
        .unwrap()
        .contains("prompt is too long"));

    // 2. Overloaded (queue empty) -> 503 overloaded_error
    let (status, err) = http_post_json(addr, "/v1/messages", &base).await;
    assert_eq!(status, 503);
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["type"], "overloaded_error");

    // 3. Unknown model -> 404 not_found_error
    let bad_model = json!({
        "model": "claude-unknown",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hi"}]
    });
    let (status, err) = http_post_json(addr, "/v1/messages", &bad_model).await;
    assert_eq!(status, 404);
    assert_eq!(err["error"]["type"], "not_found_error");

    // 4. FinishReason::Length -> stop_reason = "max_tokens"
    engine.push_fixed(vec![
        StreamEvent::Delta("cut".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Length,
            usage: Usage::new(5, 64),
        },
    ]);
    let length_req = json!({
        "model": MODEL,
        "max_tokens": 64,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "hi"}]
    });
    let (status, resp) = http_post_json(addr, "/v1/messages", &length_req).await;
    assert_eq!(status, 200);
    assert_eq!(resp["stop_reason"], "max_tokens");

    // 5. Streaming pre-prefill client errors return HTTP 400 JSON before opening SSE.
    for (kind, msg, expected_substr) in [
        (
            EngineErrorKind::PromptTooLong,
            "the prompt needs 800 tokens but the context admits 512",
            "prompt is too long",
        ),
        (
            EngineErrorKind::InvalidRequest,
            "GenerationRequest.messages[1] answers unknown tool_call_id",
            "unknown tool_call_id",
        ),
        (
            EngineErrorKind::Unsupported,
            "requested feature is not supported by this model",
            "not supported",
        ),
    ] {
        engine.push_failure_first(EngineError {
            kind,
            message: msg.to_string(),
        });
        let stream_req = json!({
            "model": MODEL,
            "max_tokens": 64,
            "stream": true,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let (status, err) = http_post_json(addr, "/v1/messages", &stream_req).await;
        assert_eq!(status, 400, "kind={kind:?} err={err}");
        assert_eq!(err["type"], "error");
        assert_eq!(err["error"]["type"], "invalid_request_error");
        assert!(
            err["error"]["message"]
                .as_str()
                .unwrap()
                .contains(expected_substr),
            "kind={kind:?} err={err}"
        );
    }

    // 6. Mid-stream device failure after Admitted still emits an SSE `event: error` (`api_error`).
    engine.push_failure_after(
        vec![StreamEvent::Admitted],
        EngineError {
            kind: EngineErrorKind::Device,
            message: "metal command buffer aborted".to_string(),
        },
    );
    let stream_req = json!({
        "model": MODEL,
        "max_tokens": 64,
        "stream": true,
        "messages": [{"role": "user", "content": "hi"}]
    });
    let mut sse = http_open_sse(addr, "/v1/messages", &stream_req).await;
    let body = read_sse_to_end(&mut sse).await;
    let events = parse_sse_events(&body);
    let err_event = events
        .iter()
        .find(|(n, _)| n.as_deref() == Some("error"))
        .map(|(_, v)| v)
        .expect("expected SSE error event after Admitted");
    assert_eq!(err_event["error"]["type"], "api_error");
    assert!(err_event["error"]["message"]
        .as_str()
        .unwrap()
        .contains("metal command buffer aborted"));

    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn anthropic_count_tokens_valid_and_unknown_model_404() {
    let engine = FakeEngine::new();
    let (addr, _shared, token, handle) =
        spawn_test_server(engine, Limits::default(), Duration::from_secs(15)).await;

    let probe = json!({
        "model": MODEL,
        "system": [{"type": "text", "text": "You are a coding assistant.", "cache_control": {"type": "ephemeral"}}],
        "tools": [{"name": "bash", "description": "Run shell", "input_schema": {"type": "object"}}],
        "messages": [{"role": "user", "content": "List files in the repository."}]
    });
    let (status, resp) = http_post_json(addr, "/v1/messages/count_tokens", &probe).await;
    assert_eq!(status, 200);
    let tokens = resp["input_tokens"].as_u64().unwrap();
    assert!(tokens > 0);

    // Deterministic across identical probes
    let (status2, resp2) = http_post_json(addr, "/v1/messages/count_tokens", &probe).await;
    assert_eq!(status2, 200);
    assert_eq!(resp2["input_tokens"], tokens);

    // Unknown model -> 404
    let bad = json!({
        "model": "wrong-model",
        "messages": [{"role": "user", "content": "hi"}]
    });
    let (status3, err) = http_post_json(addr, "/v1/messages/count_tokens", &bad).await;
    assert_eq!(status3, 404);
    assert_eq!(err["error"]["type"], "not_found_error");

    token.cancel();
    handle.await.unwrap();
}

// ===========================================================================
// 2. Stateless OpenAI Responses API (/v1/responses)
// ===========================================================================

#[tokio::test]
async fn responses_bare_string_structured_items_and_previous_response_id_rejection() {
    let engine = FakeEngine::new();
    engine.push_fixed(vec![
        StreamEvent::Delta("Hello from responses!".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(10, 4),
        },
    ]);
    engine.push_fixed(vec![
        StreamEvent::Delta(
            "<tool_call>\n<function=run_cmd>\n<parameter=cmd>\nls -la\n</parameter>\n</function>\n</tool_call>\n"
                .to_string(),
        ),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(25, 11),
        },
    ]);
    engine.push_fixed(vec![
        StreamEvent::Delta("Listed directory.".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(35, 3),
        },
    ]);

    let (addr, _shared, token, handle) =
        spawn_test_server(engine.clone(), Limits::default(), Duration::from_secs(15)).await;

    // 1. Bare string input + instructions + benign fields
    let req1 = json!({
        "model": MODEL,
        "instructions": "Be brief.",
        "input": "Say hello",
        "reasoning": {"effort": "none"},
        "store": false,
        "metadata": {"client": "codex"},
        "parallel_tool_calls": true,
        "truncation": "auto"
    });
    let (status1, resp1) = http_post_json(addr, "/v1/responses", &req1).await;
    assert_eq!(status1, 200);
    assert!(resp1["id"].as_str().unwrap().starts_with("resp_"));
    assert_eq!(resp1["object"], "response");
    assert_eq!(resp1["status"], "completed");
    assert_eq!(resp1["output_text"], "Hello from responses!");
    assert_eq!(resp1["output"][0]["type"], "message");
    assert_eq!(
        resp1["output"][0]["content"][0]["text"],
        "Hello from responses!"
    );
    assert_eq!(resp1["usage"]["total_tokens"], 14);

    // 2. Flat tools + function_call output
    let tools = json!([{
        "type": "function",
        "name": "run_cmd",
        "description": "Execute shell command",
        "parameters": {
            "type": "object",
            "properties": {"cmd": {"type": "string"}},
            "required": ["cmd"]
        }
    }]);
    let req2 = json!({
        "model": MODEL,
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "list files"}]}],
        "tools": tools,
        "tool_choice": {"type": "function", "name": "run_cmd"},
        "reasoning": {"effort": "none"}
    });
    let (status2, resp2) = http_post_json(addr, "/v1/responses", &req2).await;
    assert_eq!(status2, 200);
    let fc = &resp2["output"][0];
    assert_eq!(fc["type"], "function_call");
    assert_eq!(fc["name"], "run_cmd");
    let call_id = fc["call_id"].as_str().unwrap().to_string();
    assert_eq!(
        serde_json::from_str::<Value>(fc["arguments"].as_str().unwrap()).unwrap(),
        json!({"cmd": "ls -la"})
    );

    // 3. Structured multi-turn item list round-trip
    let req3 = json!({
        "model": MODEL,
        "input": [
            {"type": "message", "role": "developer", "content": "System policy"},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "list files"}]},
            {"type": "function_call", "call_id": call_id, "name": "run_cmd", "arguments": "{\"cmd\":\"ls -la\"}"},
            {"type": "function_call_output", "call_id": call_id, "output": "Cargo.toml\nsrc"}
        ],
        "tools": tools,
        "reasoning": {"effort": "none"}
    });
    let (status3, resp3) = http_post_json(addr, "/v1/responses", &req3).await;
    assert_eq!(status3, 200);
    assert_eq!(resp3["output_text"], "Listed directory.");
    let params = engine.last_params().unwrap();
    assert_eq!(params.messages[0].role, Role::System);
    assert_eq!(params.messages[1].role, Role::User);
    assert_eq!(params.messages[2].role, Role::Assistant);
    assert_eq!(params.messages[2].tool_calls[0].id, call_id);
    assert_eq!(params.messages[3].role, Role::Tool);
    assert_eq!(
        params.messages[3].tool_call_id.as_deref(),
        Some(call_id.as_str())
    );

    // 4. Reject stateful previous_response_id explicitly with 400
    let stateful = json!({
        "model": MODEL,
        "input": "continue",
        "previous_response_id": "resp_123"
    });
    let (status4, err4) = http_post_json(addr, "/v1/responses", &stateful).await;
    assert_eq!(status4, 400);
    assert_eq!(err4["error"]["param"], "previous_response_id");
    assert!(err4["error"]["message"]
        .as_str()
        .unwrap()
        .to_ascii_lowercase()
        .contains("stateless"));

    // 5. FinishReason::Length -> status: "incomplete", incomplete_details.reason: "max_output_tokens"
    engine.push_fixed(vec![
        StreamEvent::Delta("partial".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Length,
            usage: Usage::new(4, 16),
        },
    ]);
    let length_req = json!({
        "model": MODEL,
        "input": "hi",
        "max_output_tokens": 16,
        "reasoning": {"effort": "none"}
    });
    let (status5, resp5) = http_post_json(addr, "/v1/responses", &length_req).await;
    assert_eq!(status5, 200);
    assert_eq!(resp5["status"], "incomplete");
    assert_eq!(resp5["incomplete_details"]["reason"], "max_output_tokens");

    // 6. Overloaded (queue empty) -> 503, wrong model -> 404
    let (status6, err6) = http_post_json(addr, "/v1/responses", &length_req).await;
    assert_eq!(status6, 503);
    assert_eq!(err6["error"]["code"], "overloaded");

    let wrong_model = json!({"model": "other-model", "input": "hi"});
    let (status7, err7) = http_post_json(addr, "/v1/responses", &wrong_model).await;
    assert_eq!(status7, 404);
    assert_eq!(err7["error"]["code"], "model_not_found");

    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn responses_streaming_sse_sequence() {
    let engine = FakeEngine::new();
    engine.push_fixed(vec![
        StreamEvent::Delta("thinking first</think>\nDone. ".to_string()),
        StreamEvent::Delta(
            "<tool_call>\n<function=echo>\n<parameter=msg>\nok\n</parameter>\n</function>\n</tool_call>\n"
                .to_string(),
        ),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(15, 12),
        },
    ]);

    let (addr, _shared, token, handle) =
        spawn_test_server(engine, Limits::default(), Duration::from_secs(15)).await;

    let req = json!({
        "model": MODEL,
        "input": "hello",
        "stream": true,
        "tools": [{
            "type": "function",
            "name": "echo",
            "parameters": {"type": "object", "properties": {"msg": {"type": "string"}}}
        }]
    });

    let mut stream = http_open_sse(addr, "/v1/responses", &req).await;
    let body = read_sse_to_end(&mut stream).await;
    let events = parse_sse_events(&body);
    let names: Vec<String> = events.iter().filter_map(|(n, _)| n.clone()).collect();

    assert_eq!(names.first().map(String::as_str), Some("response.created"));
    assert_eq!(
        names.get(1).map(String::as_str),
        Some("response.in_progress")
    );
    assert_eq!(names.last().map(String::as_str), Some("response.completed"));
    assert!(names.contains(&"response.output_item.added".to_string()));
    assert!(names.contains(&"response.content_part.added".to_string()));
    assert!(names.contains(&"response.output_text.delta".to_string()));
    assert!(names.contains(&"response.output_text.done".to_string()));
    assert!(names.contains(&"response.function_call_arguments.delta".to_string()));
    assert!(names.contains(&"response.function_call_arguments.done".to_string()));
    assert!(names.contains(&"response.output_item.done".to_string()));

    let completed = events
        .iter()
        .find(|(n, _)| n.as_deref() == Some("response.completed"))
        .map(|(_, v)| v)
        .unwrap();
    assert_eq!(completed["response"]["status"], "completed");
    assert_eq!(completed["response"]["output_text"], "Done. ");

    token.cancel();
    handle.await.unwrap();
}

// ===========================================================================
// 3. SSE Keep-Alive During Long Prefills & Disconnect Cancellation
// ===========================================================================

#[tokio::test]
async fn sse_keep_alive_emitted_during_prefill_on_all_streaming_endpoints() {
    let engine = FakeEngine::new();
    let (addr, _shared, token, handle) =
        spawn_test_server(engine.clone(), Limits::default(), Duration::from_millis(25)).await;

    let endpoints = [
        (
            "/v1/chat/completions",
            json!({"model": MODEL, "stream": true, "enable_thinking": false, "messages": [{"role": "user", "content": "hi"}]}),
            "data: [DONE]",
        ),
        (
            "/v1/messages",
            json!({"model": MODEL, "max_tokens": 64, "stream": true, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "hi"}]}),
            "event: message_stop",
        ),
        (
            "/v1/responses",
            json!({"model": MODEL, "stream": true, "reasoning": {"effort": "none"}, "input": "hi"}),
            "event: response.completed",
        ),
    ];

    for (path, body, end_marker) in endpoints {
        let tx = engine.push_driven();
        let mut stream = http_open_sse(addr, path, &body).await;

        // Wait until at least one keep-alive comment arrives before first token!
        let prefix = read_sse_until(&mut stream, ": keep-alive").await;
        assert!(
            prefix.contains(": keep-alive"),
            "expected keep-alive comment on {path}, got: {prefix}"
        );

        // Now deliver first token and finish
        tx.send(Driven::Delta("ok".to_string())).unwrap();
        tx.send(Driven::Finish(FinishReason::Stop, Usage::new(5, 1)))
            .unwrap();

        let rest = read_sse_until(&mut stream, end_marker).await;
        assert!(rest.contains(end_marker), "missing end marker on {path}");
    }

    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn sse_disconnect_during_prefill_cancels_engine_on_agent_endpoints() {
    for (path, body) in [
        (
            "/v1/messages",
            json!({"model": MODEL, "max_tokens": 64, "stream": true, "messages": [{"role": "user", "content": "hi"}]}),
        ),
        (
            "/v1/responses",
            json!({"model": MODEL, "stream": true, "input": "hi"}),
        ),
    ] {
        let engine = FakeEngine::new();
        let _tx = engine.push_driven();
        let (addr, _shared, token, handle) =
            spawn_test_server(engine.clone(), Limits::default(), Duration::from_millis(25)).await;

        let mut stream = http_open_sse(addr, path, &body).await;
        // Wait for keep-alive to confirm the stream is live and waiting in prefill
        read_sse_until(&mut stream, ": keep-alive").await;
        drop(stream);

        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !engine.cancel_seen() || !engine.idle() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "disconnect did not cancel/free engine on {path}"
            );
            tokio::time::sleep(Duration::from_millis(15)).await;
        }

        token.cancel();
        handle.await.unwrap();
    }
}

// ===========================================================================
// 4. Prefix-Cache Usage Telemetry Across All 3 Endpoints (JSON & SSE)
// ===========================================================================

#[tokio::test]
async fn cache_usage_telemetry_reported_across_all_three_endpoints_json_and_sse() {
    let cases = [
        // Cold miss: 0 cached, 0 newly created.
        Usage::new(100, 10),
        // Cache write: 0 cached, 96 newly created.
        Usage::new(100, 10).with_cache(0, 96),
        // Partial cache hit: 64 cached, 64 newly created out of 140 prompt tokens.
        Usage::new(140, 12).with_cache(64, 64),
        // Full prefix hit: 96 cached, 0 newly created out of 100 prompt tokens.
        Usage::new(100, 8).with_cache(96, 0),
    ];

    let engine = FakeEngine::new();
    for &usage in &cases {
        // 6 requests per case: JSON + SSE across chat, messages, responses.
        for _ in 0..6 {
            engine.push_fixed(vec![
                StreamEvent::Delta("ok".to_string()),
                StreamEvent::Finished {
                    reason: FinishReason::Stop,
                    usage,
                },
            ]);
        }
    }

    let (addr, _shared, token, handle) =
        spawn_test_server(engine, Limits::default(), Duration::from_secs(15)).await;

    for usage in cases {
        let expected_read = usage.cached_tokens.min(usage.prompt_tokens);
        let expected_created = usage
            .cache_creation_tokens
            .min(usage.prompt_tokens.saturating_sub(expected_read));
        let expected_uncached = usage
            .prompt_tokens
            .saturating_sub(expected_read + expected_created);

        // 1. OpenAI Chat Completions (JSON + SSE)
        let chat_req = json!({
            "model": MODEL,
            "enable_thinking": false,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let (status, chat_json) = http_post_json(addr, "/v1/chat/completions", &chat_req).await;
        assert_eq!(status, 200);
        assert_eq!(chat_json["usage"]["prompt_tokens"], usage.prompt_tokens);
        assert_eq!(
            chat_json["usage"]["completion_tokens"],
            usage.completion_tokens
        );
        assert_eq!(
            chat_json["usage"]["total_tokens"],
            usage.prompt_tokens + usage.completion_tokens
        );
        assert_eq!(
            chat_json["usage"]["prompt_tokens_details"]["cached_tokens"],
            expected_read
        );

        let chat_sse_req = json!({
            "model": MODEL,
            "stream": true,
            "enable_thinking": false,
            "messages": [{"role": "user", "content": "hi"}]
        });
        let mut chat_stream = http_open_sse(addr, "/v1/chat/completions", &chat_sse_req).await;
        let chat_raw = read_sse_to_end(&mut chat_stream).await;
        let chat_events = parse_sse_events(&chat_raw);
        let chat_final = chat_events
            .iter()
            .rev()
            .find(|(_, v)| v.get("usage").is_some())
            .map(|(_, v)| v)
            .expect("chat SSE final usage chunk");
        assert_eq!(chat_final["usage"]["prompt_tokens"], usage.prompt_tokens);
        assert_eq!(
            chat_final["usage"]["prompt_tokens_details"]["cached_tokens"],
            expected_read
        );

        // 2. Anthropic Messages API (JSON + SSE)
        let msg_req = json!({
            "model": MODEL,
            "max_tokens": 64,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "hi"}]
        });
        let (status, msg_json) = http_post_json(addr, "/v1/messages", &msg_req).await;
        assert_eq!(status, 200);
        assert_eq!(msg_json["usage"]["input_tokens"], expected_uncached);
        assert_eq!(
            msg_json["usage"]["cache_creation_input_tokens"],
            expected_created
        );
        assert_eq!(msg_json["usage"]["cache_read_input_tokens"], expected_read);
        assert_eq!(msg_json["usage"]["output_tokens"], usage.completion_tokens);
        assert_eq!(
            msg_json["usage"]["input_tokens"].as_u64().unwrap()
                + msg_json["usage"]["cache_creation_input_tokens"]
                    .as_u64()
                    .unwrap()
                + msg_json["usage"]["cache_read_input_tokens"]
                    .as_u64()
                    .unwrap(),
            usage.prompt_tokens as u64
        );

        let msg_sse_req = json!({
            "model": MODEL,
            "max_tokens": 64,
            "stream": true,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "hi"}]
        });
        let mut msg_stream = http_open_sse(addr, "/v1/messages", &msg_sse_req).await;
        let msg_raw = read_sse_to_end(&mut msg_stream).await;
        let msg_events = parse_sse_events(&msg_raw);
        let msg_delta = msg_events
            .iter()
            .find(|(n, _)| n.as_deref() == Some("message_delta"))
            .map(|(_, v)| v)
            .expect("anthropic message_delta event");
        assert_eq!(msg_delta["usage"]["input_tokens"], expected_uncached);
        assert_eq!(
            msg_delta["usage"]["cache_creation_input_tokens"],
            expected_created
        );
        assert_eq!(msg_delta["usage"]["cache_read_input_tokens"], expected_read);
        assert_eq!(msg_delta["usage"]["output_tokens"], usage.completion_tokens);

        // 3. OpenAI Responses API (JSON + SSE)
        let resp_req = json!({
            "model": MODEL,
            "reasoning": {"effort": "none"},
            "input": "hi"
        });
        let (status, resp_json) = http_post_json(addr, "/v1/responses", &resp_req).await;
        assert_eq!(status, 200);
        assert_eq!(resp_json["usage"]["input_tokens"], usage.prompt_tokens);
        assert_eq!(
            resp_json["usage"]["input_tokens_details"]["cached_tokens"],
            expected_read
        );
        assert_eq!(resp_json["usage"]["output_tokens"], usage.completion_tokens);
        assert_eq!(
            resp_json["usage"]["total_tokens"],
            usage.prompt_tokens + usage.completion_tokens
        );

        let resp_sse_req = json!({
            "model": MODEL,
            "stream": true,
            "reasoning": {"effort": "none"},
            "input": "hi"
        });
        let mut resp_stream = http_open_sse(addr, "/v1/responses", &resp_sse_req).await;
        let resp_raw = read_sse_to_end(&mut resp_stream).await;
        let resp_events = parse_sse_events(&resp_raw);
        let resp_completed = resp_events
            .iter()
            .find(|(n, _)| n.as_deref() == Some("response.completed"))
            .map(|(_, v)| v)
            .expect("responses response.completed event");
        assert_eq!(
            resp_completed["response"]["usage"]["input_tokens"],
            usage.prompt_tokens
        );
        assert_eq!(
            resp_completed["response"]["usage"]["input_tokens_details"]["cached_tokens"],
            expected_read
        );
        assert_eq!(
            resp_completed["response"]["usage"]["output_tokens"],
            usage.completion_tokens
        );
        assert_eq!(
            resp_completed["response"]["usage"]["total_tokens"],
            usage.prompt_tokens + usage.completion_tokens
        );
    }

    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn sse_thinking_budget_closure_transitions_cleanly_across_all_three_apis() {
    let engine = FakeEngine::new();
    let (addr, _shared, token, handle) =
        spawn_test_server(engine.clone(), Limits::default(), Duration::from_secs(15)).await;

    let usage = Usage::new(20, 7);

    // 1. OpenAI Chat Completions SSE: reasoning -> forced \n</think>\n\n -> content + exact usage
    engine.push_fixed(vec![
        StreamEvent::Delta("step1".to_string()),
        StreamEvent::Delta(" step2".to_string()),
        StreamEvent::Delta("\n</think>\n\n".to_string()),
        StreamEvent::Delta("Answer!".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage,
        },
    ]);
    let chat_req = json!({
        "model": MODEL,
        "stream": true,
        "thinking_budget": 2,
        "preserve_thinking": false,
        "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "old thinking"},
            {"role": "user", "content": "q2"}
        ]
    });
    let mut chat_stream = http_open_sse(addr, "/v1/chat/completions", &chat_req).await;
    let chat_raw = read_sse_to_end(&mut chat_stream).await;
    let chat_events = parse_sse_events(&chat_raw);
    let mut reasoning_acc = String::new();
    let mut content_acc = String::new();
    let mut final_usage = None;
    for (_, ev) in &chat_events {
        let delta = &ev["choices"][0]["delta"];
        if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
            reasoning_acc.push_str(r);
        }
        if let Some(c) = delta.get("content").and_then(Value::as_str) {
            content_acc.push_str(c);
        }
        if ev.get("usage").is_some_and(|u| !u.is_null()) {
            final_usage = Some(ev["usage"].clone());
        }
    }
    assert_eq!(reasoning_acc, "step1 step2\n");
    assert_eq!(content_acc, "Answer!");
    assert_eq!(final_usage.unwrap()["completion_tokens"], 7);
    let sent = engine.last_params().unwrap();
    assert_eq!(sent.thinking_budget, Some(2));
    assert_eq!(sent.messages[1].reasoning_content, None);

    // 2. Anthropic Messages SSE: thinking block -> content_block_stop -> text block + clear_thinking_20251015
    engine.push_fixed(vec![
        StreamEvent::Delta("think".to_string()),
        StreamEvent::Delta("\n</think>\n\n".to_string()),
        StreamEvent::Delta("Final text".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage,
        },
    ]);
    let msg_req = json!({
        "model": MODEL,
        "max_tokens": 64,
        "stream": true,
        "thinking": {"type": "enabled", "budget_tokens": 1},
        "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": {"type": "thinking_turns", "value": 0}}]},
        "messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "old"}, {"type": "text", "text": "a1"}]},
            {"role": "user", "content": "q2"}
        ]
    });
    let mut msg_stream = http_open_sse(addr, "/v1/messages", &msg_req).await;
    let msg_raw = read_sse_to_end(&mut msg_stream).await;
    let msg_events = parse_sse_events(&msg_raw);
    let block_types: Vec<&str> = msg_events
        .iter()
        .filter(|(n, _)| n.as_deref() == Some("content_block_start"))
        .map(|(_, v)| v["content_block"]["type"].as_str().unwrap())
        .collect();
    assert_eq!(block_types, vec!["thinking", "text"]);
    let msg_delta = msg_events
        .iter()
        .find(|(n, _)| n.as_deref() == Some("message_delta"))
        .map(|(_, v)| v)
        .unwrap();
    assert_eq!(msg_delta["usage"]["output_tokens"], 7);
    let sent_anthropic = engine.last_params().unwrap();
    assert_eq!(sent_anthropic.thinking_budget, Some(1));
    assert_eq!(sent_anthropic.messages[1].reasoning_content, None);

    // 3. OpenAI Responses SSE: reasoning item -> message item + reasoning.budget_tokens
    engine.push_fixed(vec![
        StreamEvent::Delta("r".to_string()),
        StreamEvent::Delta("\n</think>\n\n".to_string()),
        StreamEvent::Delta("Done".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage,
        },
    ]);
    let resp_req = json!({
        "model": MODEL,
        "stream": true,
        "reasoning": {"budget_tokens": 1},
        "preserve_thinking": false,
        "input": "hi"
    });
    let mut resp_stream = http_open_sse(addr, "/v1/responses", &resp_req).await;
    let resp_raw = read_sse_to_end(&mut resp_stream).await;
    let resp_events = parse_sse_events(&resp_raw);
    let item_types: Vec<&str> = resp_events
        .iter()
        .filter(|(n, _)| n.as_deref() == Some("response.output_item.added"))
        .map(|(_, v)| v["item"]["type"].as_str().unwrap())
        .collect();
    assert_eq!(item_types, vec!["reasoning", "message"]);
    let completed = resp_events
        .iter()
        .find(|(n, _)| n.as_deref() == Some("response.completed"))
        .map(|(_, v)| v)
        .unwrap();
    assert_eq!(completed["response"]["usage"]["output_tokens"], 7);
    assert_eq!(engine.last_params().unwrap().thinking_budget, Some(1));

    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn hy4_opensource_format_serves_reasoning_and_tool_calls_across_all_three_apis() {
    let engine = FakeEngine::new();
    let shared = Arc::new(
        Shared::new(engine.clone(), MODEL.to_string(), Limits::default())
            .with_output_format(server::parsers::OutputFormat::Hy4Opensource),
    );
    let app = api::router(shared.clone());
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let token = CancellationToken::new();
    let shutdown = token.clone();
    let handle = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown.cancelled_owned())
            .await
            .unwrap();
    });

    let hy4_stream = || {
        vec![
            StreamEvent::Delta("check city".to_string()),
            StreamEvent::Delta("</think:opensource>\n".to_string()),
            StreamEvent::Delta("Calling tool.".to_string()),
            StreamEvent::Delta(
                "<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Tokyo</arg_value:opensource></tool_call:opensource></tool_calls:opensource>".to_string(),
            ),
            StreamEvent::Finished {
                reason: FinishReason::Stop,
                usage: Usage::new(12, 18),
            },
        ]
    };

    // 1. OpenAI Chat Completions (non-streaming + native Hy4 `reasoning_effort: "high"`):
    engine.push_fixed(hy4_stream());
    let chat_req = json!({
        "model": MODEL,
        "reasoning_effort": "high",
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        }],
        "messages": [{"role": "user", "content": "Weather in Tokyo?"}]
    });
    let (status, chat_val) = http_post_json(addr, "/v1/chat/completions", &chat_req).await;
    assert_eq!(status, 200, "chat failed: {chat_val}");
    let choice = &chat_val["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["reasoning_content"], "check city");
    assert_eq!(choice["message"]["content"], "Calling tool.");
    assert_eq!(
        choice["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    let chat_args: Value = serde_json::from_str(
        choice["message"]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(chat_args["city"], "Tokyo");

    // 1b. OpenAI Chat Completions with `reasoning_effort: "no_think"` does NOT start in thinking:
    engine.push_fixed(vec![
        StreamEvent::Delta("Direct answer.".to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(8, 3),
        },
    ]);
    let nothink_req = json!({
        "model": MODEL,
        "reasoning_effort": "no_think",
        "messages": [{"role": "user", "content": "2+2?"}]
    });
    let (status_nt, nt_val) = http_post_json(addr, "/v1/chat/completions", &nothink_req).await;
    assert_eq!(status_nt, 200, "no_think failed: {nt_val}");
    assert_eq!(nt_val["choices"][0]["message"]["content"], "Direct answer.");
    assert!(nt_val["choices"][0]["message"]["reasoning_content"].is_null());

    // 2. Anthropic Messages:
    engine.push_fixed(hy4_stream());
    let msg_req = json!({
        "model": MODEL,
        "max_tokens": 64,
        "thinking": {"type": "enabled", "budget_tokens": 16},
        "tools": [{
            "name": "get_weather",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
        }],
        "messages": [{"role": "user", "content": "Weather in Tokyo?"}]
    });
    let (status_m, msg_val) = http_post_json(addr, "/v1/messages", &msg_req).await;
    assert_eq!(status_m, 200, "anthropic failed: {msg_val}");
    assert_eq!(msg_val["stop_reason"], "tool_use");
    assert_eq!(msg_val["content"][0]["type"], "thinking");
    assert_eq!(msg_val["content"][0]["thinking"], "check city");
    assert_eq!(msg_val["content"][1]["type"], "text");
    assert_eq!(msg_val["content"][1]["text"], "Calling tool.");
    assert_eq!(msg_val["content"][2]["type"], "tool_use");
    assert_eq!(msg_val["content"][2]["name"], "get_weather");
    assert_eq!(msg_val["content"][2]["input"]["city"], "Tokyo");

    // 3. OpenAI Responses:
    engine.push_fixed(hy4_stream());
    let resp_req = json!({
        "model": MODEL,
        "reasoning": {"effort": "max"},
        "tools": [{
            "type": "function",
            "name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
        }],
        "input": "Weather in Tokyo?"
    });
    let (status_r, resp_val) = http_post_json(addr, "/v1/responses", &resp_req).await;
    assert_eq!(status_r, 200, "responses failed: {resp_val}");
    assert_eq!(resp_val["output"][0]["type"], "reasoning");
    assert_eq!(resp_val["output"][1]["type"], "message");
    assert_eq!(resp_val["output"][2]["type"], "function_call");
    assert_eq!(resp_val["output"][2]["name"], "get_weather");

    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn agent_protocols_pass_through_unknown_tool_calls_and_duplicate_parameters() {
    let engine = FakeEngine::new();
    let (addr, _shared, token, handle) =
        spawn_test_server(engine.clone(), Limits::default(), Duration::from_secs(15)).await;

    let unknown_block = "<tool_call>\n<function=unoffered_tool>\n<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>\n";
    let dup_block = "<tool_call>\n<function=bash>\n<parameter=cmd>\nls\n</parameter>\n<parameter=cmd>\npwd\n</parameter>\n</function>\n</tool_call>\n";

    // 1. Anthropic Messages (/v1/messages): unknown tool + duplicate parameters.
    engine.push_fixed(vec![
        StreamEvent::Delta(unknown_block.to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(10, 6),
        },
    ]);
    let msg_req = json!({
        "model": MODEL,
        "max_tokens": 64,
        "thinking": {"type": "disabled"},
        "tools": [{"name": "bash", "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}}}],
        "messages": [{"role": "user", "content": "check"}]
    });
    let (status_m1, msg_val1) = http_post_json(addr, "/v1/messages", &msg_req).await;
    assert_eq!(status_m1, 200, "anthropic unknown failed: {msg_val1}");
    assert_eq!(msg_val1["stop_reason"], "tool_use");
    assert_eq!(msg_val1["content"][0]["type"], "tool_use");
    assert_eq!(msg_val1["content"][0]["name"], "unoffered_tool");
    assert_eq!(msg_val1["content"][0]["input"], json!({"limit": 5}));

    engine.push_fixed(vec![
        StreamEvent::Delta(dup_block.to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(10, 6),
        },
    ]);
    let (status_m2, msg_val2) = http_post_json(addr, "/v1/messages", &msg_req).await;
    assert_eq!(status_m2, 200, "anthropic dup failed: {msg_val2}");
    assert_eq!(msg_val2["stop_reason"], "tool_use");
    assert_eq!(msg_val2["content"][0]["name"], "bash");
    assert_eq!(msg_val2["content"][0]["input"], json!({"cmd": "pwd"}));

    // 2. OpenAI Responses (/v1/responses): unknown tool + duplicate parameters.
    engine.push_fixed(vec![
        StreamEvent::Delta(unknown_block.to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(10, 6),
        },
    ]);
    let resp_req = json!({
        "model": MODEL,
        "reasoning": {"effort": "none"},
        "tools": [{"type": "function", "name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}],
        "input": "check"
    });
    let (status_r1, resp_val1) = http_post_json(addr, "/v1/responses", &resp_req).await;
    assert_eq!(status_r1, 200, "responses unknown failed: {resp_val1}");
    assert_eq!(resp_val1["status"], "completed");
    assert_eq!(resp_val1["output"][0]["type"], "function_call");
    assert_eq!(resp_val1["output"][0]["name"], "unoffered_tool");
    let r1_args: Value =
        serde_json::from_str(resp_val1["output"][0]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(r1_args, json!({"limit": 5}));

    engine.push_fixed(vec![
        StreamEvent::Delta(dup_block.to_string()),
        StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(10, 6),
        },
    ]);
    let (status_r2, resp_val2) = http_post_json(addr, "/v1/responses", &resp_req).await;
    assert_eq!(status_r2, 200, "responses dup failed: {resp_val2}");
    assert_eq!(resp_val2["status"], "completed");
    assert_eq!(resp_val2["output"][0]["type"], "function_call");
    assert_eq!(resp_val2["output"][0]["name"], "bash");
    let r2_args: Value =
        serde_json::from_str(resp_val2["output"][0]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(r2_args, json!({"cmd": "pwd"}));

    // 3. Anthropic Messages (/v1/messages) streaming SSE: unknown tool + duplicate parameters.
    let mut msg_stream_req = msg_req.clone();
    msg_stream_req["stream"] = json!(true);
    for (block, expected_name, expected_input) in [
        (unknown_block, "unoffered_tool", json!({"limit": 5})),
        (dup_block, "bash", json!({"cmd": "pwd"})),
    ] {
        engine.push_fixed(vec![
            StreamEvent::Delta(block.to_string()),
            StreamEvent::Finished {
                reason: FinishReason::Stop,
                usage: Usage::new(10, 6),
            },
        ]);
        let mut sse = http_open_sse(addr, "/v1/messages", &msg_stream_req).await;
        let body = read_sse_to_end(&mut sse).await;
        let events = parse_sse_events(&body);
        let start = events
            .iter()
            .find(|(n, v)| {
                n.as_deref() == Some("content_block_start")
                    && v["content_block"]["type"] == "tool_use"
            })
            .map(|(_, v)| v)
            .unwrap_or_else(|| panic!("missing tool_use content_block_start: {body}"));
        assert_eq!(start["content_block"]["name"], expected_name);
        let partial_json: String = events
            .iter()
            .filter(|(n, v)| {
                n.as_deref() == Some("content_block_delta")
                    && v["delta"]["type"] == "input_json_delta"
            })
            .filter_map(|(_, v)| v["delta"]["partial_json"].as_str())
            .collect();
        let parsed_input: Value = serde_json::from_str(&partial_json)
            .unwrap_or_else(|e| panic!("invalid input_json_delta {partial_json:?}: {e}"));
        assert_eq!(parsed_input, expected_input);
        let msg_delta = events
            .iter()
            .find(|(n, _)| n.as_deref() == Some("message_delta"))
            .map(|(_, v)| v)
            .expect("missing message_delta");
        assert_eq!(msg_delta["delta"]["stop_reason"], "tool_use");
    }

    // 4. OpenAI Responses (/v1/responses) streaming SSE: unknown tool + duplicate parameters.
    let mut resp_stream_req = resp_req.clone();
    resp_stream_req["stream"] = json!(true);
    for (block, expected_name, expected_args) in [
        (unknown_block, "unoffered_tool", json!({"limit": 5})),
        (dup_block, "bash", json!({"cmd": "pwd"})),
    ] {
        engine.push_fixed(vec![
            StreamEvent::Delta(block.to_string()),
            StreamEvent::Finished {
                reason: FinishReason::Stop,
                usage: Usage::new(10, 6),
            },
        ]);
        let mut sse = http_open_sse(addr, "/v1/responses", &resp_stream_req).await;
        let body = read_sse_to_end(&mut sse).await;
        let events = parse_sse_events(&body);
        let done_item = events
            .iter()
            .find(|(n, v)| {
                n.as_deref() == Some("response.output_item.done")
                    && v["item"]["type"] == "function_call"
            })
            .map(|(_, v)| v)
            .unwrap_or_else(|| panic!("missing function_call response.output_item.done: {body}"));
        assert_eq!(done_item["item"]["name"], expected_name);
        let parsed_args: Value =
            serde_json::from_str(done_item["item"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(parsed_args, expected_args);
    }

    token.cancel();
    handle.await.unwrap();
}

#[tokio::test]
async fn responses_endpoint_maps_engine_client_errors_to_400_on_json_and_stream() {
    let cases = [
        (
            EngineErrorKind::PromptTooLong,
            "the prompt needs 900 tokens but the context admits 512",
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

    for (kind, msg) in cases {
        for want_stream in [false, true] {
            let engine = FakeEngine::new();
            engine.push_failure_first(EngineError {
                kind,
                message: msg.to_string(),
            });
            let (addr, _shared, token, handle) =
                spawn_test_server(engine, Limits::default(), Duration::from_secs(15)).await;
            let req = json!({
                "model": MODEL,
                "input": "hello",
                "stream": want_stream
            });
            let (status, err) = http_post_json(addr, "/v1/responses", &req).await;
            assert_eq!(status, 400, "kind={kind:?} stream={want_stream} err={err}");
            assert_eq!(err["error"]["type"], "invalid_request_error");
            assert_eq!(err["error"]["code"], "invalid_value");
            assert_eq!(err["error"]["param"], "input");
            assert!(
                err["error"]["message"].as_str().unwrap().contains(msg),
                "kind={kind:?} stream={want_stream} err={err}"
            );
            token.cancel();
            handle.await.unwrap();
        }
    }
}

#[tokio::test]
async fn mistral_large5_sse_json_tools_thinking_effort_and_truncation_across_handlers() {
    let engine = FakeEngine::new();
    let shared = Arc::new(
        Shared::new(engine.clone(), MODEL.to_string(), Limits::default())
            .with_output_format(server::parsers::OutputFormat::MistralLarge5),
    );
    let app = api::router(shared.clone());
    let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let token = CancellationToken::new();
    let shutdown = token.clone();
    let handle = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown.cancelled_owned())
            .await
            .unwrap();
    });

    let push_byte_stream = |engine: &FakeEngine, text: &str, reason: FinishReason| {
        let mut events: Vec<StreamEvent> = text
            .chars()
            .map(|ch| {
                let mut buf = [0u8; 4];
                StreamEvent::Delta(ch.encode_utf8(&mut buf).to_string())
            })
            .collect();
        events.push(StreamEvent::Finished {
            reason,
            usage: Usage::new(14, 24),
        });
        engine.push_fixed(events);
    };

    // 1. reasoning_effort normalization & rejection across OpenAI Chat, OpenAI Responses, and Anthropic.
    for (raw, expected) in [
        ("none", "low"),
        ("minimal", "low"),
        ("low", "low"),
        ("high", "high"),
        ("max", "max"),
    ] {
        // OpenAI Chat Completions
        push_byte_stream(
            &engine,
            if expected == "low" {
                "Direct low."
            } else {
                "Plan[/THINK]High."
            },
            FinishReason::Stop,
        );
        let (status, val) = http_post_json(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": MODEL,
                "reasoning_effort": raw,
                "messages": [{"role": "user", "content": "hi"}]
            }),
        )
        .await;
        assert_eq!(status, 200, "chat effort={raw} failed: {val}");
        assert_eq!(
            engine.last_params().unwrap().reasoning_effort.as_deref(),
            Some(expected)
        );
        if expected == "low" {
            assert_eq!(val["choices"][0]["message"]["content"], "Direct low.");
            assert!(val["choices"][0]["message"]["reasoning_content"].is_null());
        } else {
            assert_eq!(val["choices"][0]["message"]["reasoning_content"], "Plan");
            assert_eq!(val["choices"][0]["message"]["content"], "High.");
        }

        // Anthropic Messages (`output_config.effort`)
        push_byte_stream(
            &engine,
            if expected == "low" {
                "Direct anthropic."
            } else {
                "Think[/THINK]Done."
            },
            FinishReason::Stop,
        );
        let (status_a, val_a) = http_post_json(
            addr,
            "/v1/messages",
            &json!({
                "model": MODEL,
                "max_tokens": 64,
                "output_config": {"effort": raw},
                "messages": [{"role": "user", "content": "hi"}]
            }),
        )
        .await;
        assert_eq!(status_a, 200, "anthropic effort={raw} failed: {val_a}");
        assert_eq!(
            engine.last_params().unwrap().reasoning_effort.as_deref(),
            Some(expected)
        );
        if expected == "low" {
            assert_eq!(val_a["content"][0]["type"], "text");
            assert_eq!(val_a["content"][0]["text"], "Direct anthropic.");
        } else {
            assert_eq!(val_a["content"][0]["type"], "thinking");
            assert_eq!(val_a["content"][0]["thinking"], "Think");
            assert_eq!(val_a["content"][1]["type"], "text");
            assert_eq!(val_a["content"][1]["text"], "Done.");
        }
    }

    // Default (omitted reasoning_effort) starts in thinking (`high` default).
    push_byte_stream(&engine, "Default think[/THINK]Answer.", FinishReason::Stop);
    let (status_def, val_def) = http_post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    assert_eq!(status_def, 200);
    assert_eq!(engine.last_params().unwrap().reasoning_effort, None);
    assert_eq!(
        val_def["choices"][0]["message"]["reasoning_content"],
        "Default think"
    );
    assert_eq!(val_def["choices"][0]["message"]["content"], "Answer.");

    // Invalid effort rejected cleanly on all three endpoints.
    for rejected in ["medium", "xhigh", "off", "no_think", "bogus"] {
        let (s_chat, _) = http_post_json(
            addr,
            "/v1/chat/completions",
            &json!({"model": MODEL, "reasoning_effort": rejected, "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert_eq!(s_chat, 400, "chat must reject {rejected}");

        let (s_resp, _) = http_post_json(
            addr,
            "/v1/responses",
            &json!({"model": MODEL, "reasoning": {"effort": rejected}, "input": "hi"}),
        )
        .await;
        assert_eq!(s_resp, 400, "responses must reject {rejected}");

        let (s_anth, _) = http_post_json(
            addr,
            "/v1/messages",
            &json!({"model": MODEL, "max_tokens": 64, "output_config": {"effort": rejected}, "messages": [{"role": "user", "content": "hi"}]}),
        )
        .await;
        assert_eq!(s_anth, 400, "anthropic must reject {rejected}");
    }

    // 2. 1-byte-at-a-time SSE split across `[THINK]...[/THINK][TOOL_CALLS]fn1[ARGS]...`
    //    for BOTH schema-declared AND unoffered (`schema == None`) tools across OpenAI & Anthropic.
    let raw_stream = concat!(
        "[THINK]need fn1 and fn2[/THINK]",
        "[TOOL_CALLS]fn1[ARGS]{\"id\":\"123\",\"flag\":\"true\",\"empty\":\"null\",\"nested\":{\"a\":\"}\"}}",
        "[TOOL_CALLS]fn2[ARGS]{\"n\":42}"
    );
    let declared_openai_tools = json!([
        {
            "type": "function",
            "function": {
                "name": "fn1",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "id": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                        "flag": {"anyOf": [{"type": "string"}, {"type": "boolean"}]},
                        "empty": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                        "nested": {"type": "object"}
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "fn2",
                "parameters": {
                    "type": "object",
                    "properties": {"n": {"type": "integer"}}
                }
            }
        }
    ]);
    let unoffered_openai_tools = json!([
        {
            "type": "function",
            "function": {
                "name": "other_tool",
                "parameters": {"type": "object", "properties": {}}
            }
        }
    ]);

    for tools in [&declared_openai_tools, &unoffered_openai_tools] {
        // 2a. OpenAI Chat Completions 1-byte SSE
        push_byte_stream(&engine, raw_stream, FinishReason::Stop);
        let mut chat_sse = http_open_sse(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": MODEL,
                "stream": true,
                "reasoning_effort": "low",
                "tools": tools,
                "messages": [{"role": "user", "content": "run"}]
            }),
        )
        .await;
        let chat_raw = read_sse_to_end(&mut chat_sse).await;
        let mut reasoning = String::new();
        let mut args_by_idx: [String; 2] = [String::new(), String::new()];
        let mut names_by_idx: [Option<String>; 2] = [None, None];
        let mut finish_reason = None;
        for (_, v) in parse_sse_events(&chat_raw) {
            let delta = &v["choices"][0]["delta"];
            if let Some(r) = delta["reasoning_content"].as_str() {
                reasoning.push_str(r);
            }
            if let Some(tcs) = delta["tool_calls"].as_array() {
                for tc in tcs {
                    let idx = tc["index"].as_u64().unwrap() as usize;
                    if let Some(name) = tc["function"]["name"].as_str() {
                        names_by_idx[idx] = Some(name.to_string());
                    }
                    if let Some(part) = tc["function"]["arguments"].as_str() {
                        args_by_idx[idx].push_str(part);
                    }
                }
            }
            if let Some(fr) = v["choices"][0]["finish_reason"].as_str() {
                finish_reason = Some(fr.to_string());
            }
        }
        assert_eq!(reasoning, "need fn1 and fn2");
        assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(names_by_idx[0].as_deref(), Some("fn1"));
        assert_eq!(names_by_idx[1].as_deref(), Some("fn2"));
        let fn1_args: Value = serde_json::from_str(&args_by_idx[0]).unwrap();
        assert_eq!(fn1_args["id"], json!("123"));
        assert_eq!(fn1_args["flag"], json!("true"));
        assert_eq!(fn1_args["empty"], json!("null"));
        assert_eq!(fn1_args["nested"], json!({"a": "}"}));
        let fn2_args: Value = serde_json::from_str(&args_by_idx[1]).unwrap();
        assert_eq!(fn2_args["n"], json!(42));

        // 2b. OpenAI Responses 1-byte SSE
        let resp_tools = if std::ptr::eq(tools, &declared_openai_tools) {
            json!([
                {
                    "type": "function",
                    "name": "fn1",
                    "parameters": declared_openai_tools[0]["function"]["parameters"]
                },
                {
                    "type": "function",
                    "name": "fn2",
                    "parameters": declared_openai_tools[1]["function"]["parameters"]
                }
            ])
        } else {
            json!([{"type": "function", "name": "other_tool", "parameters": {"type": "object"}}])
        };
        push_byte_stream(&engine, raw_stream, FinishReason::Stop);
        let mut resp_sse = http_open_sse(
            addr,
            "/v1/responses",
            &json!({
                "model": MODEL,
                "stream": true,
                "reasoning": {"effort": "low"},
                "tools": resp_tools,
                "input": "run"
            }),
        )
        .await;
        let resp_raw = read_sse_to_end(&mut resp_sse).await;
        let resp_events = parse_sse_events(&resp_raw);
        let calls: Vec<&Value> = resp_events
            .iter()
            .filter(|(n, v)| {
                n.as_deref() == Some("response.output_item.done")
                    && v["item"]["type"] == "function_call"
            })
            .map(|(_, v)| &v["item"])
            .collect();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["name"], "fn1");
        let r_fn1: Value = serde_json::from_str(calls[0]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(r_fn1["id"], json!("123"));
        assert_eq!(r_fn1["flag"], json!("true"));
        assert_eq!(r_fn1["empty"], json!("null"));
        assert_eq!(r_fn1["nested"], json!({"a": "}"}));
        assert_eq!(calls[1]["name"], "fn2");
        let r_fn2: Value = serde_json::from_str(calls[1]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(r_fn2["n"], json!(42));
    }

    let declared_anth_tools = json!([
        {
            "name": "fn1",
            "input_schema": declared_openai_tools[0]["function"]["parameters"]
        },
        {
            "name": "fn2",
            "input_schema": declared_openai_tools[1]["function"]["parameters"]
        }
    ]);
    let unoffered_anth_tools = json!([
        {
            "name": "other_tool",
            "input_schema": {"type": "object", "properties": {}}
        }
    ]);
    for tools in [&declared_anth_tools, &unoffered_anth_tools] {
        // 2c. Anthropic Messages 1-byte SSE
        push_byte_stream(&engine, raw_stream, FinishReason::Stop);
        let mut anth_sse = http_open_sse(
            addr,
            "/v1/messages",
            &json!({
                "model": MODEL,
                "max_tokens": 128,
                "stream": true,
                "output_config": {"effort": "low"},
                "tools": tools,
                "messages": [{"role": "user", "content": "run"}]
            }),
        )
        .await;
        let anth_raw = read_sse_to_end(&mut anth_sse).await;
        let anth_events = parse_sse_events(&anth_raw);
        let mut tool_names = Vec::new();
        let mut tool_inputs = Vec::new();
        let mut cur_json = String::new();
        let mut in_tool = false;
        for (name, val) in &anth_events {
            match name.as_deref() {
                Some("content_block_start") if val["content_block"]["type"] == "tool_use" => {
                    tool_names.push(val["content_block"]["name"].as_str().unwrap().to_string());
                    cur_json.clear();
                    in_tool = true;
                }
                Some("content_block_delta")
                    if in_tool && val["delta"]["type"] == "input_json_delta" =>
                {
                    cur_json.push_str(val["delta"]["partial_json"].as_str().unwrap());
                }
                Some("content_block_stop") if in_tool => {
                    tool_inputs.push(serde_json::from_str::<Value>(&cur_json).unwrap());
                    in_tool = false;
                }
                _ => {}
            }
        }
        assert_eq!(tool_names, vec!["fn1", "fn2"]);
        assert_eq!(tool_inputs[0]["id"], json!("123"));
        assert_eq!(tool_inputs[0]["flag"], json!("true"));
        assert_eq!(tool_inputs[0]["empty"], json!("null"));
        assert_eq!(tool_inputs[0]["nested"], json!({"a": "}"}));
        assert_eq!(tool_inputs[1]["n"], json!(42));
        let msg_delta = anth_events
            .iter()
            .find(|(n, _)| n.as_deref() == Some("message_delta"))
            .map(|(_, v)| v)
            .unwrap();
        assert_eq!(msg_delta["delta"]["stop_reason"], "tool_use");
    }

    // 3. Truncated `[TOOL_CALLS]fn[ARGS]{"k":"unclosed` at `max_tokens` -> 0 fabricated calls, FinishReason::Length.
    push_byte_stream(
        &engine,
        "[TOOL_CALLS]fn[ARGS]{\"k\":\"unclosed",
        FinishReason::Length,
    );
    let (s_trunc_chat, v_trunc_chat) = http_post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "model": MODEL,
            "reasoning_effort": "low",
            "tools": declared_openai_tools,
            "messages": [{"role": "user", "content": "run"}]
        }),
    )
    .await;
    assert_eq!(s_trunc_chat, 200);
    assert_eq!(v_trunc_chat["choices"][0]["finish_reason"], "length");
    assert!(v_trunc_chat["choices"][0]["message"]["tool_calls"]
        .as_array()
        .unwrap()
        .is_empty());

    push_byte_stream(
        &engine,
        "[TOOL_CALLS]fn[ARGS]{\"k\":\"unclosed",
        FinishReason::Length,
    );
    let (s_trunc_resp, v_trunc_resp) = http_post_json(
        addr,
        "/v1/responses",
        &json!({
            "model": MODEL,
            "reasoning": {"effort": "low"},
            "tools": [{
                "type": "function",
                "name": "fn1",
                "parameters": declared_openai_tools[0]["function"]["parameters"]
            }],
            "input": "run"
        }),
    )
    .await;
    assert_eq!(s_trunc_resp, 200);
    assert_eq!(v_trunc_resp["status"], "incomplete");
    assert_eq!(
        v_trunc_resp["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    assert!(v_trunc_resp["output"]
        .as_array()
        .unwrap()
        .iter()
        .all(|item| item["type"] != "function_call"));

    push_byte_stream(
        &engine,
        "[TOOL_CALLS]fn[ARGS]{\"k\":\"unclosed",
        FinishReason::Length,
    );
    let (s_trunc_anth, v_trunc_anth) = http_post_json(
        addr,
        "/v1/messages",
        &json!({
            "model": MODEL,
            "max_tokens": 64,
            "output_config": {"effort": "low"},
            "tools": declared_anth_tools,
            "messages": [{"role": "user", "content": "run"}]
        }),
    )
    .await;
    assert_eq!(s_trunc_anth, 200);
    assert_eq!(v_trunc_anth["stop_reason"], "max_tokens");
    assert!(v_trunc_anth["content"]
        .as_array()
        .unwrap()
        .iter()
        .all(|b| b["type"] != "tool_use"));

    token.cancel();
    handle.await.unwrap();
}
