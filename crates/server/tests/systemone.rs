//! End-to-end HTTP tests for `ModelKind` / `ModelRuntime` separation,
//! pre-wake kind validation, `/v1/models` metadata, and `POST /v1/systemone`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

use server::api::{self, Shared};
use server::engine::{
    CancelToken, DecisionEngine, Engine, EngineError, EngineErrorKind, FinishReason,
    GenerateParams, Job, ModelEntry, ModelKind, ModelRouter, Overloaded, RequestTokenEstimate,
    ResolveModelError, ResolvedModel, SamplingDefaults, StreamEvent, SystemOneAnswer,
    SystemOneImageInput, SystemOneQuestion, SystemOneRequest, SystemOneResponse, SystemOneUsage,
    Usage,
};
use server::parsers::OutputFormat;
use server::systemone::SYSTEMONE_MAX_BODY_BYTES;
use server::Limits;

const GEN_MODEL: &str = "qwen-gen";
const DEC_MODEL: &str = "clef-flash";

fn valid_png_bytes() -> Vec<u8> {
    vec![
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90,
        0x77, 0x53, 0xde, 0x00, 0x00, 0x00, 0x0c, 0x49, 0x44, 0x41, 0x54, 0x08, 0xd7, 0x63, 0xf8,
        0xcf, 0xc0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xdd, 0x8d, 0xb0, 0x00, 0x00, 0x00,
        0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ]
}

fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3F) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3F) as usize] as char
        } else {
            '='
        });
    }
    out
}

struct StubGenJob {
    emitted: bool,
}

impl Job for StubGenJob {
    fn next_event(&mut self) -> Result<Option<StreamEvent>, EngineError> {
        if !self.emitted {
            self.emitted = true;
            return Ok(Some(StreamEvent::Delta("hello".to_string())));
        }
        Ok(Some(StreamEvent::Finished {
            reason: FinishReason::Stop,
            usage: Usage::new(4, 1),
        }))
    }
}

struct StubGenEngine;

impl Engine for StubGenEngine {
    fn submit(
        &self,
        _params: GenerateParams,
        _cancel: CancelToken,
    ) -> Result<Box<dyn Job + Send>, Overloaded> {
        Ok(Box::new(StubGenJob { emitted: false }))
    }

    fn sampling_defaults(&self) -> SamplingDefaults {
        SamplingDefaults {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            suffix_repetition_length: 0,
        }
    }

    fn context_size(&self) -> usize {
        4096
    }
}

struct StubDecisionEngine {
    last_request: Mutex<Option<SystemOneRequest>>,
    next_error: Mutex<Option<EngineError>>,
}

impl StubDecisionEngine {
    fn new() -> Self {
        Self {
            last_request: Mutex::new(None),
            next_error: Mutex::new(None),
        }
    }

    fn fail_next(&self, error: EngineError) {
        *self.next_error.lock().unwrap() = Some(error);
    }

    fn last_request(&self) -> Option<SystemOneRequest> {
        self.last_request.lock().unwrap().clone()
    }
}

impl DecisionEngine for StubDecisionEngine {
    fn decide(
        &self,
        request: SystemOneRequest,
        _cancel: CancelToken,
    ) -> Result<SystemOneResponse, EngineError> {
        *self.last_request.lock().unwrap() = Some(request.clone());
        if let Some(err) = self.next_error.lock().unwrap().take() {
            return Err(err);
        }
        let mut answers = Vec::with_capacity(request.questions.len());
        for (id, question) in &request.questions {
            let answer = match question {
                SystemOneQuestion::Noul { .. } => SystemOneAnswer::Noul { noul: 0.92 },
                SystemOneQuestion::Choice { criteria, .. } => {
                    let chosen = criteria[0].0.clone();
                    let p = 1.0 / criteria.len() as f64;
                    let probabilities = criteria.iter().map(|(k, _)| (k.clone(), p)).collect();
                    SystemOneAnswer::Choice {
                        choice: chosen,
                        confidence: 0.85,
                        probabilities,
                    }
                }
                SystemOneQuestion::Score { criteria, .. } => {
                    let n = criteria.len();
                    let p = 1.0 / n as f64;
                    let legend = criteria
                        .iter()
                        .enumerate()
                        .map(|(i, v)| (i.to_string(), v.clone()))
                        .collect();
                    let probabilities = (0..n).map(|i| (i.to_string(), p)).collect();
                    SystemOneAnswer::Score {
                        score: (n as f64 - 1.0) / 2.0,
                        confidence: 0.75,
                        legend,
                        probabilities,
                    }
                }
            };
            answers.push((id.clone(), answer));
        }
        Ok(SystemOneResponse {
            model: request.model,
            answers,
            usage: SystemOneUsage::new(42),
        })
    }

    fn context_size(&self) -> usize {
        32768
    }
}

struct LeaseGuard(Arc<AtomicUsize>);
impl Drop for LeaseGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

enum SleepingSlot {
    Generation(Arc<dyn Engine>),
    Decision(Arc<dyn DecisionEngine>),
}

struct TrackedSlot {
    entry: Mutex<ModelEntry>,
    runtime: SleepingSlot,
    wake_count: AtomicUsize,
    try_acquire_count: AtomicUsize,
}

/// Multi-model router where every model starts sleeping (so `try_acquire_loaded`
/// returns `None` and `acquire_model` increments `wake_count` and records the
/// `RequestTokenEstimate`).
struct SleepingMultiRouter {
    slots: Mutex<BTreeMap<String, Arc<TrackedSlot>>>,
    active_leases: Arc<AtomicUsize>,
    last_estimate: Mutex<Option<RequestTokenEstimate>>,
    force_overload: Mutex<bool>,
}

impl SleepingMultiRouter {
    fn new() -> Self {
        Self {
            slots: Mutex::new(BTreeMap::new()),
            active_leases: Arc::new(AtomicUsize::new(0)),
            last_estimate: Mutex::new(None),
            force_overload: Mutex::new(false),
        }
    }

    fn attach_generation(&self, id: &str, engine: Arc<dyn Engine>) {
        let entry =
            ModelEntry::generation(id, 1_729_555_200, Limits::default(), OutputFormat::QwenXml);
        self.slots.lock().unwrap().insert(
            id.to_string(),
            Arc::new(TrackedSlot {
                entry: Mutex::new(entry),
                runtime: SleepingSlot::Generation(engine),
                wake_count: AtomicUsize::new(0),
                try_acquire_count: AtomicUsize::new(0),
            }),
        );
    }

    fn attach_decision(&self, id: &str, engine: Arc<dyn DecisionEngine>) {
        let entry = ModelEntry::decision(id, 1_729_555_200, Limits::default());
        self.slots.lock().unwrap().insert(
            id.to_string(),
            Arc::new(TrackedSlot {
                entry: Mutex::new(entry),
                runtime: SleepingSlot::Decision(engine),
                wake_count: AtomicUsize::new(0),
                try_acquire_count: AtomicUsize::new(0),
            }),
        );
    }

    fn attach_unverified_decision(&self, id: &str, engine: Arc<dyn DecisionEngine>) {
        // Simulates a freshly attached uncached `hf:` Decision model whose
        // default placeholder kind is `Generation` with `kind_verified = false`.
        let entry =
            ModelEntry::generation(id, 1_729_555_200, Limits::default(), OutputFormat::QwenXml)
                .with_kind_verified(false);
        self.slots.lock().unwrap().insert(
            id.to_string(),
            Arc::new(TrackedSlot {
                entry: Mutex::new(entry),
                runtime: SleepingSlot::Decision(engine),
                wake_count: AtomicUsize::new(0),
                try_acquire_count: AtomicUsize::new(0),
            }),
        );
    }

    fn wake_count(&self, id: &str) -> usize {
        self.slots
            .lock()
            .unwrap()
            .get(id)
            .map(|slot| slot.wake_count.load(Ordering::SeqCst))
            .unwrap_or(0)
    }

    fn try_acquire_count(&self, id: &str) -> usize {
        self.slots
            .lock()
            .unwrap()
            .get(id)
            .map(|slot| slot.try_acquire_count.load(Ordering::SeqCst))
            .unwrap_or(0)
    }

    fn last_estimate(&self) -> Option<RequestTokenEstimate> {
        *self.last_estimate.lock().unwrap()
    }

    fn active_leases(&self) -> usize {
        self.active_leases.load(Ordering::SeqCst)
    }
}

impl ModelRouter for SleepingMultiRouter {
    fn list_models(&self) -> Vec<ModelEntry> {
        self.slots
            .lock()
            .unwrap()
            .values()
            .map(|slot| slot.entry.lock().unwrap().clone())
            .collect()
    }

    fn lookup_model(&self, model_id: &str) -> Option<ModelEntry> {
        self.slots
            .lock()
            .unwrap()
            .get(model_id)
            .map(|slot| slot.entry.lock().unwrap().clone())
    }

    fn try_acquire_loaded(
        &self,
        model_id: &str,
    ) -> Option<Result<ResolvedModel, ResolveModelError>> {
        if let Some(slot) = self.slots.lock().unwrap().get(model_id) {
            slot.try_acquire_count.fetch_add(1, Ordering::SeqCst);
        }
        // Always sleeping: forces blocking wake path when acquisition is allowed.
        None
    }

    fn acquire_model(
        &self,
        model_id: &str,
        estimate: RequestTokenEstimate,
        _cancel: CancelToken,
    ) -> Result<ResolvedModel, ResolveModelError> {
        *self.last_estimate.lock().unwrap() = Some(estimate);
        if *self.force_overload.lock().unwrap() {
            return Err(ResolveModelError::Overloaded(
                "UMA headroom busy".to_string(),
            ));
        }
        let slot = self
            .slots
            .lock()
            .unwrap()
            .get(model_id)
            .cloned()
            .ok_or_else(|| ResolveModelError::NotFound(model_id.to_string()))?;
        slot.wake_count.fetch_add(1, Ordering::SeqCst);
        self.active_leases.fetch_add(1, Ordering::SeqCst);
        let lease: Box<dyn Send + Sync> = Box::new(LeaseGuard(Arc::clone(&self.active_leases)));
        let entry_snapshot = {
            let mut entry = slot.entry.lock().unwrap();
            entry.kind = match &slot.runtime {
                SleepingSlot::Generation(_) => ModelKind::Generation,
                SleepingSlot::Decision(_) => ModelKind::Decision,
            };
            entry.kind_verified = true;
            entry.clone()
        };
        Ok(match &slot.runtime {
            SleepingSlot::Generation(engine) => ResolvedModel::generation(
                entry_snapshot.id,
                entry_snapshot.created,
                Arc::clone(engine),
                entry_snapshot.limits,
                entry_snapshot.output_format,
                Some(lease),
            ),
            SleepingSlot::Decision(engine) => ResolvedModel::decision(
                entry_snapshot.id,
                entry_snapshot.created,
                Arc::clone(engine),
                entry_snapshot.limits,
                Some(lease),
            ),
        })
    }
}

async fn send(
    app: &axum::Router,
    req: Request<Body>,
) -> (StatusCode, axum::http::HeaderMap, Value) {
    let resp = app.clone().oneshot(req).await.expect("router response");
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .expect("collect body")
        .to_bytes();
    let json: Value = serde_json::from_slice(&bytes).unwrap_or_else(|err| {
        panic!(
            "expected JSON body for status {status}, got {:?}: {err}",
            String::from_utf8_lossy(&bytes)
        )
    });
    (status, headers, json)
}

fn setup_router() -> (
    axum::Router,
    Arc<Shared>,
    Arc<SleepingMultiRouter>,
    Arc<StubDecisionEngine>,
) {
    let multi = Arc::new(SleepingMultiRouter::new());
    let dec = Arc::new(StubDecisionEngine::new());
    multi.attach_generation(GEN_MODEL, Arc::new(StubGenEngine));
    multi.attach_decision(DEC_MODEL, Arc::clone(&dec) as Arc<dyn DecisionEngine>);
    let shared = Arc::new(Shared::with_router(
        Arc::clone(&multi) as Arc<dyn ModelRouter>,
        Limits::default().max_body_bytes,
    ));
    let app = api::router(Arc::clone(&shared));
    (app, shared, multi, dec)
}

#[tokio::test]
async fn models_endpoints_expose_kind_and_capabilities_for_generation_and_decision() {
    let (app, _shared, _multi, _dec) = setup_router();

    let (status, _, list) = send(
        &app,
        Request::builder()
            .method(Method::GET)
            .uri("/v1/models")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(list["object"], "list");
    let data = list["data"].as_array().expect("data array");
    assert_eq!(data.len(), 2);

    let dec_entry = data.iter().find(|m| m["id"] == DEC_MODEL).unwrap();
    assert_eq!(dec_entry["kind"], "decision");
    assert_eq!(dec_entry["capabilities"], json!(["systemone"]));
    assert_eq!(dec_entry["object"], "model");
    assert_eq!(dec_entry["owned_by"], "genie");

    let gen_entry = data.iter().find(|m| m["id"] == GEN_MODEL).unwrap();
    assert_eq!(gen_entry["kind"], "generation");
    assert_eq!(
        gen_entry["capabilities"],
        json!(["chat", "responses", "messages"])
    );

    // Individual retrieve endpoint mirrors kind and capabilities.
    let (status, _, single_dec) = send(
        &app,
        Request::builder()
            .method(Method::GET)
            .uri(format!("/v1/models/{DEC_MODEL}"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(single_dec["kind"], "decision");
    assert_eq!(single_dec["capabilities"], json!(["systemone"]));

    let (status, _, single_gen) = send(
        &app,
        Request::builder()
            .method(Method::GET)
            .uri(format!("/v1/models/{GEN_MODEL}"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(single_gen["kind"], "generation");
    assert_eq!(
        single_gen["capabilities"],
        json!(["chat", "responses", "messages"])
    );
}

#[tokio::test]
async fn pre_wake_kind_guard_rejects_mismatched_endpoints_without_waking_sleeping_models() {
    let (app, _shared, multi, _dec) = setup_router();

    // 1. Sleeping Decision model hit with /v1/chat/completions -> 400 OpenAI envelope, 0 wakes.
    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "messages": [{"role": "user", "content": "hi"}]
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body={body}");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["code"], "invalid_value");
    assert_eq!(body["error"]["param"], "model");
    assert_eq!(multi.wake_count(DEC_MODEL), 0);
    assert_eq!(multi.try_acquire_count(DEC_MODEL), 0);

    // 2. Sleeping Decision model hit with /v1/responses -> 400 OpenAI envelope, 0 wakes.
    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/responses")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "input": "hi"
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body={body}");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(multi.wake_count(DEC_MODEL), 0);
    assert_eq!(multi.try_acquire_count(DEC_MODEL), 0);

    // 3. Sleeping Decision model hit with /v1/messages -> 400 Anthropic envelope, 0 wakes.
    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/messages")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "hi"}]
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body={body}");
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(multi.wake_count(DEC_MODEL), 0);
    assert_eq!(multi.try_acquire_count(DEC_MODEL), 0);

    // 4. Sleeping Decision model hit with /v1/messages/count_tokens -> 400 Anthropic envelope.
    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/messages/count_tokens")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "messages": [{"role": "user", "content": "hi"}]
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body={body}");
    assert_eq!(body["type"], "error");
    assert_eq!(multi.wake_count(DEC_MODEL), 0);

    // 5. Sleeping Generation model hit with /v1/systemone -> 400 Jev {"detail": ...}, 0 wakes.
    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": GEN_MODEL,
                    "state": "Refund please",
                    "questions": {"billing": {"type": "noul"}}
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body={body}");
    assert!(
        body["detail"].is_string(),
        "expected Jev detail envelope: {body}"
    );
    assert!(body.get("error").is_none());
    assert_eq!(multi.wake_count(GEN_MODEL), 0);
    assert_eq!(multi.try_acquire_count(GEN_MODEL), 0);
}

#[tokio::test]
async fn systemone_tolerant_parsing_answers_usage_and_raii_lease() {
    let (app, _shared, multi, dec) = setup_router();

    let payload = json!({
        "model": DEC_MODEL,
        "state": {"message": "Charged twice", "amount": 19.99},
        "unknown_top": {"nested": [1, 2, 3]},
        "assets": null,
        "images": null,
        "videos": null,
        "questions": {
            "billing": {
                "type": "noul",
                "instructions": null,
                "criteria": null,
                "unknown_q": true
            },
            "tone": {
                "type": "choice",
                "instructions": "What is the tone?",
                "criteria": {
                    "angry": "Hostile",
                    "calm": "Polite"
                }
            },
            "urgency": {
                "type": "score",
                "instructions": "How urgent?",
                "criteria": ["Low", {"desc": "Medium"}, "High"]
            }
        }
    });

    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json; charset=utf-8")
            .header("TypeSafe-Danger-Zone-Foo", "1")
            .header("TypeSafe-Danger-Zone-Images", "true")
            .body(Body::from(payload.to_string()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    assert_eq!(body["model"], DEC_MODEL);
    assert_eq!(body["answers"]["billing"]["type"], "noul");
    assert_eq!(body["answers"]["billing"]["noul"], 0.92);
    assert_eq!(body["answers"]["tone"]["type"], "choice");
    assert_eq!(body["answers"]["tone"]["choice"], "angry");
    assert_eq!(body["answers"]["tone"]["confidence"], 0.85);
    assert_eq!(body["answers"]["urgency"]["type"], "score");
    assert_eq!(body["answers"]["urgency"]["score"], 1.0);
    assert_eq!(body["answers"]["urgency"]["legend"]["1"]["desc"], "Medium");
    assert_eq!(body["usage"]["input_tokens"], 42);
    assert_eq!(body["usage"]["output_tokens"], 0);

    // Model was woken once and RAII lease was released cleanly.
    assert_eq!(multi.wake_count(DEC_MODEL), 1);
    assert_eq!(multi.active_leases(), 0);
    assert_eq!(multi.last_estimate().unwrap().decode_tokens, 0);
    assert!(dec.last_request().is_some());
}

#[tokio::test]
async fn systemone_route_scoped_32mib_limit_allows_4mib_png_and_rejects_over_32mib() {
    let (app, _shared, multi, dec) = setup_router();

    // 1. 4 MiB inline base64 PNG (~5.6 MiB HTTP body) succeeds even though default
    //    server max_body_bytes is 1 MiB, and RequestPeek discounts base64 bytes.
    let mut big_png = valid_png_bytes();
    big_png.resize(4 * 1024 * 1024, 0x42);
    let b64 = encode_base64(&big_png);
    let req_body = json!({
        "model": DEC_MODEL,
        "state": "Look at photo",
        "questions": {"bright": {"type": "noul"}},
        "assets": {
            "photo": {
                "type": "image",
                "format": "png",
                "data_base64": b64,
                "extra_meta": "ignored"
            }
        }
    })
    .to_string();
    assert!(req_body.len() > 5 * 1024 * 1024);

    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(req_body))
            .unwrap(),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "4 MiB PNG must pass under 32 MiB cap: {body}"
    );
    let est = multi.last_estimate().expect("wake estimate recorded");
    assert_eq!(est.decode_tokens, 0);
    assert!(
        est.prefill_tokens < 1024,
        "base64 bytes must be discounted in RequestPeek; got {} prefill tokens",
        est.prefill_tokens
    );
    let captured = dec.last_request().expect("decision request recorded");
    assert_eq!(captured.assets.len(), 1);
    match &captured.assets[0].image {
        SystemOneImageInput::Inline { data, media_type } => {
            assert_eq!(data.len(), 4 * 1024 * 1024);
            assert_eq!(media_type.as_deref(), Some("image/png"));
        }
        other => panic!("expected inline bytes, got {other:?}"),
    }

    // 2. > 32 MiB body on /v1/systemone returns 413 with Jev {"detail": ...}.
    let over_32mib = vec![b' '; SYSTEMONE_MAX_BODY_BYTES + 1];
    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(over_32mib))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "body={body}");
    assert!(body["detail"].as_str().unwrap().contains("33554432"));
    assert!(body.get("error").is_none());

    // 3. Existing 1 MiB cap on /v1/chat/completions and /v1/messages remains intact.
    let over_1mib = vec![b' '; Limits::default().max_body_bytes + 1];
    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(over_1mib.clone()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(body["error"]["code"], "request_too_large");

    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/messages")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(over_1mib))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "request_too_large");
}

#[tokio::test]
async fn systemone_error_envelopes_cover_400_404_405_415_500_and_503() {
    let (app, shared, multi, dec) = setup_router();

    // 405 Method Not Allowed on GET /v1/systemone.
    let (status, headers, body) = send(
        &app,
        Request::builder()
            .method(Method::GET)
            .uri("/v1/systemone")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(headers.get(header::ALLOW).unwrap(), "POST");
    assert!(body["detail"].as_str().unwrap().contains("GET"));

    // 415 Unsupported Media Type on multipart/form-data and text/plain.
    for ct in ["multipart/form-data; boundary=----genie", "text/plain"] {
        let (status, _, body) = send(
            &app,
            Request::builder()
                .method(Method::POST)
                .uri("/v1/systemone")
                .header(header::CONTENT_TYPE, ct)
                .body(Body::from("raw payload"))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE, "ct={ct}");
        assert!(body["detail"].is_string());
    }

    // 404 Not Found for unattached model.
    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": "does-not-exist",
                    "state": "x",
                    "questions": {"q": {"type": "noul"}}
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert!(body["detail"].as_str().unwrap().contains("does-not-exist"));

    // 400 validation errors never wake the sleeping decision model.
    for bad in [
        json!({"model": DEC_MODEL, "state": "x", "questions": {"b": {"type": "box"}}}),
        json!({"model": DEC_MODEL, "state": "x", "videos": ["v.mp4"], "questions": {"q": {"type": "noul"}}}),
        json!({"model": DEC_MODEL, "state": "x", "questions": {"c": {"type": "choice", "criteria": {}}}}),
        json!({"model": DEC_MODEL, "state": "x", "questions": {"s": {"type": "score", "criteria": ["one"]}}}),
        json!({"model": DEC_MODEL, "state": "x", "questions": {"q": {"type": "noul"}}, "images": ["!!!"]}),
    ] {
        let (status, _, body) = send(
            &app,
            Request::builder()
                .method(Method::POST)
                .uri("/v1/systemone")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(bad.to_string()))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "bad={bad}");
        assert!(body["detail"].is_string());
    }
    assert_eq!(multi.wake_count(DEC_MODEL), 0);

    let valid_req = || {
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "state": "x",
                    "questions": {"q": {"type": "noul"}}
                })
                .to_string(),
            ))
            .unwrap()
    };

    // 400 from engine PromptTooLong.
    dec.fail_next(EngineError {
        kind: EngineErrorKind::PromptTooLong,
        message: "context exceeded".to_string(),
    });
    let (status, _, body) = send(&app, valid_req()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["detail"], "context exceeded");

    // 500 from engine Device error.
    dec.fail_next(EngineError {
        kind: EngineErrorKind::Device,
        message: "metal boom".to_string(),
    });
    let (status, _, body) = send(&app, valid_req()).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(body["detail"].as_str().unwrap().contains("metal boom"));

    // 503 from engine Overloaded.
    dec.fail_next(EngineError::overloaded("decision queue full"));
    let (status, _, body) = send(&app, valid_req()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["detail"], "decision queue full");

    // 503 from router Overloaded.
    *multi.force_overload.lock().unwrap() = true;
    let (status, _, body) = send(&app, valid_req()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(body["detail"].as_str().unwrap().contains("UMA headroom"));
    *multi.force_overload.lock().unwrap() = false;

    // 503 during server shutdown.
    shared.shutdown.store(true, Ordering::SeqCst);
    let (status, _, body) = send(&app, valid_req()).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(body["detail"].as_str().unwrap().contains("shutting down"));
}

async fn spawn_fixture_http(
    status_line: &'static str,
    content_type: &'static str,
    body: Vec<u8>,
) -> (String, tokio::task::JoinHandle<()>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let mut req_buf = [0u8; 1024];
            let _ = stream.read(&mut req_buf).await;
            let head = format!(
                "HTTP/1.1 {status_line}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes()).await;
            let _ = stream.write_all(&body).await;
            let _ = stream.shutdown().await;
        }
    });
    (format!("http://127.0.0.1:{}/img.png", addr.port()), handle)
}

#[tokio::test]
async fn systemone_fetches_http_image_urls_and_rejects_bad_urls_before_waking() {
    let (app, _shared, multi, dec) = setup_router();
    let png = valid_png_bytes();

    // Bad remote URL (404) fails with 400 and does NOT wake sleeping decision model.
    let (missing_url, missing_handle) =
        spawn_fixture_http("404 Not Found", "text/plain", b"nope".to_vec()).await;
    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "state": "check image",
                    "questions": {"q": {"type": "noul"}},
                    "images": [missing_url]
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body={body}");
    assert!(body["detail"].is_string());
    assert_eq!(multi.wake_count(DEC_MODEL), 0);
    missing_handle.await.unwrap();

    // Valid remote PNG URL is fetched and inlined before DecisionEngine::decide.
    let (ok_url, ok_handle) = spawn_fixture_http("200 OK", "image/png", png.clone()).await;
    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "state": "check photo",
                    "questions": {"q": {"type": "noul"}},
                    "assets": {"photo": {"url": ok_url}}
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let captured = dec.last_request().expect("decision request captured");
    assert_eq!(
        captured.assets[0].image,
        SystemOneImageInput::Inline {
            data: png.clone(),
            media_type: Some("image/png".to_string())
        }
    );
    ok_handle.await.unwrap();

    // Token estimate must be computed BEFORE remote URL bytes are inlined, so
    // fetching a payload larger than the JSON wire body does not collapse
    // `input_tokens` to 1.
    let mut padded_png = png;
    padded_png.extend(std::iter::repeat_n(0u8, 4096));
    let long_state = "review state sentence ".repeat(60); // ~1320 bytes
    let (big_url, big_handle) = spawn_fixture_http("200 OK", "image/png", padded_png).await;
    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "state": long_state,
                    "questions": {"q": {"type": "noul"}},
                    "assets": {"photo": {"url": big_url}}
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let est = multi
        .last_estimate
        .lock()
        .unwrap()
        .expect("token estimate recorded");
    assert!(
        est.prefill_tokens > 100,
        "expected pre-inline token estimate > 100, got {:?}",
        est
    );
    big_handle.await.unwrap();

    // More than 16 remote image URLs in one request must be rejected with 400
    // before any fetch or model wake.
    let too_many_urls: Vec<String> = (0..17)
        .map(|i| format!("http://127.0.0.1:9/img_{i}.png"))
        .collect();
    let wakes_before = multi.wake_count(DEC_MODEL);
    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "state": "too many urls",
                    "questions": {"q": {"type": "noul"}},
                    "images": too_many_urls
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body={body}");
    assert!(
        body["detail"]
            .as_str()
            .is_some_and(|s| s.contains("too many remote image URLs")),
        "expected cap detail, got {body}"
    );
    assert_eq!(multi.wake_count(DEC_MODEL), wakes_before);
}

#[tokio::test]
async fn unverified_hf_decision_model_wakes_and_serves_systemone_on_first_request() {
    let (app, _shared, multi, dec) = setup_router();
    multi.attach_unverified_decision(
        "clef-hf-uncached",
        Arc::clone(&dec) as Arc<dyn DecisionEngine>,
    );

    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": "clef-hf-uncached",
                    "state": "uncached hf wake",
                    "questions": {"q": {"type": "noul"}}
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    assert_eq!(multi.wake_count("clef-hf-uncached"), 1);
    assert_eq!(body["answers"]["q"]["noul"], json!(0.92));

    // Post-wake reconciliation updated `entry.kind = Decision, kind_verified = true`,
    // so a subsequent `/v1/chat/completions` call is rejected pre-wake without waking again.
    let reconciled = multi
        .lookup_model("clef-hf-uncached")
        .expect("entry exists");
    assert_eq!(reconciled.kind, ModelKind::Decision);
    assert!(reconciled.kind_verified);
    let (chat_status, _, chat_body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": "clef-hf-uncached",
                    "messages": [{"role": "user", "content": "hi"}]
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(chat_status, StatusCode::BAD_REQUEST, "body={chat_body}");
    assert_eq!(multi.wake_count("clef-hf-uncached"), 1);
}

#[tokio::test]
async fn single_decision_router_and_model_kind_serde_work_end_to_end() {
    assert_eq!(
        serde_json::to_string(&ModelKind::Generation).unwrap(),
        r#""generation""#
    );
    assert_eq!(
        serde_json::to_string(&ModelKind::Decision).unwrap(),
        r#""decision""#
    );
    assert_eq!(
        serde_json::from_str::<ModelKind>(r#""decision""#).unwrap(),
        ModelKind::Decision
    );
    assert_eq!(ModelKind::Generation.as_str(), "generation");
    assert_eq!(ModelKind::Decision.as_str(), "decision");

    let dec = Arc::new(StubDecisionEngine::new());
    let shared = Arc::new(Shared::new_decision(
        Arc::clone(&dec) as Arc<dyn DecisionEngine>,
        DEC_MODEL.to_string(),
        Limits::default(),
    ));
    let app = api::router(shared);

    // /v1/models advertises decision kind and capabilities.
    let (status, _, models) = send(
        &app,
        Request::builder()
            .method(Method::GET)
            .uri("/v1/models")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(models["data"][0]["kind"], "decision");
    assert_eq!(models["data"][0]["capabilities"], json!(["systemone"]));

    // /v1/chat/completions rejects the decision model with 400 OpenAI envelope.
    let (status, _, err_body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "messages": [{"role": "user", "content": "hi"}]
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(err_body["error"]["code"], "invalid_value");

    // /v1/systemone succeeds.
    let (status, _, ok_body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "state": "Refund requested",
                    "questions": {"refund": {"type": "noul"}}
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ok_body["answers"]["refund"]["noul"], 0.92);
    assert_eq!(ok_body["usage"]["output_tokens"], 0);
}

#[tokio::test]
async fn no_private_image_urls_blocks_loopback_and_smuggled_urls_across_endpoints() {
    let multi = Arc::new(SleepingMultiRouter::new());
    let dec = Arc::new(StubDecisionEngine::new());
    multi.attach_generation(GEN_MODEL, Arc::new(StubGenEngine));
    multi.attach_decision(DEC_MODEL, Arc::clone(&dec) as Arc<dyn DecisionEngine>);
    let shared = Arc::new(
        Shared::with_router(
            Arc::clone(&multi) as Arc<dyn ModelRouter>,
            Limits::default().max_body_bytes,
        )
        .with_block_private_image_urls(true),
    );
    let app = api::router(shared);

    // 1. `/v1/systemone` rejects loopback, IPv6 loopback, metadata, and userinfo URLs
    //    with 400 BEFORE waking the sleeping decision model.
    for blocked_url in [
        "http://127.0.0.1:8080/img.png",
        "http://[::1]:8080/img.png",
        "http://169.254.169.254/latest/meta-data/",
        "http://public.example@127.0.0.1:8080/img.png",
    ] {
        let (status, _, body) = send(
            &app,
            Request::builder()
                .method(Method::POST)
                .uri("/v1/systemone")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": DEC_MODEL,
                        "state": "check blocked url",
                        "questions": {"q": {"type": "noul"}},
                        "images": [blocked_url]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "url={blocked_url} body={body}"
        );
        assert_eq!(
            multi.wake_count(DEC_MODEL),
            0,
            "url={blocked_url} must not wake model"
        );
    }

    // 2. `/v1/chat/completions` applies the exact same `--no-private-image-urls` guard.
    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": GEN_MODEL,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {"type": "image_url", "image_url": {"url": "http://127.0.0.1:8080/img.png"}}
                        ]
                    }]
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body={body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("--no-private-image-urls")),
        "expected --no-private-image-urls error detail, got {body}"
    );
}

async fn spawn_multi_fixture_http(
    status_line: &'static str,
    content_type: &'static str,
    body: Vec<u8>,
    max_requests: usize,
) -> (String, tokio::task::JoinHandle<()>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        for _ in 0..max_requests {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let mut req_buf = [0u8; 1024];
            let _ = stream.read(&mut req_buf).await;
            let head = format!(
                "HTTP/1.1 {status_line}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes()).await;
            let _ = stream.write_all(&body).await;
            let _ = stream.shutdown().await;
        }
    });
    (format!("http://127.0.0.1:{}/img.png", addr.port()), handle)
}

#[tokio::test]
async fn limits_max_images_enforces_default_16_and_raised_32() {
    assert_eq!(server::DEFAULT_MAX_IMAGES, 16);
    assert_eq!(Limits::default().max_images, 16);

    let png = valid_png_bytes();
    let b64_png = format!("data:image/png;base64,{}", encode_base64(&png));

    // Default limit (16): 16 inline allowed, 17 inline rejected before wake.
    let (default_app, _shared, default_multi, default_dec) = setup_router();
    let inline_16: Vec<String> = vec![b64_png.clone(); 16];
    let inline_17: Vec<String> = vec![b64_png.clone(); 17];

    let (status, _, body) = send(
        &default_app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "state": "16 inline images",
                    "questions": {"q": {"type": "noul"}},
                    "images": inline_16
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    assert_eq!(default_dec.last_request().unwrap().images.len(), 16);

    let wakes_before = default_multi.wake_count(DEC_MODEL);
    let (status, _, body) = send(
        &default_app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "state": "17 inline images",
                    "questions": {"q": {"type": "noul"}},
                    "images": inline_17
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body={body}");
    assert!(
        body["detail"].as_str().is_some_and(|s| s.contains("16")),
        "expected limit 16 in detail, got {body}"
    );
    assert_eq!(default_multi.wake_count(DEC_MODEL), wakes_before);

    // Mixed 10 inline + 7 URL (17 total) rejected before wake or fetch.
    let mut mixed_17: Vec<String> = vec![b64_png.clone(); 10];
    mixed_17.extend((0..7).map(|i| format!("http://127.0.0.1:9/img_{i}.png")));
    let (status, _, body) = send(
        &default_app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "state": "mixed 17 images",
                    "questions": {"q": {"type": "noul"}},
                    "images": mixed_17
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body={body}");
    assert!(
        body["detail"].as_str().is_some_and(|s| s.contains("16")),
        "expected limit 16 in detail, got {body}"
    );
    assert_eq!(default_multi.wake_count(DEC_MODEL), wakes_before);

    // Default limit (16): 16 remote URLs succeed.
    let (url_16_base, url_16_handle) =
        spawn_multi_fixture_http("200 OK", "image/png", png.clone(), 16).await;
    let urls_16: Vec<String> = (0..16).map(|i| format!("{url_16_base}?i={i}")).collect();
    let (status, _, body) = send(
        &default_app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "state": "16 url images",
                    "questions": {"q": {"type": "noul"}},
                    "images": urls_16
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    assert_eq!(default_dec.last_request().unwrap().images.len(), 16);
    url_16_handle.await.unwrap();

    // Raised limit (32): 32 URL images allowed, 33 URL images rejected with 400.
    let raised_limits = Limits {
        max_images: 32,
        ..Limits::default()
    };
    let raised_dec = Arc::new(StubDecisionEngine::new());
    let raised_app = api::router(Arc::new(Shared::new_decision(
        Arc::clone(&raised_dec) as Arc<dyn DecisionEngine>,
        DEC_MODEL.to_string(),
        raised_limits,
    )));

    let (url_32_base, url_32_handle) =
        spawn_multi_fixture_http("200 OK", "image/png", png, 32).await;
    let urls_32: Vec<String> = (0..32).map(|i| format!("{url_32_base}?i={i}")).collect();
    let (status, _, body) = send(
        &raised_app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "state": "32 url images",
                    "questions": {"q": {"type": "noul"}},
                    "images": urls_32
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    assert_eq!(raised_dec.last_request().unwrap().images.len(), 32);
    url_32_handle.await.unwrap();

    let urls_33: Vec<String> = (0..33)
        .map(|i| format!("http://127.0.0.1:9/img_{i}.png"))
        .collect();
    let (status, _, body) = send(
        &raised_app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "state": "33 url images",
                    "questions": {"q": {"type": "noul"}},
                    "images": urls_33
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body={body}");
    assert!(
        body["detail"]
            .as_str()
            .is_some_and(|s| s.contains("too many remote image URLs") && s.contains("32")),
        "expected cap 32 detail, got {body}"
    );

    // Raised limit (32): 32 inline allowed, 33 inline rejected.
    let inline_32: Vec<String> = vec![b64_png.clone(); 32];
    let inline_33: Vec<String> = vec![b64_png; 33];
    let (status, _, body) = send(
        &raised_app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "state": "32 inline images",
                    "questions": {"q": {"type": "noul"}},
                    "images": inline_32
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    assert_eq!(raised_dec.last_request().unwrap().images.len(), 32);

    let (status, _, body) = send(
        &raised_app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "state": "33 inline images",
                    "questions": {"q": {"type": "noul"}},
                    "images": inline_33
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body={body}");
    assert!(
        body["detail"].as_str().is_some_and(|s| s.contains("32")),
        "expected limit 32 in detail, got {body}"
    );
}

#[tokio::test]
async fn systemone_parses_and_validates_max_length_and_max_state_tokens() {
    let dec = Arc::new(StubDecisionEngine::new());
    let app = api::router(Arc::new(Shared::new_decision(
        Arc::clone(&dec) as Arc<dyn DecisionEngine>,
        DEC_MODEL.to_string(),
        Limits::default(),
    )));

    // Omitted -> None, None.
    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "state": "omitted bounds",
                    "questions": {"q": {"type": "noul"}},
                    "future_unknown_field": {"nested": [1, 2, 3]}
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let captured = dec.last_request().unwrap();
    assert_eq!(captured.max_length, None);
    assert_eq!(captured.max_state_tokens, None);

    // Explicit null -> None, None.
    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "state": "null bounds",
                    "questions": {"q": {"type": "noul"}},
                    "max_length": null,
                    "max_state_tokens": null
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let captured = dec.last_request().unwrap();
    assert_eq!(captured.max_length, None);
    assert_eq!(captured.max_state_tokens, None);

    // Valid positive max_length and zero max_state_tokens.
    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "state": "valid bounds zero state",
                    "questions": {"q": {"type": "noul"}},
                    "max_length": 4096,
                    "max_state_tokens": 0
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let captured = dec.last_request().unwrap();
    assert_eq!(captured.max_length, Some(4096));
    assert_eq!(captured.max_state_tokens, Some(0));

    // Valid minimal max_length (1) and positive max_state_tokens.
    let (status, _, body) = send(
        &app,
        Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(
                json!({
                    "model": DEC_MODEL,
                    "state": "valid positive bounds",
                    "questions": {"q": {"type": "noul"}},
                    "max_length": 1,
                    "max_state_tokens": 2048
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body={body}");
    let captured = dec.last_request().unwrap();
    assert_eq!(captured.max_length, Some(1));
    assert_eq!(captured.max_state_tokens, Some(2048));

    // Invalid max_length values -> HTTP 400 with {"detail": "..."}.
    for bad in [
        json!(0),
        json!(-1),
        json!("128"),
        json!(1.5),
        json!(1.0),
        json!(true),
        json!({}),
        json!([]),
    ] {
        let (status, _, body) = send(
            &app,
            Request::builder()
                .method(Method::POST)
                .uri("/v1/systemone")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": DEC_MODEL,
                        "state": "bad max_length",
                        "questions": {"q": {"type": "noul"}},
                        "max_length": bad
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "bad={bad} body={body}");
        assert!(
            body["detail"]
                .as_str()
                .is_some_and(|s| s.contains("max_length")),
            "bad={bad} body={body}"
        );
    }

    // Invalid max_state_tokens values -> HTTP 400 with {"detail": "..."}.
    for bad in [
        json!(-1),
        json!("64"),
        json!(1.5),
        json!(1.0),
        json!(true),
        json!({}),
        json!([]),
    ] {
        let (status, _, body) = send(
            &app,
            Request::builder()
                .method(Method::POST)
                .uri("/v1/systemone")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(
                    json!({
                        "model": DEC_MODEL,
                        "state": "bad max_state_tokens",
                        "questions": {"q": {"type": "noul"}},
                        "max_state_tokens": bad
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "bad={bad} body={body}");
        assert!(
            body["detail"]
                .as_str()
                .is_some_and(|s| s.contains("max_state_tokens")),
            "bad={bad} body={body}"
        );
    }
}
