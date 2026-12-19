//! Integration tests for `ModelKind::Transcription`, `AudioEngine`,
//! `POST /v1/audio/transcriptions`, `POST /v1/audio/alignments`,
//! audio body-limit middleware, and all 6 cross-endpoint kind-mismatch guards.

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
    AudioAlignmentRequest, AudioAlignmentResponse, AudioEngine, AudioSegment,
    AudioTranscriptionRequest, AudioTranscriptionResponse, AudioWord, CancelToken, DecisionEngine,
    Engine, EngineError, EngineErrorKind, FinishReason, GenerateParams, Job, ModelEntry, ModelKind,
    ModelRouter, Overloaded, RequestTokenEstimate, ResolveModelError, ResolvedModel,
    SamplingDefaults, StreamEvent, SystemOneRequest, SystemOneResponse, SystemOneUsage,
    TimestampGranularity, TimestampResolution, TranscriptMode, Usage,
};
use server::parsers::OutputFormat;
use server::{Limits, DEFAULT_AUDIO_MAX_BODY_BYTES};

const GEN_MODEL: &str = "qwen-gen";
const DEC_MODEL: &str = "clef-dec";
const ASR_MODEL: &str = "cohere-asr";
const BOUNDARY: &str = "----GenieAudioTestBoundary";

enum MultipartPart<'a> {
    Text {
        name: &'a str,
        value: &'a str,
    },
    File {
        name: &'a str,
        filename: &'a str,
        content_type: &'a str,
        bytes: &'a [u8],
    },
}

fn build_multipart(parts: &[MultipartPart<'_>]) -> Vec<u8> {
    let mut body = Vec::new();
    for part in parts {
        body.extend_from_slice(format!("--{BOUNDARY}\r\n").as_bytes());
        match part {
            MultipartPart::Text { name, value } => {
                body.extend_from_slice(
                    format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
                );
                body.extend_from_slice(value.as_bytes());
                body.extend_from_slice(b"\r\n");
            }
            MultipartPart::File {
                name,
                filename,
                content_type,
                bytes,
            } => {
                body.extend_from_slice(
                    format!(
                        "Content-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\nContent-Type: {content_type}\r\n\r\n"
                    )
                    .as_bytes(),
                );
                body.extend_from_slice(bytes);
                body.extend_from_slice(b"\r\n");
            }
        }
    }
    body.extend_from_slice(format!("--{BOUNDARY}--\r\n").as_bytes());
    body
}

fn multipart_content_type() -> String {
    format!("multipart/form-data; boundary={BOUNDARY}")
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

struct StubDecisionEngine;

impl DecisionEngine for StubDecisionEngine {
    fn decide(
        &self,
        request: SystemOneRequest,
        _cancel: CancelToken,
    ) -> Result<SystemOneResponse, EngineError> {
        Ok(SystemOneResponse {
            model: request.model,
            answers: vec![],
            usage: SystemOneUsage::new(1),
        })
    }

    fn context_size(&self) -> usize {
        8192
    }
}

struct StubAudioEngine {
    last_transcribe: Mutex<Option<AudioTranscriptionRequest>>,
    last_align: Mutex<Option<AudioAlignmentRequest>>,
    next_error: Mutex<Option<EngineError>>,
    alignment_error: Mutex<Option<String>>,
    detected_language: Mutex<Option<String>>,
}

impl StubAudioEngine {
    fn new() -> Self {
        Self {
            last_transcribe: Mutex::new(None),
            last_align: Mutex::new(None),
            next_error: Mutex::new(None),
            alignment_error: Mutex::new(None),
            detected_language: Mutex::new(None),
        }
    }

    fn fail_next(&self, err: EngineError) {
        *self.next_error.lock().unwrap() = Some(err);
    }

    fn set_alignment_error(&self, err: Option<&str>) {
        *self.alignment_error.lock().unwrap() = err.map(str::to_string);
    }

    fn last_transcribe(&self) -> AudioTranscriptionRequest {
        self.last_transcribe.lock().unwrap().clone().unwrap()
    }

    fn last_align(&self) -> AudioAlignmentRequest {
        self.last_align.lock().unwrap().clone().unwrap()
    }
}

impl AudioEngine for StubAudioEngine {
    fn transcribe(
        &self,
        request: AudioTranscriptionRequest,
        _cancel: CancelToken,
    ) -> Result<AudioTranscriptionResponse, EngineError> {
        *self.last_transcribe.lock().unwrap() = Some(request.clone());
        if let Some(err) = self.next_error.lock().unwrap().take() {
            return Err(err);
        }
        let language = request
            .language
            .clone()
            .or_else(|| self.detected_language.lock().unwrap().clone());
        Ok(AudioTranscriptionResponse {
            text: "Hello world".to_string(),
            language,
            duration: 2.34,
            words: vec![
                AudioWord {
                    word: "Hello".to_string(),
                    start: 0.1,
                    end: 0.5,
                },
                AudioWord {
                    word: "world".to_string(),
                    start: 0.6,
                    end: 1.25,
                },
            ],
            segments: vec![AudioSegment {
                id: 0,
                start: 0.1,
                end: 1.25,
                text: "Hello world".to_string(),
            }],
        })
    }

    fn align(
        &self,
        request: AudioAlignmentRequest,
        _cancel: CancelToken,
    ) -> Result<AudioAlignmentResponse, EngineError> {
        *self.last_align.lock().unwrap() = Some(request.clone());
        if let Some(err) = self.next_error.lock().unwrap().take() {
            return Err(err);
        }
        let words: Vec<AudioWord> = request
            .text
            .split_whitespace()
            .enumerate()
            .map(|(idx, word)| AudioWord {
                word: word.to_string(),
                start: idx as f64 * 0.2,
                end: idx as f64 * 0.2 + 0.15,
            })
            .collect();
        Ok(AudioAlignmentResponse {
            words,
            unaligned_words: vec!["uh".to_string()],
            alignment_error: self.alignment_error.lock().unwrap().clone(),
            duration: 1.5,
        })
    }
}

enum SleepingSlot {
    Generation(Arc<dyn Engine>),
    Decision(Arc<dyn DecisionEngine>),
    Transcription(Arc<dyn AudioEngine>),
}

struct TrackedSlot {
    entry: ModelEntry,
    runtime: SleepingSlot,
    wake_count: AtomicUsize,
}

struct SleepingThreeKindRouter {
    slots: BTreeMap<String, Arc<TrackedSlot>>,
}

impl SleepingThreeKindRouter {
    fn new(gen: Arc<dyn Engine>, dec: Arc<dyn DecisionEngine>, asr: Arc<dyn AudioEngine>) -> Self {
        let mut slots = BTreeMap::new();
        slots.insert(
            GEN_MODEL.to_string(),
            Arc::new(TrackedSlot {
                entry: ModelEntry::generation(
                    GEN_MODEL,
                    1_729_555_200,
                    Limits::default(),
                    OutputFormat::QwenXml,
                ),
                runtime: SleepingSlot::Generation(gen),
                wake_count: AtomicUsize::new(0),
            }),
        );
        slots.insert(
            DEC_MODEL.to_string(),
            Arc::new(TrackedSlot {
                entry: ModelEntry::decision(DEC_MODEL, 1_729_555_200, Limits::default()),
                runtime: SleepingSlot::Decision(dec),
                wake_count: AtomicUsize::new(0),
            }),
        );
        slots.insert(
            ASR_MODEL.to_string(),
            Arc::new(TrackedSlot {
                entry: ModelEntry::transcription(ASR_MODEL, 1_729_555_200, Limits::default()),
                runtime: SleepingSlot::Transcription(asr),
                wake_count: AtomicUsize::new(0),
            }),
        );
        Self { slots }
    }

    fn with_unverified_audio(id: &str, asr: Arc<dyn AudioEngine>) -> Self {
        let mut slots = BTreeMap::new();
        slots.insert(
            id.to_string(),
            Arc::new(TrackedSlot {
                entry: ModelEntry::generation(
                    id,
                    1_729_555_200,
                    Limits::default(),
                    OutputFormat::QwenXml,
                )
                .with_kind_verified(false),
                runtime: SleepingSlot::Transcription(asr),
                wake_count: AtomicUsize::new(0),
            }),
        );
        Self { slots }
    }

    fn wake_count(&self, id: &str) -> usize {
        self.slots
            .get(id)
            .map(|slot| slot.wake_count.load(Ordering::SeqCst))
            .unwrap_or(0)
    }
}

impl ModelRouter for SleepingThreeKindRouter {
    fn list_models(&self) -> Vec<ModelEntry> {
        self.slots.values().map(|slot| slot.entry.clone()).collect()
    }

    fn lookup_model(&self, model_id: &str) -> Option<ModelEntry> {
        self.slots.get(model_id).map(|slot| slot.entry.clone())
    }

    fn acquire_model(
        &self,
        model_id: &str,
        _estimate: RequestTokenEstimate,
        _cancel: CancelToken,
    ) -> Result<ResolvedModel, ResolveModelError> {
        let Some(slot) = self.slots.get(model_id) else {
            return Err(ResolveModelError::NotFound(model_id.to_string()));
        };
        slot.wake_count.fetch_add(1, Ordering::SeqCst);
        let resolved = match &slot.runtime {
            SleepingSlot::Generation(engine) => ResolvedModel::generation(
                &slot.entry.id,
                slot.entry.created,
                Arc::clone(engine),
                slot.entry.limits,
                slot.entry.output_format,
                None,
            ),
            SleepingSlot::Decision(engine) => ResolvedModel::decision(
                &slot.entry.id,
                slot.entry.created,
                Arc::clone(engine),
                slot.entry.limits,
                None,
            ),
            SleepingSlot::Transcription(engine) => ResolvedModel::transcription(
                &slot.entry.id,
                slot.entry.created,
                Arc::clone(engine),
                slot.entry.limits,
                None,
            ),
        };
        Ok(resolved)
    }
}

async fn send_request(app: axum::Router, req: Request<Body>) -> (StatusCode, String, Vec<u8>) {
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let content_type = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .unwrap()
        .to_bytes()
        .to_vec();
    (status, content_type, bytes)
}

async fn send_multipart(
    app: axum::Router,
    path: &str,
    parts: &[MultipartPart<'_>],
) -> (StatusCode, String, Vec<u8>) {
    let body = build_multipart(parts);
    let len = body.len();
    let req = Request::builder()
        .method(Method::POST)
        .uri(path)
        .header(header::CONTENT_TYPE, multipart_content_type())
        .header(header::CONTENT_LENGTH, len)
        .body(Body::from(body))
        .unwrap();
    send_request(app, req).await
}

fn audio_app() -> (axum::Router, Arc<StubAudioEngine>) {
    let engine = Arc::new(StubAudioEngine::new());
    let shared = Arc::new(Shared::new_audio(
        Arc::clone(&engine) as Arc<dyn AudioEngine>,
        ASR_MODEL.to_string(),
        Limits::default(),
    ));
    (api::router(shared), engine)
}

#[tokio::test]
async fn transcription_accepts_file_before_model_and_returns_json() {
    let (app, engine) = audio_app();
    let (status, content_type, bytes) = send_multipart(
        app,
        "/v1/audio/transcriptions",
        &[
            MultipartPart::File {
                name: "file",
                filename: "clip.wav",
                content_type: "audio/wav",
                bytes: b"RIFFfakewav",
            },
            MultipartPart::Text {
                name: "model",
                value: ASR_MODEL,
            },
            MultipartPart::Text {
                name: "prompt",
                value: "",
            },
            MultipartPart::Text {
                name: "stream",
                value: "false",
            },
            MultipartPart::Text {
                name: "transcript_mode",
                value: "clean",
            },
            MultipartPart::Text {
                name: "timestamp_resolution",
                value: "80ms",
            },
            MultipartPart::Text {
                name: "temperature",
                value: "0.25",
            },
        ],
    )
    .await;

    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, "application/json");
    let json: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(json, json!({ "text": "Hello world" }));

    let captured = engine.last_transcribe();
    assert_eq!(captured.audio, b"RIFFfakewav");
    assert_eq!(captured.filename.as_deref(), Some("clip.wav"));
    assert_eq!(captured.content_type.as_deref(), Some("audio/wav"));
    assert_eq!(captured.language, None);
    assert_eq!(captured.transcript_mode, TranscriptMode::Clean);
    assert_eq!(captured.timestamp_resolution, TimestampResolution::Ms80);
    assert_eq!(captured.temperature, 0.25);
    assert!(captured.timestamp_granularities.is_empty());
}

#[tokio::test]
async fn default_audio_limit_reports_100mib_and_allows_2mib_upload_while_chat_rejects_at_1mib() {
    let asr = Arc::new(StubAudioEngine::new());
    let router = Arc::new(SleepingThreeKindRouter::new(
        Arc::new(StubGenEngine),
        Arc::new(StubDecisionEngine),
        Arc::clone(&asr) as Arc<dyn AudioEngine>,
    ));
    let shared = Arc::new(Shared::with_router(
        router,
        Limits::default().max_body_bytes,
    ));
    let app = api::router(shared);

    // 1) Over 100 MiB Content-Length on audio endpoint -> 413 naming 100 MiB.
    let over_limit = DEFAULT_AUDIO_MAX_BODY_BYTES + 1;
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/audio/transcriptions")
        .header(header::CONTENT_TYPE, multipart_content_type())
        .header(header::CONTENT_LENGTH, over_limit)
        .body(Body::empty())
        .unwrap();
    let (status, _, bytes) = send_request(app.clone(), req).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    let err: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(err["error"]["code"], "request_too_large");
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains(&DEFAULT_AUDIO_MAX_BODY_BYTES.to_string()),
        "expected audio limit in error: {err}"
    );

    // 2) 2 MiB audio upload succeeds (> 1 MiB JSON default).
    let two_mib = vec![0xABu8; 2 * 1024 * 1024];
    let (status, _, bytes) = send_multipart(
        app.clone(),
        "/v1/audio/transcriptions",
        &[
            MultipartPart::File {
                name: "file",
                filename: "big.wav",
                content_type: "audio/wav",
                bytes: &two_mib,
            },
            MultipartPart::Text {
                name: "model",
                value: ASR_MODEL,
            },
        ],
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "body: {}",
        String::from_utf8_lossy(&bytes)
    );
    assert_eq!(asr.last_transcribe().audio.len(), two_mib.len());

    // 3) 2 MiB JSON request on /v1/chat/completions still gets 413 at 1 MiB.
    let huge_json = format!(
        r#"{{"model":"{GEN_MODEL}","messages":[{{"role":"user","content":"{}"}}]}}"#,
        "a".repeat(2 * 1024 * 1024)
    );
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_LENGTH, huge_json.len())
        .body(Body::from(huge_json))
        .unwrap();
    let (status, _, bytes) = send_request(app, req).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    let err: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(err["error"]["code"], "request_too_large");
    assert!(err["error"]["message"]
        .as_str()
        .unwrap()
        .contains(&(1024 * 1024).to_string()));
}

#[tokio::test]
async fn custom_smaller_audio_limit_rejects_with_and_without_content_length() {
    let custom_limit = 2048;
    let engine = Arc::new(StubAudioEngine::new());
    let shared = Arc::new(
        Shared::new_audio(
            Arc::clone(&engine) as Arc<dyn AudioEngine>,
            ASR_MODEL.to_string(),
            Limits::default(),
        )
        .with_max_audio_body_bytes(custom_limit),
    );
    let app = api::router(shared);

    let payload = vec![0x11u8; custom_limit + 512];
    let body = build_multipart(&[
        MultipartPart::File {
            name: "file",
            filename: "clip.wav",
            content_type: "audio/wav",
            bytes: &payload,
        },
        MultipartPart::Text {
            name: "model",
            value: ASR_MODEL,
        },
    ]);

    // With Content-Length header.
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/audio/transcriptions")
        .header(header::CONTENT_TYPE, multipart_content_type())
        .header(header::CONTENT_LENGTH, body.len())
        .body(Body::from(body.clone()))
        .unwrap();
    let (status, _, bytes) = send_request(app.clone(), req).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    let err: Value = serde_json::from_slice(&bytes).unwrap();
    assert!(err["error"]["message"]
        .as_str()
        .unwrap()
        .contains(&custom_limit.to_string()));

    // Without Content-Length header (streaming limit via DefaultBodyLimit / MultipartError::status()).
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/audio/transcriptions")
        .header(header::CONTENT_TYPE, multipart_content_type())
        .body(Body::from(body))
        .unwrap();
    let (status, _, bytes) = send_request(app, req).await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    let err: Value = serde_json::from_slice(&bytes).unwrap();
    assert!(err["error"]["message"]
        .as_str()
        .unwrap()
        .contains(&custom_limit.to_string()));
}

#[tokio::test]
async fn verbose_json_granularities_auto_language_and_subtitle_formats() {
    let (app, engine) = audio_app();

    // verbose_json auto-detect emits "language": "unknown" and honors bracketed granularities.
    let (status, content_type, bytes) = send_multipart(
        app.clone(),
        "/v1/audio/transcriptions",
        &[
            MultipartPart::Text {
                name: "model",
                value: ASR_MODEL,
            },
            MultipartPart::File {
                name: "file",
                filename: "clip.wav",
                content_type: "audio/wav",
                bytes: b"audio",
            },
            MultipartPart::Text {
                name: "language",
                value: "auto",
            },
            MultipartPart::Text {
                name: "response_format",
                value: "verbose_json",
            },
            MultipartPart::Text {
                name: "timestamp_granularities[]",
                value: "word",
            },
            MultipartPart::Text {
                name: "timestamp_granularities",
                value: "segment",
            },
        ],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, "application/json");
    let json: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(json["task"], "transcribe");
    assert_eq!(json["language"], "unknown");
    assert_eq!(json["duration"], 2.34);
    assert_eq!(json["words"].as_array().unwrap().len(), 2);
    assert_eq!(json["segments"].as_array().unwrap().len(), 1);
    assert_eq!(
        engine.last_transcribe().timestamp_granularities,
        vec![TimestampGranularity::Word, TimestampGranularity::Segment]
    );

    // Non-verbose_json with timestamp_granularities -> 400.
    let (status, _, _) = send_multipart(
        app.clone(),
        "/v1/audio/transcriptions",
        &[
            MultipartPart::File {
                name: "file",
                filename: "clip.wav",
                content_type: "audio/wav",
                bytes: b"audio",
            },
            MultipartPart::Text {
                name: "model",
                value: ASR_MODEL,
            },
            MultipartPart::Text {
                name: "response_format",
                value: "json",
            },
            MultipartPart::Text {
                name: "timestamp_granularities[]",
                value: "word",
            },
        ],
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // text format.
    let (status, content_type, bytes) = send_multipart(
        app.clone(),
        "/v1/audio/transcriptions",
        &[
            MultipartPart::Text {
                name: "model",
                value: ASR_MODEL,
            },
            MultipartPart::File {
                name: "file",
                filename: "clip.wav",
                content_type: "audio/wav",
                bytes: b"audio",
            },
            MultipartPart::Text {
                name: "response_format",
                value: "text",
            },
        ],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, "text/plain; charset=utf-8");
    assert_eq!(String::from_utf8(bytes).unwrap(), "Hello world");

    // srt format (comma millisecond separator).
    let (status, content_type, bytes) = send_multipart(
        app.clone(),
        "/v1/audio/transcriptions",
        &[
            MultipartPart::Text {
                name: "model",
                value: ASR_MODEL,
            },
            MultipartPart::File {
                name: "file",
                filename: "clip.wav",
                content_type: "audio/wav",
                bytes: b"audio",
            },
            MultipartPart::Text {
                name: "response_format",
                value: "srt",
            },
        ],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, "text/plain; charset=utf-8");
    assert_eq!(
        String::from_utf8(bytes).unwrap(),
        "1\n00:00:00,100 --> 00:00:01,250\nHello world\n"
    );

    // vtt format (dot millisecond separator).
    let (status, content_type, bytes) = send_multipart(
        app,
        "/v1/audio/transcriptions",
        &[
            MultipartPart::Text {
                name: "model",
                value: ASR_MODEL,
            },
            MultipartPart::File {
                name: "file",
                filename: "clip.wav",
                content_type: "audio/wav",
                bytes: b"audio",
            },
            MultipartPart::Text {
                name: "response_format",
                value: "vtt",
            },
        ],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, "text/vtt; charset=utf-8");
    assert_eq!(
        String::from_utf8(bytes).unwrap(),
        "WEBVTT\n\n00:00:00.100 --> 00:00:01.250\nHello world\n"
    );
}

#[tokio::test]
async fn validation_rejects_invalid_fields_and_non_multipart() {
    let (app, _engine) = audio_app();

    let bad_cases = [
        ("prompt", "translate to english"),
        ("stream", "true"),
        ("stream", "maybe"),
        ("language", "tlh"),
        ("temperature", "-0.1"),
        ("temperature", "1.1"),
        ("temperature", "NaN"),
        ("transcript_mode", "polished"),
        ("timestamp_resolution", "40ms"),
        ("response_format", "xml"),
    ];
    for (field, value) in bad_cases {
        let (status, _, bytes) = send_multipart(
            app.clone(),
            "/v1/audio/transcriptions",
            &[
                MultipartPart::File {
                    name: "file",
                    filename: "clip.wav",
                    content_type: "audio/wav",
                    bytes: b"audio",
                },
                MultipartPart::Text {
                    name: "model",
                    value: ASR_MODEL,
                },
                MultipartPart::Text { name: field, value },
            ],
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "field={field} value={value} body={}",
            String::from_utf8_lossy(&bytes)
        );
    }

    // Oversized text field (> 64 KiB).
    let oversized_lang = "a".repeat(server::audio::MAX_AUDIO_TEXT_FIELD_BYTES + 1);
    let (status, _, _) = send_multipart(
        app.clone(),
        "/v1/audio/transcriptions",
        &[
            MultipartPart::File {
                name: "file",
                filename: "clip.wav",
                content_type: "audio/wav",
                bytes: b"audio",
            },
            MultipartPart::Text {
                name: "model",
                value: ASR_MODEL,
            },
            MultipartPart::Text {
                name: "language",
                value: &oversized_lang,
            },
        ],
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Empty JSON array timestamp_granularities="[]" -> 400.
    let (status, _, _) = send_multipart(
        app.clone(),
        "/v1/audio/transcriptions",
        &[
            MultipartPart::File {
                name: "file",
                filename: "clip.wav",
                content_type: "audio/wav",
                bytes: b"audio",
            },
            MultipartPart::Text {
                name: "model",
                value: ASR_MODEL,
            },
            MultipartPart::Text {
                name: "response_format",
                value: "verbose_json",
            },
            MultipartPart::Text {
                name: "timestamp_granularities",
                value: "[]",
            },
        ],
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Empty file -> 400.
    let (status, _, _) = send_multipart(
        app.clone(),
        "/v1/audio/transcriptions",
        &[
            MultipartPart::File {
                name: "file",
                filename: "empty.wav",
                content_type: "audio/wav",
                bytes: b"",
            },
            MultipartPart::Text {
                name: "model",
                value: ASR_MODEL,
            },
        ],
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Duplicate file and duplicate model fields -> 400.
    let (status, _, _) = send_multipart(
        app.clone(),
        "/v1/audio/transcriptions",
        &[
            MultipartPart::File {
                name: "file",
                filename: "a.wav",
                content_type: "audio/wav",
                bytes: b"audio1",
            },
            MultipartPart::File {
                name: "file",
                filename: "b.wav",
                content_type: "audio/wav",
                bytes: b"audio2",
            },
            MultipartPart::Text {
                name: "model",
                value: ASR_MODEL,
            },
        ],
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let (status, _, _) = send_multipart(
        app.clone(),
        "/v1/audio/transcriptions",
        &[
            MultipartPart::File {
                name: "file",
                filename: "a.wav",
                content_type: "audio/wav",
                bytes: b"audio",
            },
            MultipartPart::Text {
                name: "model",
                value: ASR_MODEL,
            },
            MultipartPart::Text {
                name: "model",
                value: ASR_MODEL,
            },
        ],
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Whitespace-only prompt accepted as no-op.
    let (status, _, _) = send_multipart(
        app.clone(),
        "/v1/audio/transcriptions",
        &[
            MultipartPart::File {
                name: "file",
                filename: "clip.wav",
                content_type: "audio/wav",
                bytes: b"audio",
            },
            MultipartPart::Text {
                name: "model",
                value: ASR_MODEL,
            },
            MultipartPart::Text {
                name: "prompt",
                value: "   \t\n  ",
            },
        ],
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // Non-multipart Content-Type -> 415.
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/audio/transcriptions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from("{}"))
        .unwrap();
    let (status, _, _) = send_request(app.clone(), req).await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);

    // Wrong HTTP method -> 405 with Allow: POST.
    let req = Request::builder()
        .method(Method::GET)
        .uri("/v1/audio/transcriptions")
        .body(Body::empty())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(resp.headers().get(header::ALLOW).unwrap(), "POST");
}

#[tokio::test]
async fn alignments_returns_words_alignment_error_and_requires_text() {
    let (app, engine) = audio_app();

    // Missing text -> 400.
    let (status, _, _) = send_multipart(
        app.clone(),
        "/v1/audio/alignments",
        &[
            MultipartPart::File {
                name: "file",
                filename: "clip.wav",
                content_type: "audio/wav",
                bytes: b"audio",
            },
            MultipartPart::Text {
                name: "model",
                value: ASR_MODEL,
            },
        ],
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    // Success with alignment_error: null.
    let (status, content_type, bytes) = send_multipart(
        app.clone(),
        "/v1/audio/alignments",
        &[
            MultipartPart::File {
                name: "file",
                filename: "clip.wav",
                content_type: "audio/wav",
                bytes: b"audio",
            },
            MultipartPart::Text {
                name: "text",
                value: "hello world",
            },
            MultipartPart::Text {
                name: "language",
                value: "EN",
            },
            MultipartPart::Text {
                name: "model",
                value: ASR_MODEL,
            },
        ],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, "application/json");
    let json: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(json["words"].as_array().unwrap().len(), 2);
    assert_eq!(json["unaligned_words"], json!(["uh"]));
    assert!(json.get("alignment_error").unwrap().is_null());
    assert_eq!(json["duration"], 1.5);
    assert_eq!(engine.last_align().language.as_deref(), Some("en"));

    // CJK/UTF-8 alignment text round-trips cleanly.
    let (status, _, bytes) = send_multipart(
        app.clone(),
        "/v1/audio/alignments",
        &[
            MultipartPart::File {
                name: "file",
                filename: "zh.wav",
                content_type: "audio/wav",
                bytes: b"audio",
            },
            MultipartPart::Text {
                name: "text",
                value: "你好 世界",
            },
            MultipartPart::Text {
                name: "language",
                value: "zh",
            },
            MultipartPart::Text {
                name: "model",
                value: ASR_MODEL,
            },
        ],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let json: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(json["words"][0]["word"], "你好");
    assert_eq!(json["words"][1]["word"], "世界");
    assert_eq!(engine.last_align().text, "你好 世界");

    // Fallback with non-null alignment_error.
    engine.set_alignment_error(Some("10ms boundary head unavailable; fell back to 80ms"));
    let (status, _, bytes) = send_multipart(
        app,
        "/v1/audio/alignments",
        &[
            MultipartPart::File {
                name: "file",
                filename: "clip.wav",
                content_type: "audio/wav",
                bytes: b"audio",
            },
            MultipartPart::Text {
                name: "text",
                value: "hello",
            },
            MultipartPart::Text {
                name: "model",
                value: ASR_MODEL,
            },
        ],
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let json: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        json["alignment_error"],
        "10ms boundary head unavailable; fell back to 80ms"
    );
}

#[tokio::test]
async fn audio_engine_errors_map_to_expected_http_statuses() {
    let (app, engine) = audio_app();
    let cases = [
        (EngineErrorKind::InvalidRequest, StatusCode::BAD_REQUEST),
        (
            EngineErrorKind::PayloadTooLarge,
            StatusCode::PAYLOAD_TOO_LARGE,
        ),
        (
            EngineErrorKind::UnsupportedMediaType,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
        ),
        (EngineErrorKind::Device, StatusCode::INTERNAL_SERVER_ERROR),
        (EngineErrorKind::Overloaded, StatusCode::SERVICE_UNAVAILABLE),
    ];
    for (kind, expected_status) in cases {
        let expected_msg = format!("boom {kind:?}");
        engine.fail_next(EngineError {
            kind,
            message: expected_msg.clone(),
        });
        let (status, _, bytes) = send_multipart(
            app.clone(),
            "/v1/audio/transcriptions",
            &[
                MultipartPart::File {
                    name: "file",
                    filename: "clip.wav",
                    content_type: "audio/wav",
                    bytes: b"audio",
                },
                MultipartPart::Text {
                    name: "model",
                    value: ASR_MODEL,
                },
            ],
        )
        .await;
        assert_eq!(
            status,
            expected_status,
            "kind={kind:?} body={}",
            String::from_utf8_lossy(&bytes)
        );
        if kind == EngineErrorKind::PayloadTooLarge {
            let err: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(err["error"]["code"], "request_too_large");
            assert_eq!(
                err["error"]["message"], expected_msg,
                "outer middleware must not clobber engine JSON 413 message"
            );
        }
    }
}

#[tokio::test]
async fn all_six_cross_endpoint_kind_mismatches_return_400_without_waking() {
    let router = Arc::new(SleepingThreeKindRouter::new(
        Arc::new(StubGenEngine),
        Arc::new(StubDecisionEngine),
        Arc::new(StubAudioEngine::new()),
    ));
    let shared = Arc::new(Shared::with_router(
        Arc::clone(&router) as Arc<dyn ModelRouter>,
        Limits::default().max_body_bytes,
    ));
    let app = api::router(shared);

    // /v1/models advertises transcription kind & capabilities.
    let req = Request::builder()
        .method(Method::GET)
        .uri("/v1/models")
        .body(Body::empty())
        .unwrap();
    let (status, _, bytes) = send_request(app.clone(), req).await;
    assert_eq!(status, StatusCode::OK);
    let models_json: Value = serde_json::from_slice(&bytes).unwrap();
    let asr_entry = models_json["data"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["id"] == ASR_MODEL)
        .unwrap();
    assert_eq!(asr_entry["kind"], "transcription");
    assert_eq!(
        asr_entry["capabilities"],
        json!(["audio_transcriptions", "audio_alignments"])
    );

    // Pair 1 & 2: Decision and Transcription rejected on Generation endpoints.
    for wrong_model in [DEC_MODEL, ASR_MODEL] {
        for (path, payload) in [
            (
                "/v1/chat/completions",
                json!({"model": wrong_model, "messages": [{"role": "user", "content": "hi"}]}),
            ),
            (
                "/v1/messages",
                json!({"model": wrong_model, "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]}),
            ),
            (
                "/v1/messages/count_tokens",
                json!({"model": wrong_model, "messages": [{"role": "user", "content": "hi"}]}),
            ),
            (
                "/v1/responses",
                json!({"model": wrong_model, "input": "hi"}),
            ),
        ] {
            let req = Request::builder()
                .method(Method::POST)
                .uri(path)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap();
            let (status, _, bytes) = send_request(app.clone(), req).await;
            assert_eq!(
                status,
                StatusCode::BAD_REQUEST,
                "model={wrong_model} path={path} body={}",
                String::from_utf8_lossy(&bytes)
            );
        }
    }

    // Pair 3 & 4: Generation and Transcription rejected on Decision endpoint.
    for wrong_model in [GEN_MODEL, ASR_MODEL] {
        let payload = json!({
            "model": wrong_model,
            "state": "hello",
            "questions": {"ok": {"type": "noul"}}
        });
        let req = Request::builder()
            .method(Method::POST)
            .uri("/v1/systemone")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(payload.to_string()))
            .unwrap();
        let (status, _, bytes) = send_request(app.clone(), req).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "model={wrong_model} /v1/systemone body={}",
            String::from_utf8_lossy(&bytes)
        );
    }

    // Pair 5 & 6: Generation and Decision rejected on Transcription endpoints.
    for wrong_model in [GEN_MODEL, DEC_MODEL] {
        let (status, _, bytes) = send_multipart(
            app.clone(),
            "/v1/audio/transcriptions",
            &[
                MultipartPart::File {
                    name: "file",
                    filename: "clip.wav",
                    content_type: "audio/wav",
                    bytes: b"audio",
                },
                MultipartPart::Text {
                    name: "model",
                    value: wrong_model,
                },
            ],
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "model={wrong_model} transcriptions body={}",
            String::from_utf8_lossy(&bytes)
        );

        let (status, _, bytes) = send_multipart(
            app.clone(),
            "/v1/audio/alignments",
            &[
                MultipartPart::File {
                    name: "file",
                    filename: "clip.wav",
                    content_type: "audio/wav",
                    bytes: b"audio",
                },
                MultipartPart::Text {
                    name: "text",
                    value: "hello",
                },
                MultipartPart::Text {
                    name: "model",
                    value: wrong_model,
                },
            ],
        )
        .await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "model={wrong_model} alignments body={}",
            String::from_utf8_lossy(&bytes)
        );
    }

    assert_eq!(router.wake_count(GEN_MODEL), 0);
    assert_eq!(router.wake_count(DEC_MODEL), 0);
    assert_eq!(router.wake_count(ASR_MODEL), 0);
}

#[tokio::test]
async fn unverified_model_waking_as_transcription_reports_actual_kind_on_chat() {
    let router = Arc::new(SleepingThreeKindRouter::with_unverified_audio(
        "uncached-asr",
        Arc::new(StubAudioEngine::new()),
    ));
    let shared = Arc::new(Shared::with_router(
        Arc::clone(&router) as Arc<dyn ModelRouter>,
        Limits::default().max_body_bytes,
    ));
    let app = api::router(shared);

    let payload = json!({
        "model": "uncached-asr",
        "messages": [{"role": "user", "content": "hi"}]
    });
    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(payload.to_string()))
        .unwrap();
    let (status, _, bytes) = send_request(app, req).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let err: Value = serde_json::from_slice(&bytes).unwrap();
    let msg = err["error"]["message"].as_str().unwrap();
    assert!(
        msg.contains("transcription"),
        "expected true kind 'transcription' in error: {msg}"
    );
    assert_eq!(router.wake_count("uncached-asr"), 1);
}

#[test]
fn model_kind_transcription_serde_and_metadata() {
    assert_eq!(
        serde_json::to_string(&ModelKind::Transcription).unwrap(),
        r#""transcription""#
    );
    assert_eq!(
        serde_json::from_str::<ModelKind>(r#""transcription""#).unwrap(),
        ModelKind::Transcription
    );
    assert_eq!(ModelKind::Transcription.as_str(), "transcription");
    assert_eq!(
        ModelKind::Transcription.capabilities(),
        &["audio_transcriptions", "audio_alignments"]
    );
}
