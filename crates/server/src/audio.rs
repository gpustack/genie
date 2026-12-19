//! OpenAI-compatible audio transcription and forced-alignment HTTP protocol
//! (`POST /v1/audio/transcriptions` and `POST /v1/audio/alignments`).
//!
//! Multipart parsing is streaming and field-order-independent so uploads with
//! `file` preceding `model` work identically to uploads with `model` first.
//! Text fields and audio bytes are bounded while streaming before any model
//! wake occurs.

use axum::extract::multipart::{Field, Multipart, MultipartError, MultipartRejection};
use axum::http::{header, HeaderMap, StatusCode};
use serde_json::{json, Map, Value};

use crate::engine::{
    AudioAlignmentRequest, AudioAlignmentResponse, AudioSegment, AudioTranscriptionRequest,
    AudioTranscriptionResponse, AudioWord, EngineError, EngineErrorKind, TimestampGranularity,
    TimestampResolution, TranscriptMode,
};
use crate::error::ApiError;

/// Default maximum request body size for `/v1/audio/*` multipart uploads (100 MiB).
pub const DEFAULT_AUDIO_MAX_BODY_BYTES: usize = 100 * 1024 * 1024;

/// Maximum byte size for short multipart metadata fields (`model`, `language`,
/// `response_format`, `timestamp_granularities`, `temperature`, `prompt`,
/// `stream`, `transcript_mode`, `timestamp_resolution`).
pub const MAX_AUDIO_TEXT_FIELD_BYTES: usize = 64 * 1024;

/// Maximum byte size for the `text` transcript field on `POST /v1/audio/alignments`.
pub const MAX_AUDIO_ALIGN_TEXT_BYTES: usize = 1024 * 1024;

/// Supported ISO-639-1 language codes (lowercase, sorted).
pub const SUPPORTED_LANGUAGES: &[&str] = &[
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// Supported output formats for `POST /v1/audio/transcriptions`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum AudioResponseFormat {
    #[default]
    Json,
    Text,
    VerboseJson,
    Srt,
    Vtt,
}

impl AudioResponseFormat {
    /// Exact HTTP `Content-Type` header value for this format.
    pub const fn content_type(self) -> &'static str {
        match self {
            Self::Json | Self::VerboseJson => "application/json",
            Self::Text | Self::Srt => "text/plain; charset=utf-8",
            Self::Vtt => "text/vtt; charset=utf-8",
        }
    }

    fn parse(raw: &str) -> Result<Self, ApiError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "json" => Ok(Self::Json),
            "text" => Ok(Self::Text),
            "verbose_json" => Ok(Self::VerboseJson),
            "srt" => Ok(Self::Srt),
            "vtt" => Ok(Self::Vtt),
            _ => Err(ApiError::invalid_value(
                "response_format",
                format!(
                    "Unsupported response_format '{raw}'; expected one of: json, text, verbose_json, srt, vtt"
                ),
            )),
        }
    }
}

/// Parsed and validated `POST /v1/audio/transcriptions` form.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedTranscription {
    pub request: AudioTranscriptionRequest,
    pub response_format: AudioResponseFormat,
    /// Granularities requested by the client (or defaulted to `[Segment]` for `verbose_json`).
    pub verbose_granularities: Vec<TimestampGranularity>,
}

/// Parsed and validated `POST /v1/audio/alignments` form.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedAlignment {
    pub request: AudioAlignmentRequest,
}

/// Validate that `Content-Type` is `multipart/form-data` before invoking the
/// Axum multipart extractor (which otherwise collapses non-multipart types into
/// a `400` missing-boundary rejection).
pub fn validate_multipart_content_type(headers: &HeaderMap) -> Result<(), ApiError> {
    let Some(raw) = headers.get(header::CONTENT_TYPE) else {
        return Err(ApiError::unsupported_media_type(
            "Missing Content-Type header; expected multipart/form-data",
        ));
    };
    let Ok(text) = raw.to_str() else {
        return Err(ApiError::unsupported_media_type(
            "Unsupported Content-Type header; expected multipart/form-data",
        ));
    };
    let media_type = text
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if media_type == "multipart/form-data" {
        Ok(())
    } else {
        Err(ApiError::unsupported_media_type(format!(
            "Unsupported Content-Type '{media_type}'; expected multipart/form-data"
        )))
    }
}

/// Convert an extractor-level [`MultipartRejection`] into an OpenAI-style [`ApiError`].
pub fn multipart_rejection_to_api_error(
    rejection: MultipartRejection,
    max_audio_bytes: usize,
) -> ApiError {
    let status = rejection.status();
    let detail = rejection.body_text();
    map_multipart_status(status, detail, max_audio_bytes)
}

/// Convert a streaming [`MultipartError`] into an OpenAI-style [`ApiError`].
pub fn multipart_error_to_api_error(error: MultipartError, max_audio_bytes: usize) -> ApiError {
    let status = error.status();
    let detail = error.body_text();
    map_multipart_status(status, detail, max_audio_bytes)
}

fn map_multipart_status(status: StatusCode, detail: String, max_audio_bytes: usize) -> ApiError {
    match status {
        StatusCode::PAYLOAD_TOO_LARGE => ApiError::body_too_large(max_audio_bytes),
        StatusCode::UNSUPPORTED_MEDIA_TYPE => ApiError::unsupported_media_type(detail),
        _ => ApiError::malformed(format!("Invalid multipart form data: {detail}")),
    }
}

/// Convert an [`AudioEngine`](crate::engine::AudioEngine) error into an OpenAI-style [`ApiError`].
pub fn failure_to_api_error(error: EngineError, shutting_down: bool) -> ApiError {
    if shutting_down && matches!(error.kind, EngineErrorKind::Cancelled) {
        return ApiError::shutting_down();
    }
    match error.kind {
        EngineErrorKind::InvalidRequest | EngineErrorKind::PromptTooLong => {
            ApiError::invalid_value("file", error.message)
        }
        EngineErrorKind::Unsupported => ApiError::unsupported_parameter("file", error.message),
        EngineErrorKind::PayloadTooLarge => ApiError::payload_too_large(error.message),
        EngineErrorKind::UnsupportedMediaType => ApiError::unsupported_media_type(error.message),
        EngineErrorKind::Overloaded => {
            if error.message.is_empty() {
                ApiError::overloaded()
            } else {
                ApiError::overloaded_with_detail(error.message)
            }
        }
        EngineErrorKind::Device
        | EngineErrorKind::Tokenizer
        | EngineErrorKind::NoCandidates
        | EngineErrorKind::Cancelled => {
            let detail = if error.message.is_empty() {
                "the audio engine failed".to_string()
            } else {
                error.message
            };
            ApiError::internal(detail)
        }
    }
}

/// Stream and validate a `POST /v1/audio/transcriptions` multipart body.
pub async fn parse_transcription_multipart(
    multipart: &mut Multipart,
    max_audio_bytes: usize,
) -> Result<ParsedTranscription, ApiError> {
    let mut audio: Option<(Vec<u8>, Option<String>, Option<String>)> = None;
    let mut model: Option<String> = None;
    let mut language_raw: Option<String> = None;
    let mut response_format_raw: Option<String> = None;
    let mut raw_granularities: Vec<String> = Vec::new();
    let mut saw_granularities = false;
    let mut temperature_raw: Option<String> = None;
    let mut prompt_raw: Option<String> = None;
    let mut stream_raw: Option<String> = None;
    let mut transcript_mode_raw: Option<String> = None;
    let mut timestamp_resolution_raw: Option<String> = None;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|err| multipart_error_to_api_error(err, max_audio_bytes))?
    {
        let Some(name) = field.name().map(str::to_string) else {
            continue;
        };
        match name.as_str() {
            "file" => {
                if audio.is_some() {
                    return Err(ApiError::invalid_value(
                        "file",
                        "Duplicate 'file' field in multipart form".to_string(),
                    ));
                }
                let filename = field.file_name().map(str::to_string);
                let content_type = field.content_type().map(str::to_string);
                let bytes =
                    read_field_bounded(field, max_audio_bytes, max_audio_bytes, None).await?;
                audio = Some((bytes, filename, content_type));
            }
            "model" => {
                set_unique_text_field(
                    &mut model,
                    field,
                    "model",
                    MAX_AUDIO_TEXT_FIELD_BYTES,
                    max_audio_bytes,
                )
                .await?;
            }
            "language" => {
                set_unique_text_field(
                    &mut language_raw,
                    field,
                    "language",
                    MAX_AUDIO_TEXT_FIELD_BYTES,
                    max_audio_bytes,
                )
                .await?;
            }
            "response_format" => {
                set_unique_text_field(
                    &mut response_format_raw,
                    field,
                    "response_format",
                    MAX_AUDIO_TEXT_FIELD_BYTES,
                    max_audio_bytes,
                )
                .await?;
            }
            "timestamp_granularities[]" | "timestamp_granularities" => {
                saw_granularities = true;
                let value =
                    read_text_field(field, &name, MAX_AUDIO_TEXT_FIELD_BYTES, max_audio_bytes)
                        .await?;
                raw_granularities.push(value);
            }
            "temperature" => {
                set_unique_text_field(
                    &mut temperature_raw,
                    field,
                    "temperature",
                    MAX_AUDIO_TEXT_FIELD_BYTES,
                    max_audio_bytes,
                )
                .await?;
            }
            "prompt" => {
                set_unique_text_field(
                    &mut prompt_raw,
                    field,
                    "prompt",
                    MAX_AUDIO_TEXT_FIELD_BYTES,
                    max_audio_bytes,
                )
                .await?;
            }
            "stream" => {
                set_unique_text_field(
                    &mut stream_raw,
                    field,
                    "stream",
                    MAX_AUDIO_TEXT_FIELD_BYTES,
                    max_audio_bytes,
                )
                .await?;
            }
            "transcript_mode" => {
                set_unique_text_field(
                    &mut transcript_mode_raw,
                    field,
                    "transcript_mode",
                    MAX_AUDIO_TEXT_FIELD_BYTES,
                    max_audio_bytes,
                )
                .await?;
            }
            "timestamp_resolution" => {
                set_unique_text_field(
                    &mut timestamp_resolution_raw,
                    field,
                    "timestamp_resolution",
                    MAX_AUDIO_TEXT_FIELD_BYTES,
                    max_audio_bytes,
                )
                .await?;
            }
            _ => {
                // Ignore unknown form fields for forward compatibility.
            }
        }
    }

    let (audio_bytes, filename, content_type) =
        audio.ok_or_else(|| ApiError::missing_parameter("file"))?;
    if audio_bytes.is_empty() {
        return Err(ApiError::invalid_value(
            "file",
            "The uploaded audio file must not be empty".to_string(),
        ));
    }

    let model = require_non_empty_model(model)?;
    let language = parse_language(language_raw.as_deref())?;
    let response_format = match response_format_raw.as_deref() {
        None => AudioResponseFormat::Json,
        Some(raw) => AudioResponseFormat::parse(raw)?,
    };
    let parsed_granularities = parse_timestamp_granularities(&raw_granularities)?;
    if saw_granularities && response_format != AudioResponseFormat::VerboseJson {
        return Err(ApiError::invalid_value(
            "timestamp_granularities",
            "timestamp_granularities requires response_format='verbose_json'".to_string(),
        ));
    }
    let temperature = parse_temperature(temperature_raw.as_deref())?;
    validate_prompt(prompt_raw.as_deref())?;
    validate_stream(stream_raw.as_deref())?;
    let transcript_mode = parse_transcript_mode(transcript_mode_raw.as_deref())?;
    let timestamp_resolution = parse_timestamp_resolution(timestamp_resolution_raw.as_deref())?;

    let (engine_granularities, verbose_granularities) = match response_format {
        AudioResponseFormat::Json | AudioResponseFormat::Text => (Vec::new(), Vec::new()),
        AudioResponseFormat::VerboseJson => {
            if parsed_granularities.is_empty() {
                let default_g = vec![TimestampGranularity::Segment];
                (default_g.clone(), default_g)
            } else {
                (parsed_granularities.clone(), parsed_granularities)
            }
        }
        AudioResponseFormat::Srt | AudioResponseFormat::Vtt => {
            (vec![TimestampGranularity::Segment], Vec::new())
        }
    };

    Ok(ParsedTranscription {
        request: AudioTranscriptionRequest {
            model,
            audio: audio_bytes,
            filename,
            content_type,
            language,
            transcript_mode,
            temperature,
            timestamp_granularities: engine_granularities,
            timestamp_resolution,
        },
        response_format,
        verbose_granularities,
    })
}

/// Stream and validate a `POST /v1/audio/alignments` multipart body.
pub async fn parse_alignment_multipart(
    multipart: &mut Multipart,
    max_audio_bytes: usize,
) -> Result<ParsedAlignment, ApiError> {
    let mut audio: Option<(Vec<u8>, Option<String>, Option<String>)> = None;
    let mut model: Option<String> = None;
    let mut text: Option<String> = None;
    let mut language_raw: Option<String> = None;
    let mut timestamp_resolution_raw: Option<String> = None;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|err| multipart_error_to_api_error(err, max_audio_bytes))?
    {
        let Some(name) = field.name().map(str::to_string) else {
            continue;
        };
        match name.as_str() {
            "file" => {
                if audio.is_some() {
                    return Err(ApiError::invalid_value(
                        "file",
                        "Duplicate 'file' field in multipart form".to_string(),
                    ));
                }
                let filename = field.file_name().map(str::to_string);
                let content_type = field.content_type().map(str::to_string);
                let bytes =
                    read_field_bounded(field, max_audio_bytes, max_audio_bytes, None).await?;
                audio = Some((bytes, filename, content_type));
            }
            "model" => {
                set_unique_text_field(
                    &mut model,
                    field,
                    "model",
                    MAX_AUDIO_TEXT_FIELD_BYTES,
                    max_audio_bytes,
                )
                .await?;
            }
            "text" => {
                set_unique_text_field(
                    &mut text,
                    field,
                    "text",
                    MAX_AUDIO_ALIGN_TEXT_BYTES,
                    max_audio_bytes,
                )
                .await?;
            }
            "language" => {
                set_unique_text_field(
                    &mut language_raw,
                    field,
                    "language",
                    MAX_AUDIO_TEXT_FIELD_BYTES,
                    max_audio_bytes,
                )
                .await?;
            }
            "timestamp_resolution" => {
                set_unique_text_field(
                    &mut timestamp_resolution_raw,
                    field,
                    "timestamp_resolution",
                    MAX_AUDIO_TEXT_FIELD_BYTES,
                    max_audio_bytes,
                )
                .await?;
            }
            _ => {
                // Ignore unknown form fields for forward compatibility.
            }
        }
    }

    let (audio_bytes, filename, content_type) =
        audio.ok_or_else(|| ApiError::missing_parameter("file"))?;
    if audio_bytes.is_empty() {
        return Err(ApiError::invalid_value(
            "file",
            "The uploaded audio file must not be empty".to_string(),
        ));
    }
    let model = require_non_empty_model(model)?;
    let text = text.ok_or_else(|| ApiError::missing_parameter("text"))?;
    if text.trim().is_empty() {
        return Err(ApiError::invalid_value(
            "text",
            "Parameter 'text' must not be empty".to_string(),
        ));
    }
    let language = parse_language(language_raw.as_deref())?;
    let timestamp_resolution = parse_timestamp_resolution(timestamp_resolution_raw.as_deref())?;

    Ok(ParsedAlignment {
        request: AudioAlignmentRequest {
            model,
            audio: audio_bytes,
            filename,
            content_type,
            text,
            language,
            timestamp_resolution,
        },
    })
}

async fn set_unique_text_field(
    slot: &mut Option<String>,
    field: Field<'_>,
    name: &'static str,
    max_field_bytes: usize,
    max_audio_bytes: usize,
) -> Result<(), ApiError> {
    if slot.is_some() {
        return Err(ApiError::invalid_value(
            name,
            format!("Duplicate '{name}' field in multipart form"),
        ));
    }
    let value = read_text_field(field, name, max_field_bytes, max_audio_bytes).await?;
    *slot = Some(value);
    Ok(())
}

async fn read_text_field(
    field: Field<'_>,
    name: &str,
    max_field_bytes: usize,
    max_audio_bytes: usize,
) -> Result<String, ApiError> {
    let bytes = read_field_bounded(field, max_field_bytes, max_audio_bytes, Some(name)).await?;
    String::from_utf8(bytes).map_err(|_| {
        ApiError::invalid_value(
            name.to_string(),
            format!("Field '{name}' must be valid UTF-8"),
        )
    })
}

async fn read_field_bounded(
    mut field: Field<'_>,
    max_field_bytes: usize,
    max_audio_bytes: usize,
    text_field_name: Option<&str>,
) -> Result<Vec<u8>, ApiError> {
    let mut buf = Vec::new();
    while let Some(chunk) = field
        .chunk()
        .await
        .map_err(|err| multipart_error_to_api_error(err, max_audio_bytes))?
    {
        if buf.len().saturating_add(chunk.len()) > max_field_bytes {
            return match text_field_name {
                Some(name) => Err(ApiError::invalid_value(
                    name.to_string(),
                    format!("Field '{name}' exceeds {max_field_bytes} bytes"),
                )),
                None => Err(ApiError::body_too_large(max_audio_bytes)),
            };
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(buf)
}

fn require_non_empty_model(model: Option<String>) -> Result<String, ApiError> {
    let model = model.ok_or_else(|| ApiError::missing_parameter("model"))?;
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return Err(ApiError::invalid_value(
            "model",
            "Parameter 'model' must not be empty".to_string(),
        ));
    }
    Ok(trimmed.to_string())
}

/// Parse optional ISO-639-1 language code.
///
/// Omitted, empty, or `"auto"` (case-insensitive) yields `Ok(None)`.
pub fn parse_language(raw: Option<&str>) -> Result<Option<String>, ApiError> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let normalized = raw.trim().to_ascii_lowercase();
    if normalized.is_empty() || normalized == "auto" {
        return Ok(None);
    }
    if SUPPORTED_LANGUAGES.contains(&normalized.as_str()) {
        Ok(Some(normalized))
    } else {
        Err(ApiError::invalid_value(
            "language",
            format!(
                "Unsupported language '{raw}'; expected one of: {} or 'auto'",
                SUPPORTED_LANGUAGES.join(", ")
            ),
        ))
    }
}

/// Parse `timestamp_granularities[]` / `timestamp_granularities` values.
///
/// Supports repeated fields, comma-separated lists, and JSON string arrays.
pub fn parse_timestamp_granularities(
    raw_values: &[String],
) -> Result<Vec<TimestampGranularity>, ApiError> {
    let mut out = Vec::new();
    for raw in raw_values {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(ApiError::invalid_value(
                "timestamp_granularities",
                "timestamp_granularities must not be empty".to_string(),
            ));
        }
        if trimmed.starts_with('[') {
            let items: Vec<String> = serde_json::from_str(trimmed).map_err(|_| {
                ApiError::invalid_value(
                    "timestamp_granularities",
                    format!("Invalid timestamp_granularities JSON array '{raw}'"),
                )
            })?;
            if items.is_empty() {
                return Err(ApiError::invalid_value(
                    "timestamp_granularities",
                    "timestamp_granularities must not be empty".to_string(),
                ));
            }
            for item in items {
                push_granularity(&mut out, &item)?;
            }
        } else {
            for item in trimmed.split(',') {
                push_granularity(&mut out, item)?;
            }
        }
    }
    Ok(out)
}

fn push_granularity(out: &mut Vec<TimestampGranularity>, raw: &str) -> Result<(), ApiError> {
    let parsed = match raw.trim().to_ascii_lowercase().as_str() {
        "word" => TimestampGranularity::Word,
        "segment" => TimestampGranularity::Segment,
        _ => {
            return Err(ApiError::invalid_value(
                "timestamp_granularities",
                format!("Unsupported timestamp granularity '{raw}'; expected 'word' or 'segment'"),
            ));
        }
    };
    if !out.contains(&parsed) {
        out.push(parsed);
    }
    Ok(())
}

/// Parse optional transcription temperature (defaults to `0.0`, range `[0.0, 1.0]`).
pub fn parse_temperature(raw: Option<&str>) -> Result<f64, ApiError> {
    let Some(raw) = raw else {
        return Ok(0.0);
    };
    let value: f64 = raw.trim().parse().map_err(|_| {
        ApiError::invalid_value(
            "temperature",
            format!("Invalid temperature '{raw}'; expected a number between 0.0 and 1.0"),
        )
    })?;
    if !value.is_finite() || !(0.0..=1.0).contains(&value) {
        return Err(ApiError::invalid_value(
            "temperature",
            format!("Invalid temperature '{raw}'; expected a finite number between 0.0 and 1.0"),
        ));
    }
    Ok(value)
}

fn validate_prompt(raw: Option<&str>) -> Result<(), ApiError> {
    let Some(raw) = raw else {
        return Ok(());
    };
    if raw.trim().is_empty() {
        Ok(())
    } else {
        Err(ApiError::unsupported_parameter(
            "prompt",
            "Non-empty 'prompt' is not supported for audio transcription".to_string(),
        ))
    }
}

fn validate_stream(raw: Option<&str>) -> Result<(), ApiError> {
    let Some(raw) = raw else {
        return Ok(());
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "false" => Ok(()),
        "true" => Err(ApiError::unsupported_parameter(
            "stream",
            "Streaming transcription ('stream=true') is not supported".to_string(),
        )),
        _ => Err(ApiError::invalid_value(
            "stream",
            format!("Invalid stream value '{raw}'; expected 'true' or 'false'"),
        )),
    }
}

/// Parse optional `transcript_mode` (`verbatim` default, or `clean`).
pub fn parse_transcript_mode(raw: Option<&str>) -> Result<TranscriptMode, ApiError> {
    let Some(raw) = raw else {
        return Ok(TranscriptMode::Verbatim);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "verbatim" => Ok(TranscriptMode::Verbatim),
        "clean" => Ok(TranscriptMode::Clean),
        _ => Err(ApiError::invalid_value(
            "transcript_mode",
            format!("Unsupported transcript_mode '{raw}'; expected 'verbatim' or 'clean'"),
        )),
    }
}

/// Parse optional `timestamp_resolution` (`10ms` default, or `80ms`).
pub fn parse_timestamp_resolution(raw: Option<&str>) -> Result<TimestampResolution, ApiError> {
    let Some(raw) = raw else {
        return Ok(TimestampResolution::Ms10);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "10ms" => Ok(TimestampResolution::Ms10),
        "80ms" => Ok(TimestampResolution::Ms80),
        _ => Err(ApiError::invalid_value(
            "timestamp_resolution",
            format!("Unsupported timestamp_resolution '{raw}'; expected '10ms' or '80ms'"),
        )),
    }
}

/// Render a transcription response according to `response_format`.
pub fn format_transcription_response(
    response: &AudioTranscriptionResponse,
    response_format: AudioResponseFormat,
    verbose_granularities: &[TimestampGranularity],
) -> String {
    match response_format {
        AudioResponseFormat::Json => json!({ "text": response.text }).to_string(),
        AudioResponseFormat::Text => response.text.clone(),
        AudioResponseFormat::VerboseJson => {
            let mut obj = Map::new();
            obj.insert("task".to_string(), Value::String("transcribe".to_string()));
            let language = response
                .language
                .as_deref()
                .map(str::trim)
                .filter(|lang| !lang.is_empty())
                .unwrap_or("unknown");
            obj.insert("language".to_string(), Value::String(language.to_string()));
            obj.insert("duration".to_string(), json!(response.duration));
            obj.insert("text".to_string(), Value::String(response.text.clone()));
            if verbose_granularities.contains(&TimestampGranularity::Word) {
                obj.insert("words".to_string(), words_json(&response.words));
            }
            if verbose_granularities.contains(&TimestampGranularity::Segment) {
                obj.insert("segments".to_string(), segments_json(&response.segments));
            }
            Value::Object(obj).to_string()
        }
        AudioResponseFormat::Srt => format_srt(response),
        AudioResponseFormat::Vtt => format_vtt(response),
    }
}

/// Render an alignment response JSON body.
///
/// Always emits `alignment_error` (`null` when absent).
pub fn format_alignment_response(response: &AudioAlignmentResponse) -> String {
    json!({
        "words": words_json(&response.words),
        "unaligned_words": response.unaligned_words,
        "alignment_error": response.alignment_error,
        "duration": response.duration,
    })
    .to_string()
}

fn words_json(words: &[AudioWord]) -> Value {
    Value::Array(
        words
            .iter()
            .map(|word| {
                json!({
                    "word": word.word,
                    "start": word.start,
                    "end": word.end,
                })
            })
            .collect(),
    )
}

fn segments_json(segments: &[AudioSegment]) -> Value {
    Value::Array(
        segments
            .iter()
            .map(|seg| {
                json!({
                    "id": seg.id,
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text,
                })
            })
            .collect(),
    )
}

fn subtitle_cues(response: &AudioTranscriptionResponse) -> Vec<(f64, f64, &str)> {
    if !response.segments.is_empty() {
        return response
            .segments
            .iter()
            .map(|seg| (seg.start, seg.end, seg.text.as_str()))
            .collect();
    }
    if response.text.trim().is_empty() {
        return Vec::new();
    }
    if let (Some(first), Some(last)) = (response.words.first(), response.words.last()) {
        return vec![(first.start, last.end, response.text.as_str())];
    }
    vec![(0.0, response.duration, response.text.as_str())]
}

fn format_timestamp(seconds: f64, ms_separator: char) -> String {
    let clamped = if seconds.is_finite() && seconds > 0.0 {
        seconds
    } else {
        0.0
    };
    let total_ms = (clamped * 1000.0).round() as u64;
    let hours = total_ms / 3_600_000;
    let minutes = (total_ms % 3_600_000) / 60_000;
    let secs = (total_ms % 60_000) / 1_000;
    let ms = total_ms % 1_000;
    format!("{hours:02}:{minutes:02}:{secs:02}{ms_separator}{ms:03}")
}

fn format_srt(response: &AudioTranscriptionResponse) -> String {
    let cues = subtitle_cues(response);
    if cues.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    for (idx, (start, end, text)) in cues.into_iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(&format!(
            "{}\n{} --> {}\n{}\n",
            idx + 1,
            format_timestamp(start, ','),
            format_timestamp(end, ','),
            text.trim()
        ));
    }
    out
}

fn format_vtt(response: &AudioTranscriptionResponse) -> String {
    let cues = subtitle_cues(response);
    let mut out = String::from("WEBVTT\n\n");
    for (idx, (start, end, text)) in cues.into_iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(&format!(
            "{} --> {}\n{}\n",
            format_timestamp(start, '.'),
            format_timestamp(end, '.'),
            text.trim()
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_accepts_all_14_case_insensitively_and_auto() {
        for code in SUPPORTED_LANGUAGES {
            assert_eq!(
                parse_language(Some(&code.to_ascii_uppercase())).unwrap(),
                Some((*code).to_string())
            );
        }
        assert_eq!(parse_language(None).unwrap(), None);
        assert_eq!(parse_language(Some("")).unwrap(), None);
        assert_eq!(parse_language(Some("  ")).unwrap(), None);
        assert_eq!(parse_language(Some("AUTO")).unwrap(), None);
        assert_eq!(parse_language(Some("auto")).unwrap(), None);
        assert_eq!(parse_language(Some("xx")).unwrap_err().status, 400);
    }

    #[test]
    fn temperature_rejects_out_of_range_and_non_finite() {
        assert_eq!(parse_temperature(None).unwrap(), 0.0);
        assert_eq!(parse_temperature(Some("0")).unwrap(), 0.0);
        assert_eq!(parse_temperature(Some("0.5")).unwrap(), 0.5);
        assert_eq!(parse_temperature(Some("1.0")).unwrap(), 1.0);
        for bad in ["-0.1", "1.1", "NaN", "inf", "-inf", "abc"] {
            assert_eq!(
                parse_temperature(Some(bad)).unwrap_err().status,
                400,
                "{bad}"
            );
        }
    }

    #[test]
    fn granularities_support_repeated_csv_and_json_array() {
        let g = parse_timestamp_granularities(&["word".into(), "segment".into()]).unwrap();
        assert_eq!(
            g,
            vec![TimestampGranularity::Word, TimestampGranularity::Segment]
        );
        let g_csv = parse_timestamp_granularities(&["word, word, segment".into()]).unwrap();
        assert_eq!(
            g_csv,
            vec![TimestampGranularity::Word, TimestampGranularity::Segment]
        );
        let g_json = parse_timestamp_granularities(&[r#"["segment","word"]"#.into()]).unwrap();
        assert_eq!(
            g_json,
            vec![TimestampGranularity::Segment, TimestampGranularity::Word]
        );
        assert_eq!(
            parse_timestamp_granularities(&["char".into()])
                .unwrap_err()
                .status,
            400
        );
        assert_eq!(
            parse_timestamp_granularities(&["[bad".into()])
                .unwrap_err()
                .status,
            400
        );
        assert_eq!(
            parse_timestamp_granularities(&["[]".into()])
                .unwrap_err()
                .status,
            400
        );
    }

    #[test]
    fn verbose_json_emits_unknown_when_language_is_none() {
        let mut resp = AudioTranscriptionResponse {
            text: "Hello world".to_string(),
            language: None,
            duration: 1.5,
            words: vec![AudioWord {
                word: "Hello".to_string(),
                start: 0.0,
                end: 0.4,
            }],
            segments: vec![AudioSegment {
                id: 0,
                start: 0.0,
                end: 1.5,
                text: "Hello world".to_string(),
            }],
        };
        let rendered = format_transcription_response(
            &resp,
            AudioResponseFormat::VerboseJson,
            &[TimestampGranularity::Word],
        );
        let parsed: Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(parsed["task"], "transcribe");
        assert_eq!(parsed["language"], "unknown");
        assert_eq!(parsed["duration"], 1.5);
        assert_eq!(parsed["text"], "Hello world");
        assert!(parsed.get("words").is_some());
        assert!(parsed.get("segments").is_none());

        for blank in ["", "   "] {
            resp.language = Some(blank.to_string());
            let rendered = format_transcription_response(
                &resp,
                AudioResponseFormat::VerboseJson,
                &[TimestampGranularity::Word],
            );
            let parsed: Value = serde_json::from_str(&rendered).unwrap();
            assert_eq!(parsed["language"], "unknown", "blank={blank:?}");
        }
    }

    #[test]
    fn srt_uses_comma_and_vtt_uses_dot_with_exact_content_types() {
        let resp = AudioTranscriptionResponse {
            text: "One two".to_string(),
            language: Some("en".to_string()),
            duration: 3661.29,
            words: vec![],
            segments: vec![
                AudioSegment {
                    id: 0,
                    start: 0.0,
                    end: 1.25,
                    text: "One".to_string(),
                },
                AudioSegment {
                    id: 1,
                    start: 3661.29,
                    end: 3662.9996,
                    text: "two".to_string(),
                },
            ],
        };
        assert_eq!(AudioResponseFormat::Json.content_type(), "application/json");
        assert_eq!(
            AudioResponseFormat::VerboseJson.content_type(),
            "application/json"
        );
        assert_eq!(
            AudioResponseFormat::Text.content_type(),
            "text/plain; charset=utf-8"
        );
        assert_eq!(
            AudioResponseFormat::Srt.content_type(),
            "text/plain; charset=utf-8"
        );
        assert_eq!(
            AudioResponseFormat::Vtt.content_type(),
            "text/vtt; charset=utf-8"
        );

        let srt = format_transcription_response(&resp, AudioResponseFormat::Srt, &[]);
        assert_eq!(
            srt,
            "1\n00:00:00,000 --> 00:00:01,250\nOne\n\n2\n01:01:01,290 --> 01:01:03,000\ntwo\n"
        );

        let vtt = format_transcription_response(&resp, AudioResponseFormat::Vtt, &[]);
        assert_eq!(
            vtt,
            "WEBVTT\n\n00:00:00.000 --> 00:00:01.250\nOne\n\n01:01:01.290 --> 01:01:03.000\ntwo\n"
        );
    }

    #[test]
    fn alignment_response_always_includes_alignment_error_field() {
        let resp = AudioAlignmentResponse {
            words: vec![AudioWord {
                word: "hi".to_string(),
                start: 0.1,
                end: 0.3,
            }],
            unaligned_words: vec![],
            alignment_error: None,
            duration: 1.0,
        };
        let parsed: Value = serde_json::from_str(&format_alignment_response(&resp)).unwrap();
        assert!(parsed.get("alignment_error").unwrap().is_null());
        assert_eq!(parsed["words"][0]["word"], "hi");
        assert_eq!(parsed["duration"], 1.0);
    }
}
