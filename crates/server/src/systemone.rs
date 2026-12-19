//! Tolerant SystemOne / TypeSafe Jev HTTP protocol (`POST /v1/systemone`).
//!
//! Parsing follows the same forward-compatible policy as [`crate::protocol`]:
//! consume only the fields Genie acts on (`model`, `state`, `questions`,
//! optional `assets`, optional `images`), ignore all unknown fields and HTTP
//! headers (including `TypeSafe-Danger-Zone-*`), and treat explicit `null` on
//! optional fields identically to omission. Error responses use the Jev
//! `{"detail": "..."}` envelope so TypeSafe and Cloudflare Clef clients receive
//! native error shapes without altering OpenAI or Anthropic routes.

use std::borrow::Cow;
use std::fmt;

use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::de::{self, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::ser::{SerializeMap, Serializer};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::engine::{
    EngineError, EngineErrorKind, RequestTokenEstimate, SystemOneAnswer, SystemOneAsset,
    SystemOneImageInput, SystemOneNoulCriteria, SystemOneQuestion, SystemOneRequest,
    SystemOneResponse,
};
use crate::error::ApiError;
use crate::protocol::base64_decode;

/// Route-scoped HTTP request body size limit for `POST /v1/systemone` (32 MiB).
pub const SYSTEMONE_MAX_BODY_BYTES: usize = 32 * 1024 * 1024;

const MIN_CHOICE_OPTIONS: usize = 1;
const MAX_CHOICE_OPTIONS: usize = 255;
const MIN_SCORE_LEVELS: usize = 2;
const MAX_SCORE_LEVELS: usize = 10;
const JSON_ENVELOPE_FLOOR_BYTES: usize = 48;
/// Rough visual token budget per image for pre-wake queue sizing so multi-MiB
/// inline base64 images are not priced as millions of text tokens.
const ESTIMATED_TOKENS_PER_IMAGE: usize = 256;

/// Jev / SystemOne HTTP error envelope (`{"detail": "..."}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemOneError {
    pub status: u16,
    pub detail: String,
}

impl SystemOneError {
    pub fn new(status: u16, detail: impl Into<String>) -> Self {
        Self {
            status,
            detail: detail.into(),
        }
    }

    pub fn bad_request(detail: impl Into<String>) -> Self {
        Self::new(400, detail)
    }

    pub fn not_found(detail: impl Into<String>) -> Self {
        Self::new(404, detail)
    }

    pub fn method_not_allowed(method: &str, path: &str) -> Self {
        Self::new(405, format!("Method {method} is not allowed for {path}"))
    }

    pub fn body_too_large(limit_bytes: usize) -> Self {
        Self::new(413, format!("The request body exceeds {limit_bytes} bytes"))
    }

    pub fn unsupported_media_type(detail: impl Into<String>) -> Self {
        Self::new(415, detail)
    }

    pub fn internal(detail: impl Into<String>) -> Self {
        Self::new(500, detail)
    }

    pub fn service_unavailable(detail: impl Into<String>) -> Self {
        Self::new(503, detail)
    }

    pub fn from_api_error(error: &ApiError) -> Self {
        Self::new(error.status, error.message.clone())
    }

    pub fn to_json(&self) -> String {
        json!({ "detail": self.detail }).to_string()
    }
}

impl IntoResponse for SystemOneError {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        (
            status,
            [(header::CONTENT_TYPE, "application/json")],
            self.to_json(),
        )
            .into_response()
    }
}

/// Convert a [`DecisionEngine`](crate::engine::DecisionEngine) failure into a
/// Jev [`SystemOneError`].
pub fn failure_to_systemone_error(error: EngineError, shutting_down: bool) -> SystemOneError {
    if shutting_down && matches!(error.kind, EngineErrorKind::Cancelled) {
        return SystemOneError::service_unavailable("The server is shutting down.");
    }
    match error.kind {
        EngineErrorKind::InvalidRequest
        | EngineErrorKind::Unsupported
        | EngineErrorKind::PromptTooLong => SystemOneError::bad_request(error.message),
        EngineErrorKind::PayloadTooLarge => SystemOneError::new(413, error.message),
        EngineErrorKind::UnsupportedMediaType => {
            SystemOneError::unsupported_media_type(error.message)
        }
        EngineErrorKind::Overloaded => {
            let detail = if error.message.is_empty() {
                "The server is overloaded or not ready yet.".to_string()
            } else {
                error.message
            };
            SystemOneError::service_unavailable(detail)
        }
        EngineErrorKind::Device
        | EngineErrorKind::Tokenizer
        | EngineErrorKind::NoCandidates
        | EngineErrorKind::Cancelled => {
            let detail = if error.message.is_empty() {
                "The decision engine failed to complete the request.".to_string()
            } else {
                format!(
                    "The engine failed to complete the request: {}",
                    error.message
                )
            };
            SystemOneError::internal(detail)
        }
    }
}

/// Validate the `Content-Type` header on `POST /v1/systemone`.
///
/// Missing `Content-Type` is accepted for minimal JSON clients; `multipart/*`
/// and any non-JSON media type are rejected with HTTP 415.
pub fn validate_content_type(headers: &HeaderMap) -> Result<(), SystemOneError> {
    let Some(raw) = headers.get(header::CONTENT_TYPE) else {
        return Ok(());
    };
    let Ok(text) = raw.to_str() else {
        return Err(SystemOneError::unsupported_media_type(
            "Unsupported Content-Type header; expected application/json",
        ));
    };
    let media_type = text
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if media_type == "application/json" || media_type.ends_with("+json") {
        Ok(())
    } else if media_type == "multipart/form-data" || media_type.starts_with("multipart/") {
        Err(SystemOneError::unsupported_media_type(
            "Content-Type 'multipart/form-data' is not supported; send application/json with inline data_base64 or url images",
        ))
    } else {
        Err(SystemOneError::unsupported_media_type(format!(
            "Unsupported Content-Type '{media_type}'; expected application/json"
        )))
    }
}

/// Detect supported image format directly from magic bytes (header-only preflight).
pub(crate) fn detect_image_media_type(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 8 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        Some("image/png")
    } else if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        Some("image/jpeg")
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

fn is_supported_mime(mime: &str) -> bool {
    matches!(
        mime.to_ascii_lowercase().as_str(),
        "image/png" | "image/jpeg" | "image/jpg" | "image/webp"
    )
}

fn is_supported_format(format: &str) -> bool {
    matches!(
        format.to_ascii_lowercase().as_str(),
        "png" | "jpg" | "jpeg" | "webp"
    )
}

fn strip_prefix_ignore_ascii_case<'a>(input: &'a str, prefix: &str) -> Option<&'a str> {
    if input.len() >= prefix.len() && input[..prefix.len()].eq_ignore_ascii_case(prefix) {
        Some(&input[prefix.len()..])
    } else {
        None
    }
}

fn validate_http_url(url: &str, field: &str) -> Result<String, SystemOneError> {
    let rest = strip_prefix_ignore_ascii_case(url, "https://")
        .or_else(|| strip_prefix_ignore_ascii_case(url, "http://"))
        .ok_or_else(|| {
            SystemOneError::bad_request(format!("'{field}' must be an http:// or https:// URL"))
        })?;
    if rest.is_empty()
        || url
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return Err(SystemOneError::bad_request(format!(
            "'{field}' is not a valid http(s) image URL"
        )));
    }
    Ok(url.to_string())
}

fn decode_and_preflight_base64(
    payload: &str,
    field: &str,
) -> Result<SystemOneImageInput, SystemOneError> {
    if payload.trim().is_empty() {
        return Err(SystemOneError::bad_request(format!(
            "'{field}' base64 payload must not be empty"
        )));
    }
    let bytes = base64_decode(payload).map_err(|error| {
        SystemOneError::bad_request(format!("'{field}' base64 decode failed: {error}"))
    })?;
    let media_type = detect_image_media_type(&bytes).ok_or_else(|| {
        SystemOneError::bad_request(format!(
            "'{field}' is not a supported image format; expected PNG, JPEG, or WebP"
        ))
    })?;
    Ok(SystemOneImageInput::Inline {
        data: bytes,
        media_type: Some(media_type.to_string()),
    })
}

fn parse_data_uri(rest: &str, field: &str) -> Result<SystemOneImageInput, SystemOneError> {
    let (header_part, payload) = rest.split_once(',').ok_or_else(|| {
        SystemOneError::bad_request(format!(
            "'{field}' data URL is missing a ',' between header and payload"
        ))
    })?;
    if payload.is_empty() {
        return Err(SystemOneError::bad_request(format!(
            "'{field}' data URL payload is empty"
        )));
    }
    let mut header_parts = header_part.split(';');
    let mime = header_parts.next().unwrap_or("").trim();
    if !is_supported_mime(mime) {
        return Err(SystemOneError::bad_request(format!(
            "'{field}' data URL mime '{mime}' is not supported; use image/png, image/jpeg, image/jpg, or image/webp"
        )));
    }
    let is_base64 = header_parts.any(|part| part.trim().eq_ignore_ascii_case("base64"));
    if !is_base64 {
        return Err(SystemOneError::bad_request(format!(
            "'{field}' data URL must be base64-encoded"
        )));
    }
    decode_and_preflight_base64(payload, field)
}

/// Parse one SystemOne image input (from `assets.<key>` or `images[i]`).
///
/// Accepts:
/// - Raw base64 strings (with header-only PNG/JPEG/WebP preflight),
/// - `data:image/{png,jpeg,jpg,webp};base64,...` data URIs,
/// - `http(s)://` URLs (validated syntactically here; fetched by the HTTP layer),
/// - Jev asset objects (`{"data_base64": "...", "media_type": "...", "format": "...", "url": "..."}`).
pub fn parse_systemone_image(
    value: &Value,
    field: &str,
) -> Result<SystemOneImageInput, SystemOneError> {
    match value {
        Value::String(raw) => {
            if raw.is_empty() {
                return Err(SystemOneError::bad_request(format!(
                    "'{field}' must not be empty"
                )));
            }
            if let Some(rest) = strip_prefix_ignore_ascii_case(raw, "data:") {
                parse_data_uri(rest, field)
            } else if strip_prefix_ignore_ascii_case(raw, "http://").is_some()
                || strip_prefix_ignore_ascii_case(raw, "https://").is_some()
            {
                Ok(SystemOneImageInput::Url(validate_http_url(raw, field)?))
            } else if raw.contains("://") {
                Err(SystemOneError::bad_request(format!(
                    "'{field}' uses an unsupported URL scheme; expected http://, https://, data:image/..., or base64"
                )))
            } else {
                decode_and_preflight_base64(raw, field)
            }
        }
        Value::Object(object) => {
            if let Some(kind) = object.get("type") {
                if !kind.is_null() {
                    let kind_str = kind.as_str().ok_or_else(|| {
                        SystemOneError::bad_request(format!("'{field}.type' must be a string"))
                    })?;
                    if kind_str != "image" {
                        return Err(SystemOneError::bad_request(format!(
                            "'{field}.type' = '{kind_str}' is not supported; only 'image' assets are supported"
                        )));
                    }
                }
            }
            if let Some(format_val) = object.get("format") {
                if !format_val.is_null() {
                    let format_str = format_val.as_str().ok_or_else(|| {
                        SystemOneError::bad_request(format!("'{field}.format' must be a string"))
                    })?;
                    if !is_supported_format(format_str) {
                        return Err(SystemOneError::bad_request(format!(
                            "'{field}.format' = '{format_str}' is not supported; expected png, jpg, jpeg, or webp"
                        )));
                    }
                }
            }
            if let Some(media_val) = object.get("media_type") {
                if !media_val.is_null() {
                    let media_str = media_val.as_str().ok_or_else(|| {
                        SystemOneError::bad_request(format!(
                            "'{field}.media_type' must be a string"
                        ))
                    })?;
                    if !is_supported_mime(media_str) {
                        return Err(SystemOneError::bad_request(format!(
                            "'{field}.media_type' = '{media_str}' is not supported; expected image/png, image/jpeg, image/jpg, or image/webp"
                        )));
                    }
                }
            }

            if let Some(b64_val) = object.get("data_base64").filter(|v| !v.is_null()) {
                let b64_str = b64_val.as_str().ok_or_else(|| {
                    SystemOneError::bad_request(format!("'{field}.data_base64' must be a string"))
                })?;
                let sub_field = format!("{field}.data_base64");
                if let Some(rest) = strip_prefix_ignore_ascii_case(b64_str, "data:") {
                    return parse_data_uri(rest, &sub_field);
                }
                return decode_and_preflight_base64(b64_str, &sub_field);
            }

            if let Some(url_val) = object.get("url").filter(|v| !v.is_null()) {
                let url_str = url_val.as_str().ok_or_else(|| {
                    SystemOneError::bad_request(format!("'{field}.url' must be a string"))
                })?;
                let sub_field = format!("{field}.url");
                if url_str.is_empty() {
                    return Err(SystemOneError::bad_request(format!(
                        "'{sub_field}' must not be empty"
                    )));
                }
                if let Some(rest) = strip_prefix_ignore_ascii_case(url_str, "data:") {
                    return parse_data_uri(rest, &sub_field);
                }
                if strip_prefix_ignore_ascii_case(url_str, "http://").is_some()
                    || strip_prefix_ignore_ascii_case(url_str, "https://").is_some()
                {
                    return Ok(SystemOneImageInput::Url(validate_http_url(
                        url_str, &sub_field,
                    )?));
                }
                return Err(SystemOneError::bad_request(format!(
                    "'{sub_field}' must be a data:image/... URI or http(s):// URL"
                )));
            }

            if object.get("part").is_some_and(|v| !v.is_null()) {
                return Err(SystemOneError::bad_request(format!(
                    "'{field}.part' multipart asset references are not supported; send inline 'data_base64' or 'url'"
                )));
            }

            Err(SystemOneError::bad_request(format!(
                "'{field}' must provide 'data_base64' or 'url'"
            )))
        }
        _ => Err(SystemOneError::bad_request(format!(
            "'{field}' must be an image string (base64, data URI, or URL) or an asset object"
        ))),
    }
}

/// Insert `(key, value)` into an order-preserving vector with last-key-wins semantics.
fn insert_ordered<V>(entries: &mut Vec<(String, V)>, key: String, value: V) {
    if let Some((_, existing)) = entries.iter_mut().find(|(k, _)| *k == key) {
        *existing = value;
    } else {
        entries.push((key, value));
    }
}

enum RawValueOrOrderedObject {
    Object(Vec<(String, Value)>),
    Array(Vec<Value>),
    Other(Value),
}

impl<'de> Deserialize<'de> for RawValueOrOrderedObject {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = RawValueOrOrderedObject;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("any JSON value")
            }

            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> {
                Ok(RawValueOrOrderedObject::Other(Value::Bool(v)))
            }

            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                Ok(RawValueOrOrderedObject::Other(Value::from(v)))
            }

            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                Ok(RawValueOrOrderedObject::Other(Value::from(v)))
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                let num = serde_json::Number::from_f64(v)
                    .ok_or_else(|| de::Error::custom("non-finite number"))?;
                Ok(RawValueOrOrderedObject::Other(Value::Number(num)))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(RawValueOrOrderedObject::Other(Value::String(v.to_string())))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(RawValueOrOrderedObject::Other(Value::String(v)))
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(RawValueOrOrderedObject::Other(Value::Null))
            }

            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(RawValueOrOrderedObject::Other(Value::Null))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element::<Value>()? {
                    items.push(item);
                }
                Ok(RawValueOrOrderedObject::Array(items))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut entries = Vec::new();
                while let Some((key, value)) = map.next_entry::<String, Value>()? {
                    insert_ordered(&mut entries, key, value);
                }
                Ok(RawValueOrOrderedObject::Object(entries))
            }
        }
        deserializer.deserialize_any(V)
    }
}

struct RawQuestionObject {
    kind: Option<Value>,
    instructions: Option<Value>,
    criteria: Option<RawValueOrOrderedObject>,
}

enum RawQuestionEntry {
    Object(Box<RawQuestionObject>),
    NonObject,
}

impl<'de> Deserialize<'de> for RawQuestionEntry {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = RawQuestionEntry;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a question object")
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(RawQuestionEntry::NonObject)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(RawQuestionEntry::NonObject)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(RawQuestionEntry::NonObject)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(RawQuestionEntry::NonObject)
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(RawQuestionEntry::NonObject)
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(RawQuestionEntry::NonObject)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(RawQuestionEntry::NonObject)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(RawQuestionEntry::NonObject)
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut kind = None;
                let mut instructions = None;
                let mut criteria = None;
                while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                    match key.as_ref() {
                        "type" => kind = Some(map.next_value::<Value>()?),
                        "instructions" => instructions = Some(map.next_value::<Value>()?),
                        "criteria" => criteria = Some(map.next_value::<RawValueOrOrderedObject>()?),
                        _ => {
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                Ok(RawQuestionEntry::Object(Box::new(RawQuestionObject {
                    kind,
                    instructions,
                    criteria,
                })))
            }
        }
        deserializer.deserialize_any(V)
    }
}

enum RawQuestionsField {
    Object(Vec<(String, RawQuestionEntry)>),
    Null,
    Invalid,
}

impl<'de> Deserialize<'de> for RawQuestionsField {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = RawQuestionsField;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a questions object")
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(RawQuestionsField::Null)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(RawQuestionsField::Null)
            }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(RawQuestionsField::Invalid)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(RawQuestionsField::Invalid)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(RawQuestionsField::Invalid)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(RawQuestionsField::Invalid)
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(RawQuestionsField::Invalid)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(RawQuestionsField::Invalid)
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut entries = Vec::new();
                while let Some((key, value)) = map.next_entry::<String, RawQuestionEntry>()? {
                    insert_ordered(&mut entries, key, value);
                }
                Ok(RawQuestionsField::Object(entries))
            }
        }
        deserializer.deserialize_any(V)
    }
}

struct RawRootObject {
    model: Option<Value>,
    state: Option<Value>,
    questions: Option<RawQuestionsField>,
    assets: Option<RawValueOrOrderedObject>,
    images: Option<Value>,
    videos: Option<Value>,
    max_length: Option<Value>,
    max_state_tokens: Option<Value>,
}

enum RawRoot {
    Object(Box<RawRootObject>),
    NonObject,
}

impl<'de> Deserialize<'de> for RawRoot {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = RawRoot;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
                Ok(RawRoot::NonObject)
            }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
                Ok(RawRoot::NonObject)
            }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
                Ok(RawRoot::NonObject)
            }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
                Ok(RawRoot::NonObject)
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
                Ok(RawRoot::NonObject)
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(RawRoot::NonObject)
            }
            fn visit_none<E>(self) -> Result<Self::Value, E> {
                Ok(RawRoot::NonObject)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(RawRoot::NonObject)
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut model = None;
                let mut state = None;
                let mut questions = None;
                let mut assets = None;
                let mut images = None;
                let mut videos = None;
                let mut max_length = None;
                let mut max_state_tokens = None;
                while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                    match key.as_ref() {
                        "model" => model = Some(map.next_value::<Value>()?),
                        "state" => state = Some(map.next_value::<Value>()?),
                        "questions" => questions = Some(map.next_value::<RawQuestionsField>()?),
                        "assets" => assets = Some(map.next_value::<RawValueOrOrderedObject>()?),
                        "images" => images = Some(map.next_value::<Value>()?),
                        "videos" => videos = Some(map.next_value::<Value>()?),
                        "max_length" => max_length = Some(map.next_value::<Value>()?),
                        "max_state_tokens" => max_state_tokens = Some(map.next_value::<Value>()?),
                        _ => {
                            let _ = map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                Ok(RawRoot::Object(Box::new(RawRootObject {
                    model,
                    state,
                    questions,
                    assets,
                    images,
                    videos,
                    max_length,
                    max_state_tokens,
                })))
            }
        }
        deserializer.deserialize_any(V)
    }
}

fn parse_optional_instructions(
    value: Option<Value>,
    field: &str,
) -> Result<Option<Value>, SystemOneError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(v @ (Value::String(_) | Value::Object(_) | Value::Array(_))) => Ok(Some(v)),
        Some(_) => Err(SystemOneError::bad_request(format!(
            "'{field}' must be a string, object, array, or null"
        ))),
    }
}

fn parse_optional_noul_criterion(
    value: Option<Value>,
    field: &str,
) -> Result<Option<Value>, SystemOneError> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(v @ (Value::String(_) | Value::Object(_) | Value::Array(_))) => Ok(Some(v)),
        Some(_) => Err(SystemOneError::bad_request(format!(
            "'{field}' must be a string, object, array, or null"
        ))),
    }
}

fn parse_question(
    question_id: &str,
    entry: RawQuestionEntry,
) -> Result<SystemOneQuestion, SystemOneError> {
    let RawQuestionEntry::Object(raw) = entry else {
        return Err(SystemOneError::bad_request(format!(
            "'questions.{question_id}' must be a JSON object"
        )));
    };
    let RawQuestionObject {
        kind,
        instructions,
        criteria,
    } = *raw;

    let type_field = format!("questions.{question_id}.type");
    let kind_str = kind.as_ref().and_then(Value::as_str).ok_or_else(|| {
        if kind.is_none() {
            SystemOneError::bad_request(format!("Missing required parameter: '{type_field}'"))
        } else {
            SystemOneError::bad_request(format!("'{type_field}' must be a string"))
        }
    })?;

    let instructions_field = format!("questions.{question_id}.instructions");
    let criteria_field = format!("questions.{question_id}.criteria");

    match kind_str {
        "noul" => {
            let parsed_instructions = parse_optional_instructions(instructions, &instructions_field)?;
            let effective_instructions = match parsed_instructions {
                None => Some(Value::String(question_id.to_string())),
                Some(Value::String(s)) if s.trim().is_empty() => {
                    Some(Value::String(question_id.to_string()))
                }
                other => other,
            };
            let parsed_criteria = match criteria {
                None | Some(RawValueOrOrderedObject::Other(Value::Null)) => None,
                Some(RawValueOrOrderedObject::Object(entries)) => {
                    let mut when_true = None;
                    let mut when_false = None;
                    for (k, v) in entries {
                        match k.as_str() {
                            "true" => {
                                when_true = parse_optional_noul_criterion(
                                    Some(v),
                                    &format!("{criteria_field}.true"),
                                )?;
                            }
                            "false" => {
                                when_false = parse_optional_noul_criterion(
                                    Some(v),
                                    &format!("{criteria_field}.false"),
                                )?;
                            }
                            // Unknown criteria fields are ignored tolerantly.
                            _ => {}
                        }
                    }
                    Some(SystemOneNoulCriteria {
                        when_true,
                        when_false,
                    })
                }
                Some(_) => {
                    return Err(SystemOneError::bad_request(format!(
                        "'{criteria_field}' must be a JSON object or null for 'noul' questions"
                    )));
                }
            };
            Ok(SystemOneQuestion::Noul {
                instructions: effective_instructions,
                criteria: parsed_criteria,
            })
        }
        "choice" => {
            let parsed_instructions = parse_optional_instructions(instructions, &instructions_field)?;
            let options = match criteria {
                Some(RawValueOrOrderedObject::Object(entries)) => entries,
                None => {
                    return Err(SystemOneError::bad_request(format!(
                        "Missing required parameter: '{criteria_field}'"
                    )));
                }
                Some(_) => {
                    return Err(SystemOneError::bad_request(format!(
                        "'{criteria_field}' must be a JSON object for 'choice' questions"
                    )));
                }
            };
            if options.len() < MIN_CHOICE_OPTIONS || options.len() > MAX_CHOICE_OPTIONS {
                return Err(SystemOneError::bad_request(format!(
                    "'{criteria_field}' must contain between {MIN_CHOICE_OPTIONS} and {MAX_CHOICE_OPTIONS} options (got {})",
                    options.len()
                )));
            }
            Ok(SystemOneQuestion::Choice {
                instructions: parsed_instructions,
                criteria: options,
            })
        }
        "score" => {
            let parsed_instructions = parse_optional_instructions(instructions, &instructions_field)?;
            let levels = match criteria {
                Some(RawValueOrOrderedObject::Array(items)) => items,
                None => {
                    return Err(SystemOneError::bad_request(format!(
                        "Missing required parameter: '{criteria_field}'"
                    )));
                }
                Some(_) => {
                    return Err(SystemOneError::bad_request(format!(
                        "'{criteria_field}' must be a JSON array for 'score' questions"
                    )));
                }
            };
            if levels.len() < MIN_SCORE_LEVELS || levels.len() > MAX_SCORE_LEVELS {
                return Err(SystemOneError::bad_request(format!(
                    "'{criteria_field}' must contain between {MIN_SCORE_LEVELS} and {MAX_SCORE_LEVELS} levels (got {})",
                    levels.len()
                )));
            }
            Ok(SystemOneQuestion::Score {
                instructions: parsed_instructions,
                criteria: levels,
            })
        }
        "box" => Err(SystemOneError::bad_request(
            "question type 'box' is not supported by this model",
        )),
        other => Err(SystemOneError::bad_request(format!(
            "unsupported question type '{other}' for '{question_id}'; expected 'noul', 'choice', or 'score'"
        ))),
    }
}

fn parse_optional_usize(
    field: &str,
    value: Option<Value>,
    allow_zero: bool,
) -> Result<Option<usize>, SystemOneError> {
    let expected = if allow_zero {
        "a non-negative integer"
    } else {
        "a positive integer"
    };
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(num)) => {
            let Some(raw) = num.as_u64() else {
                return Err(SystemOneError::bad_request(format!(
                    "'{field}' must be {expected}"
                )));
            };
            let parsed = usize::try_from(raw).map_err(|_| {
                SystemOneError::bad_request(format!("'{field}' must be {expected}"))
            })?;
            if !allow_zero && parsed == 0 {
                return Err(SystemOneError::bad_request(format!(
                    "'{field}' must be {expected}"
                )));
            }
            Ok(Some(parsed))
        }
        Some(_) => Err(SystemOneError::bad_request(format!(
            "'{field}' must be {expected}"
        ))),
    }
}

/// Parse and validate a `POST /v1/systemone` JSON request body tolerantly.
pub fn parse_systemone_request(body: &[u8]) -> Result<SystemOneRequest, SystemOneError> {
    let root: RawRoot = serde_json::from_slice(body).map_err(|error| {
        SystemOneError::bad_request(format!("Invalid JSON in request body: {error}"))
    })?;
    let RawRoot::Object(raw) = root else {
        return Err(SystemOneError::bad_request(
            "The request body must be a JSON object",
        ));
    };
    let RawRootObject {
        model,
        state,
        questions,
        assets,
        images,
        videos,
        max_length,
        max_state_tokens,
    } = *raw;

    let model = match model {
        None => {
            return Err(SystemOneError::bad_request(
                "Missing required parameter: 'model'",
            ))
        }
        Some(Value::String(s)) if !s.trim().is_empty() => s,
        Some(Value::String(_)) => {
            return Err(SystemOneError::bad_request("'model' must not be empty"));
        }
        Some(_) => return Err(SystemOneError::bad_request("'model' must be a string")),
    };

    let state =
        state.ok_or_else(|| SystemOneError::bad_request("Missing required parameter: 'state'"))?;

    // Reject non-empty `videos` clearly; absent, null, or empty array is accepted.
    if let Some(videos_val) = videos {
        let is_omitted =
            videos_val.is_null() || videos_val.as_array().is_some_and(|items| items.is_empty());
        if !is_omitted {
            return Err(SystemOneError::bad_request("videos are not supported yet"));
        }
    }

    let raw_questions = match questions {
        None => {
            return Err(SystemOneError::bad_request(
                "Missing required parameter: 'questions'",
            ));
        }
        Some(RawQuestionsField::Object(entries)) => entries,
        Some(RawQuestionsField::Null | RawQuestionsField::Invalid) => {
            return Err(SystemOneError::bad_request(
                "'questions' must be a non-empty JSON object",
            ));
        }
    };
    if raw_questions.is_empty() {
        return Err(SystemOneError::bad_request(
            "'questions' must contain at least one question",
        ));
    }

    let mut parsed_questions = Vec::with_capacity(raw_questions.len());
    for (question_id, entry) in raw_questions {
        if question_id.is_empty() {
            return Err(SystemOneError::bad_request(
                "question name in 'questions' must not be empty",
            ));
        }
        let parsed = parse_question(&question_id, entry)?;
        parsed_questions.push((question_id, parsed));
    }

    let mut parsed_assets = Vec::new();
    match assets {
        None | Some(RawValueOrOrderedObject::Other(Value::Null)) => {}
        Some(RawValueOrOrderedObject::Object(entries)) => {
            parsed_assets.reserve(entries.len());
            for (key, value) in entries {
                if key.is_empty() {
                    return Err(SystemOneError::bad_request(
                        "asset key in 'assets' must not be empty",
                    ));
                }
                let field = format!("assets.{key}");
                let image = parse_systemone_image(&value, &field)?;
                parsed_assets.push(SystemOneAsset { key, image });
            }
        }
        Some(_) => {
            return Err(SystemOneError::bad_request(
                "'assets' must be a JSON object or null",
            ));
        }
    }

    let mut parsed_images = Vec::new();
    match images {
        None | Some(Value::Null) => {}
        Some(Value::Array(items)) => {
            parsed_images.reserve(items.len());
            for (index, item) in items.iter().enumerate() {
                let field = format!("images[{index}]");
                parsed_images.push(parse_systemone_image(item, &field)?);
            }
        }
        Some(_) => {
            return Err(SystemOneError::bad_request(
                "'images' must be a JSON array or null",
            ));
        }
    }

    let max_length = parse_optional_usize("max_length", max_length, false)?;
    let max_state_tokens = parse_optional_usize("max_state_tokens", max_state_tokens, true)?;

    Ok(SystemOneRequest {
        model,
        state,
        questions: parsed_questions,
        assets: parsed_assets,
        images: parsed_images,
        max_length,
        max_state_tokens,
    })
}

/// Estimate prefill and decode token counts for a `POST /v1/systemone` request.
///
/// Decision models never generate tokens (`decode_tokens == 0`), and inline
/// base64 image payloads are discounted from raw HTTP byte length so multi-MiB
/// images do not inflate prompt token estimates into spurious context-limit
/// rejections.
pub fn estimate_systemone_tokens(body: &[u8], request: &SystemOneRequest) -> RequestTokenEstimate {
    let mut inline_raw_bytes: usize = 0;
    for asset in &request.assets {
        if let SystemOneImageInput::Inline { data, .. } = &asset.image {
            inline_raw_bytes = inline_raw_bytes.saturating_add(data.len());
        }
    }
    for image in &request.images {
        if let SystemOneImageInput::Inline { data, .. } = image {
            inline_raw_bytes = inline_raw_bytes.saturating_add(data.len());
        }
    }
    let inline_base64_bytes = inline_raw_bytes.div_ceil(3).saturating_mul(4);
    let text_bytes = body
        .len()
        .saturating_sub(inline_base64_bytes)
        .saturating_sub(JSON_ENVELOPE_FLOOR_BYTES);
    let text_tokens = (text_bytes / 4).max(1);
    let image_count = request.assets.len().saturating_add(request.images.len());
    let visual_tokens = image_count.saturating_mul(ESTIMATED_TOKENS_PER_IMAGE);

    RequestTokenEstimate {
        prefill_tokens: text_tokens.saturating_add(visual_tokens).max(1),
        decode_tokens: 0,
    }
}

struct OrderedMap<'a, V>(&'a [(String, V)]);

impl<V: Serialize> Serialize for OrderedMap<'_, V> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (key, value) in self.0 {
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}

impl Serialize for SystemOneAnswer {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            SystemOneAnswer::Noul { noul } => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", "noul")?;
                map.serialize_entry("noul", noul)?;
                map.end()
            }
            SystemOneAnswer::Choice {
                choice,
                confidence,
                probabilities,
            } => {
                let mut map = serializer.serialize_map(Some(4))?;
                map.serialize_entry("type", "choice")?;
                map.serialize_entry("choice", choice)?;
                map.serialize_entry("confidence", confidence)?;
                map.serialize_entry("probabilities", &OrderedMap(probabilities))?;
                map.end()
            }
            SystemOneAnswer::Score {
                score,
                confidence,
                legend,
                probabilities,
            } => {
                let mut map = serializer.serialize_map(Some(5))?;
                map.serialize_entry("type", "score")?;
                map.serialize_entry("score", score)?;
                map.serialize_entry("confidence", confidence)?;
                map.serialize_entry("legend", &OrderedMap(legend))?;
                map.serialize_entry("probabilities", &OrderedMap(probabilities))?;
                map.end()
            }
        }
    }
}

impl Serialize for SystemOneResponse {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(3))?;
        map.serialize_entry("model", &self.model)?;
        map.serialize_entry("answers", &OrderedMap(&self.answers))?;
        map.serialize_entry("usage", &self.usage)?;
        map.end()
    }
}

/// Serialize a [`SystemOneResponse`] into its wire JSON string.
pub fn response_json(response: &SystemOneResponse) -> String {
    serde_json::to_string(response)
        .unwrap_or_else(|_| r#"{"detail":"failed to serialize systemone response"}"#.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::SystemOneUsage;
    use crate::protocol::base64_encode;

    fn sample_png_bytes() -> Vec<u8> {
        vec![
            0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48,
            0x44, 0x52,
        ]
    }

    fn sample_jpeg_bytes() -> Vec<u8> {
        vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, b'J', b'F', b'I', b'F']
    }

    fn sample_webp_bytes() -> Vec<u8> {
        b"RIFF\x24\x00\x00\x00WEBPVP8 ".to_vec()
    }

    #[test]
    fn parses_mixed_questions_preserving_order_and_structured_values() {
        let body = br#"{
            "model": "clef-flash",
            "state": {"subject": "Refund", "amount": 42, "tags": ["billing"]},
            "unknown_top_level": {"ignored": true},
            "assets": null,
            "images": null,
            "videos": null,
            "questions": {
                "zeta_noul": {
                    "type": "noul",
                    "instructions": null,
                    "criteria": {"true": "Is billing", "false": {"not": "billing"}, "extra_crit": 1},
                    "unknown_q_field": "ignored"
                },
                "alpha_choice": {
                    "type": "choice",
                    "instructions": {"task": "Classify tone"},
                    "criteria": {
                        "calm": "Polite message",
                        "angry": {"severity": "high"},
                        "neutral": null
                    }
                },
                "mid_score": {
                    "type": "score",
                    "instructions": "Urgency",
                    "criteria": ["Low", {"level": "Medium"}, "High"]
                }
            }
        }"#;
        let req = parse_systemone_request(body).expect("valid systemone request");
        assert_eq!(req.model, "clef-flash");
        assert_eq!(req.state["subject"], "Refund");
        assert!(req.assets.is_empty());
        assert!(req.images.is_empty());

        let ids: Vec<&str> = req.questions.iter().map(|(id, _)| id.as_str()).collect();
        assert_eq!(ids, vec!["zeta_noul", "alpha_choice", "mid_score"]);

        match &req.questions[0].1 {
            SystemOneQuestion::Noul {
                instructions,
                criteria,
            } => {
                assert_eq!(
                    instructions.as_ref(),
                    Some(&Value::String("zeta_noul".into()))
                );
                let crit = criteria.as_ref().expect("noul criteria");
                assert_eq!(crit.when_true, Some(json!("Is billing")));
                assert_eq!(crit.when_false, Some(json!({"not": "billing"})));
            }
            other => panic!("expected noul, got {other:?}"),
        }

        match &req.questions[1].1 {
            SystemOneQuestion::Choice {
                instructions,
                criteria,
            } => {
                assert_eq!(
                    instructions.as_ref(),
                    Some(&json!({"task": "Classify tone"}))
                );
                let keys: Vec<&str> = criteria.iter().map(|(k, _)| k.as_str()).collect();
                assert_eq!(keys, vec!["calm", "angry", "neutral"]);
                assert_eq!(criteria[1].1, json!({"severity": "high"}));
                assert_eq!(criteria[2].1, Value::Null);
            }
            other => panic!("expected choice, got {other:?}"),
        }

        match &req.questions[2].1 {
            SystemOneQuestion::Score {
                instructions,
                criteria,
            } => {
                assert_eq!(instructions.as_ref(), Some(&json!("Urgency")));
                assert_eq!(criteria.len(), 3);
                assert_eq!(criteria[1], json!({"level": "Medium"}));
            }
            other => panic!("expected score, got {other:?}"),
        }
    }

    #[test]
    fn parses_assets_and_images_across_raw_base64_data_uri_url_and_jev_objects() {
        let png_b64 = base64_encode(&sample_png_bytes());
        let jpg_b64 = base64_encode(&sample_jpeg_bytes());
        let webp_b64 = base64_encode(&sample_webp_bytes());

        let body = json!({
            "model": "clef-flash",
            "state": "Inspect photo1 and photo2",
            "questions": {
                "has_cat": {"type": "noul"}
            },
            "assets": {
                "photo1": {
                    "type": "image",
                    "format": "png",
                    "data_base64": png_b64,
                    "extra_asset_field": "ignored"
                },
                "photo2": {
                    "media_type": "image/jpg",
                    "data_base64": format!("data:image/jpg;base64,{jpg_b64}")
                },
                "remote": {
                    "url": "https://example.com/img.png"
                }
            },
            "images": [
                webp_b64,
                format!("data:image/jpeg;base64,{jpg_b64}"),
                "http://example.com/a.jpg"
            ]
        })
        .to_string();

        let req = parse_systemone_request(body.as_bytes()).expect("valid multimodal request");
        assert_eq!(req.assets.len(), 3);
        assert_eq!(req.assets[0].key, "photo1");
        assert_eq!(
            req.assets[0].image,
            SystemOneImageInput::Inline {
                data: sample_png_bytes(),
                media_type: Some("image/png".to_string())
            }
        );
        assert_eq!(
            req.assets[1].image,
            SystemOneImageInput::Inline {
                data: sample_jpeg_bytes(),
                media_type: Some("image/jpeg".to_string())
            }
        );
        assert_eq!(
            req.assets[2].image,
            SystemOneImageInput::Url("https://example.com/img.png".to_string())
        );

        assert_eq!(req.images.len(), 3);
        assert_eq!(
            req.images[0],
            SystemOneImageInput::Inline {
                data: sample_webp_bytes(),
                media_type: Some("image/webp".to_string())
            }
        );
        assert_eq!(
            req.images[1],
            SystemOneImageInput::Inline {
                data: sample_jpeg_bytes(),
                media_type: Some("image/jpeg".to_string())
            }
        );
        assert_eq!(
            req.images[2],
            SystemOneImageInput::Url("http://example.com/a.jpg".to_string())
        );
    }

    #[test]
    fn rejects_invalid_questions_media_and_boundaries_with_400() {
        let bad_cases = [
            // Malformed / non-object JSON
            ("{".to_string(), "Invalid JSON"),
            ("[]".to_string(), "JSON object"),
            // Missing / empty required fields
            (r#"{"state":"x","questions":{"q":{"type":"noul"}}}"#.to_string(), "model"),
            (r#"{"model":"","state":"x","questions":{"q":{"type":"noul"}}}"#.to_string(), "model"),
            (r#"{"model":"m","questions":{"q":{"type":"noul"}}}"#.to_string(), "state"),
            (r#"{"model":"m","state":"x"}"#.to_string(), "questions"),
            (r#"{"model":"m","state":"x","questions":{}}"#.to_string(), "questions"),
            // Unsupported box & videos
            (
                r#"{"model":"m","state":"x","questions":{"b":{"type":"box","instructions":"find"}}}"#
                    .to_string(),
                "box",
            ),
            (
                r#"{"model":"m","state":"x","questions":{"q":{"type":"unknown"}}}"#.to_string(),
                "unknown",
            ),
            (
                r#"{"model":"m","state":"x","videos":["clip.mp4"],"questions":{"q":{"type":"noul"}}}"#
                    .to_string(),
                "videos are not supported yet",
            ),
            // Choice bounds
            (
                r#"{"model":"m","state":"x","questions":{"c":{"type":"choice","criteria":{}}}}"#
                    .to_string(),
                "between 1 and 255",
            ),
            // Score bounds
            (
                r#"{"model":"m","state":"x","questions":{"s":{"type":"score","criteria":["only_one"]}}}"#
                    .to_string(),
                "between 2 and 10",
            ),
            (
                json!({
                    "model": "m",
                    "state": "x",
                    "questions": {"s": {"type": "score", "criteria": (0..11).map(|i| format!("l{i}")).collect::<Vec<_>>()}}
                })
                .to_string(),
                "between 2 and 10",
            ),
            // Bad base64 / non-image bytes / non-http(s) URL
            (
                r#"{"model":"m","state":"x","questions":{"q":{"type":"noul"}},"images":["!!!not-base64!!!"]}"#
                    .to_string(),
                "base64",
            ),
            (
                format!(
                    r#"{{"model":"m","state":"x","questions":{{"q":{{"type":"noul"}}}},"images":["{}"]}}"#,
                    base64_encode(b"not an image at all")
                ),
                "supported image format",
            ),
            (
                r#"{"model":"m","state":"x","questions":{"q":{"type":"noul"}},"images":["file:///etc/passwd"]}"#
                    .to_string(),
                "unsupported URL scheme",
            ),
            (
                r#"{"model":"m","state":"x","questions":{"q":{"type":"noul"}},"assets":{"p":{"type":"image","part":"p0"}}}"#
                    .to_string(),
                "multipart",
            ),
        ];

        for (body, expected_substr) in bad_cases {
            let err =
                parse_systemone_request(body.as_bytes()).expect_err(&format!("must fail: {body}"));
            assert_eq!(err.status, 400, "body={body}");
            assert!(
                err.detail.contains(expected_substr),
                "expected detail containing {expected_substr:?}, got {:?} for body={body}",
                err.detail
            );
        }

        // Choice with 256 keys is rejected; 255 keys is accepted.
        let mut opts_256 = serde_json::Map::new();
        for i in 0..256 {
            opts_256.insert(format!("k{i}"), Value::String(format!("opt {i}")));
        }
        let body_256 = json!({
            "model": "m",
            "state": "x",
            "questions": {"c": {"type": "choice", "criteria": opts_256}}
        })
        .to_string();
        assert_eq!(
            parse_systemone_request(body_256.as_bytes())
                .unwrap_err()
                .status,
            400
        );

        let mut opts_255 = serde_json::Map::new();
        for i in 0..255 {
            opts_255.insert(format!("k{i}"), Value::String(format!("opt {i}")));
        }
        let body_255 = json!({
            "model": "m",
            "state": "x",
            "questions": {"c": {"type": "choice", "criteria": opts_255}}
        })
        .to_string();
        assert!(parse_systemone_request(body_255.as_bytes()).is_ok());
    }

    #[test]
    fn estimate_systemone_tokens_discounts_base64_and_sets_zero_decode() {
        let mut large_png = sample_png_bytes();
        large_png.resize(4 * 1024 * 1024, 0xAB);
        let b64 = base64_encode(&large_png);
        let body = json!({
            "model": "clef-flash",
            "state": "Describe photo",
            "questions": {"q": {"type": "noul", "instructions": "Is it bright?"}},
            "assets": {"photo": {"type": "image", "format": "png", "data_base64": b64}}
        })
        .to_string();

        let req = parse_systemone_request(body.as_bytes()).expect("valid 4 MiB PNG request");
        let est = estimate_systemone_tokens(body.as_bytes(), &req);
        assert_eq!(est.decode_tokens, 0);
        assert!(
            est.prefill_tokens < 1024,
            "expected base64 bytes to be discounted; got {} prefill tokens",
            est.prefill_tokens
        );
    }

    #[test]
    fn response_serialization_matches_jev_wire_shapes_and_order() {
        let response = SystemOneResponse {
            model: "clef-flash".to_string(),
            answers: vec![
                ("billing".to_string(), SystemOneAnswer::Noul { noul: 0.98 }),
                (
                    "tone".to_string(),
                    SystemOneAnswer::Choice {
                        choice: "calm".to_string(),
                        confidence: 0.7,
                        probabilities: vec![
                            ("angry".to_string(), 0.15),
                            ("calm".to_string(), 0.8),
                            ("excited".to_string(), 0.05),
                        ],
                    },
                ),
                (
                    "urgency".to_string(),
                    SystemOneAnswer::Score {
                        score: 1.7,
                        confidence: 0.55,
                        legend: vec![
                            ("0".to_string(), json!("Can wait")),
                            ("1".to_string(), json!({"label": "This week"})),
                            ("2".to_string(), json!("Today")),
                        ],
                        probabilities: vec![
                            ("0".to_string(), 0.1),
                            ("1".to_string(), 0.1),
                            ("2".to_string(), 0.8),
                        ],
                    },
                ),
            ],
            usage: SystemOneUsage::new(120),
        };
        let raw = response_json(&response);
        let billing_pos = raw.find("\"billing\"").unwrap();
        let tone_pos = raw.find("\"tone\"").unwrap();
        let urgency_pos = raw.find("\"urgency\"").unwrap();
        assert!(billing_pos < tone_pos && tone_pos < urgency_pos);

        let parsed: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed["model"], "clef-flash");
        assert_eq!(parsed["answers"]["billing"]["type"], "noul");
        assert_eq!(parsed["answers"]["billing"]["noul"], 0.98);
        assert_eq!(parsed["answers"]["tone"]["type"], "choice");
        assert_eq!(parsed["answers"]["tone"]["choice"], "calm");
        assert_eq!(parsed["answers"]["tone"]["probabilities"]["calm"], 0.8);
        assert_eq!(parsed["answers"]["urgency"]["type"], "score");
        assert_eq!(parsed["answers"]["urgency"]["score"], 1.7);
        assert_eq!(
            parsed["answers"]["urgency"]["legend"]["1"]["label"],
            "This week"
        );
        assert_eq!(parsed["usage"]["input_tokens"], 120);
        assert_eq!(parsed["usage"]["output_tokens"], 0);
    }
}
