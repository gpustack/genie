//! Stable OpenAI-style error objects.
//!
//! Every rejection this server sends uses one JSON shape with a stable
//! `code`, so clients can branch on the code and the HTTP status instead of
//! parsing prose. The message strings are stable too, but only the code and
//! the status are a contract.

use serde::Serialize;

/// One API failure: its HTTP status, its stable fields, and a message.
#[derive(Debug, Clone)]
pub struct ApiError {
    /// The HTTP status code sent with the response.
    pub status: u16,
    /// A human-readable explanation. Not a contract; the code is.
    pub message: String,
    /// The OpenAI error class: `invalid_request_error` or `server_error`.
    pub kind: &'static str,
    /// The request field the error is about, when one applies.
    pub param: Option<String>,
    /// The stable machine-readable code. See `docs/serve.md`.
    pub code: &'static str,
}

/// The wire shape of an error response.
#[derive(Serialize)]
struct ErrorBody<'a> {
    error: ErrorFields<'a>,
}

#[derive(Serialize)]
struct ErrorFields<'a> {
    message: &'a str,
    #[serde(rename = "type")]
    kind: &'a str,
    param: Option<&'a str>,
    code: &'static str,
}

impl ApiError {
    fn new(status: u16, kind: &'static str, code: &'static str, message: String) -> Self {
        Self {
            status,
            message,
            kind,
            param: None,
            code,
        }
    }

    /// Attach the request field this error is about.
    pub fn with_param(mut self, param: impl Into<String>) -> Self {
        self.param = Some(param.into());
        self
    }

    /// The JSON body for this error, in the OpenAI error shape.
    pub fn to_json(&self) -> String {
        let body = ErrorBody {
            error: ErrorFields {
                message: &self.message,
                kind: self.kind,
                param: self.param.as_deref(),
                code: self.code,
            },
        };
        serde_json::to_string(&body)
            .unwrap_or_else(|_| r#"{"error":{"code":"internal_error","message":"the error could not be encoded","param":null,"type":"server_error"}}"#.to_string())
    }

    pub fn invalid_json(detail: String) -> Self {
        Self::new(
            400,
            "invalid_request_error",
            "invalid_json",
            format!("Invalid JSON in the request body: {detail}"),
        )
    }

    pub fn missing_parameter(field: impl Into<String>) -> Self {
        let field = field.into();
        Self::new(
            400,
            "invalid_request_error",
            "missing_required_parameter",
            format!("Missing required parameter: '{field}'"),
        )
        .with_param(field)
    }

    pub fn invalid_value(field: impl Into<String>, detail: String) -> Self {
        Self::new(400, "invalid_request_error", "invalid_value", detail).with_param(field)
    }

    pub fn unsupported_parameter(field: impl Into<String>, detail: String) -> Self {
        Self::new(
            400,
            "invalid_request_error",
            "unsupported_parameter",
            detail,
        )
        .with_param(field)
    }

    pub fn unknown_parameter(field: &str) -> Self {
        Self::new(
            400,
            "invalid_request_error",
            "unknown_parameter",
            format!("Unknown parameter '{field}'"),
        )
        .with_param(field)
    }

    pub fn model_not_found(requested: &str) -> Self {
        Self::new(
            404,
            "invalid_request_error",
            "model_not_found",
            format!("The model '{requested}' does not exist"),
        )
    }

    pub fn invalid_url(method: &str, path: &str) -> Self {
        Self::new(
            404,
            "invalid_request_error",
            "invalid_url",
            format!("Invalid URL ({method} {path})"),
        )
    }

    pub fn method_not_allowed(method: &str, path: &str) -> Self {
        Self::new(
            405,
            "invalid_request_error",
            "method_not_allowed",
            format!("Method {method} is not allowed for {path}"),
        )
    }

    pub fn body_too_large(limit: usize) -> Self {
        Self::new(
            413,
            "invalid_request_error",
            "request_too_large",
            format!("The request body exceeds {limit} bytes"),
        )
    }

    pub fn payload_too_large(detail: impl Into<String>) -> Self {
        Self::new(
            413,
            "invalid_request_error",
            "request_too_large",
            detail.into(),
        )
    }

    pub fn unsupported_media_type(detail: impl Into<String>) -> Self {
        Self::new(
            415,
            "invalid_request_error",
            "unsupported_media_type",
            detail.into(),
        )
    }

    pub fn headers_too_large() -> Self {
        Self::new(
            431,
            "invalid_request_error",
            "headers_too_large",
            "The request headers exceed the size limit".to_string(),
        )
    }

    pub fn content_length_required() -> Self {
        Self::new(
            411,
            "invalid_request_error",
            "content_length_required",
            "Content-Length header is required for this request".to_string(),
        )
    }

    pub fn chunked_not_supported() -> Self {
        Self::new(
            400,
            "invalid_request_error",
            "chunked_not_supported",
            "Chunked transfer encoding is not supported; send Content-Length".to_string(),
        )
    }

    pub fn malformed(detail: String) -> Self {
        Self::new(400, "invalid_request_error", "malformed_request", detail)
    }

    pub fn http_version(version: &str) -> Self {
        Self::new(
            505,
            "invalid_request_error",
            "http_version_not_supported",
            format!("HTTP version {version} is not supported; use HTTP/1.1"),
        )
    }

    pub fn overloaded() -> Self {
        Self::new(
            503,
            "server_error",
            "overloaded",
            "The server is overloaded or not ready yet.".to_string(),
        )
    }

    pub fn overloaded_with_detail(detail: String) -> Self {
        Self::new(503, "server_error", "overloaded", detail)
    }

    pub fn shutting_down() -> Self {
        Self::new(
            503,
            "server_error",
            "shutting_down",
            "The server is shutting down.".to_string(),
        )
    }

    pub fn internal(detail: String) -> Self {
        Self::new(
            500,
            "server_error",
            "internal_error",
            format!("The engine failed to complete the request: {detail}"),
        )
    }

    pub fn gateway_timeout(detail: impl Into<String>) -> Self {
        Self::new(504, "server_error", "gateway_timeout", detail.into())
    }

    /// A server-side guarantee failed with its own stable code.
    pub fn server(code: &'static str, message: String) -> Self {
        Self::new(500, "server_error", code, message)
    }

    pub fn malformed_tool_call(detail: String) -> Self {
        Self::server(
            "malformed_tool_call",
            format!("The model produced a malformed tool call: {detail}"),
        )
    }

    pub fn unknown_tool_call(name: String) -> Self {
        Self::server(
            "unknown_tool_call",
            format!("The model called '{name}' which is not among the offered tools"),
        )
    }

    pub fn tool_choice_unsatisfied(choice: String) -> Self {
        Self::server(
            "tool_choice_unsatisfied",
            format!("The model did not produce the tool call required by 'tool_choice' ({choice})"),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_body_has_the_stable_four_fields() {
        let error = ApiError::invalid_value("temperature", "must be between 0 and 2".into())
            .with_param("temperature");
        let parsed: serde_json::Value = serde_json::from_str(&error.to_json()).unwrap();
        let error = &parsed["error"];
        assert_eq!(error["message"], "must be between 0 and 2");
        assert_eq!(error["type"], "invalid_request_error");
        assert_eq!(error["param"], "temperature");
        assert_eq!(error["code"], "invalid_value");
    }

    #[test]
    fn absent_param_is_null_not_missing() {
        let error = ApiError::overloaded();
        let parsed: serde_json::Value = serde_json::from_str(&error.to_json()).unwrap();
        let error = &parsed["error"];
        assert_eq!(error["type"], "server_error");
        assert_eq!(error["code"], "overloaded");
        assert!(error["param"].is_null());
        assert_eq!(
            error["message"],
            "The server is overloaded or not ready yet."
        );
    }

    #[test]
    fn status_values_match_the_openai_meaning() {
        assert_eq!(ApiError::model_not_found("m").status, 404);
        assert_eq!(ApiError::body_too_large(1).status, 413);
        assert_eq!(ApiError::overloaded().status, 503);
        assert_eq!(ApiError::internal("x".into()).status, 500);
        assert_eq!(ApiError::http_version("HTTP/2.0").status, 505);
    }
}
