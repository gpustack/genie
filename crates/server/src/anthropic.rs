//! Anthropic Messages API (`/v1/messages` and `/v1/messages/count_tokens`).
//!
//! Translates Anthropic request payloads into [`crate::engine::GenerateParams`],
//! renders Anthropic Message JSON and SSE event streams from the shared
//! [`crate::parsers::Assembler`] output, and formats errors in the Anthropic
//! `{"type":"error","error":{"type":"...","message":"..."}}` envelope.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::http::{header, StatusCode};
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use serde_json::{json, Map, Value};

use crate::api::StreamItem;
use crate::engine::{
    Content, ContentPart, EngineErrorKind, GenerateParams, Message, RawFrame, Role,
    SamplingOverrides, TextPart, ToolCall, ToolChoiceDirective, ToolSpec, Usage, VisualKind,
    VisualPart, VisualSource,
};
use crate::error::ApiError;
use crate::protocol::{
    base64_decode, integer_u32, parse_stop, require_tools, sampling_number, string_field,
    AssistantMessage, CompletionStop, ResolvedToolChoice,
};
use crate::thinking::{parse_anthropic_context_management, prune_thinking_history};
use crate::video_ingress::{
    parse_anthropic_video_source, parse_video_url_value, placeholder_visual_part, PendingVideo,
};
use crate::Limits;

/// An Anthropic-shaped API error (`{"type":"error","error":{"type":...,"message":...}}`).
#[derive(Debug, Clone)]
pub struct AnthropicError {
    pub status: u16,
    pub error_type: &'static str,
    pub message: String,
}

impl AnthropicError {
    pub fn new(status: u16, error_type: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            error_type,
            message: message.into(),
        }
    }

    pub fn from_api_error(error: &ApiError) -> Self {
        let error_type = match error.status {
            404 => "not_found_error",
            413 => "request_too_large",
            503 => "overloaded_error",
            504 => "timeout_error",
            500 => "api_error",
            _ => "invalid_request_error",
        };
        Self::new(error.status, error_type, error.message.clone())
    }

    pub fn prompt_too_long(detail: &str) -> Self {
        let message = if detail.to_ascii_lowercase().contains("prompt is too long") {
            detail.to_string()
        } else {
            format!("prompt is too long: {detail}")
        };
        Self::new(400, "invalid_request_error", message)
    }

    pub fn to_json(&self) -> String {
        json!({
            "type": "error",
            "error": {
                "type": self.error_type,
                "message": self.message,
            }
        })
        .to_string()
    }

    pub fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        (
            status,
            [(header::CONTENT_TYPE, "application/json")],
            self.to_json(),
        )
            .into_response()
    }
}

/// A validated Anthropic `/v1/messages` or `/v1/messages/count_tokens` request.
#[derive(Debug, Clone)]
pub struct AnthropicRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub max_tokens: usize,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<u32>,
    pub stop_sequences: Vec<String>,
    pub stream: bool,
    pub tools: Vec<ToolSpec>,
    pub tool_choice: ResolvedToolChoice,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub thinking_budget: Option<usize>,
    pub estimated_input_tokens: u64,
    pub(crate) pending_videos: Vec<PendingVideo>,
}

impl AnthropicRequest {
    pub fn filtered_tools(&self) -> Vec<ToolSpec> {
        match &self.tool_choice {
            ResolvedToolChoice::None => Vec::new(),
            ResolvedToolChoice::Named(name) => self
                .tools
                .iter()
                .filter(|tool| &tool.name == name)
                .cloned()
                .collect(),
            ResolvedToolChoice::Auto | ResolvedToolChoice::Required => self.tools.clone(),
        }
    }

    pub fn into_generate(self) -> GenerateParams {
        let tools = self.filtered_tools();
        let tool_choice = match self.tool_choice {
            ResolvedToolChoice::None => ToolChoiceDirective::None,
            ResolvedToolChoice::Auto => ToolChoiceDirective::Auto,
            ResolvedToolChoice::Required => ToolChoiceDirective::Required,
            ResolvedToolChoice::Named(name) => ToolChoiceDirective::Named(name),
        };
        GenerateParams {
            messages: self.messages,
            sampling: SamplingOverrides {
                temperature: self.temperature,
                top_p: self.top_p,
                top_k: self.top_k,
                ..SamplingOverrides::default()
            },
            max_tokens: self.max_tokens,
            stop: self.stop_sequences,
            seed: None,
            tools,
            tool_choice,
            enable_thinking: self.enable_thinking,
            reasoning_effort: self.reasoning_effort,
            thinking_budget: self.thinking_budget,
            ignore_eos: false,
        }
    }
}

/// Parse and validate an Anthropic `POST /v1/messages` request.
pub fn parse_messages_request(
    body: &[u8],
    served_model: &str,
    limits: &Limits,
) -> Result<AnthropicRequest, AnthropicError> {
    parse_request_inner(
        body,
        served_model,
        limits,
        true,
        crate::parsers::OutputFormat::QwenXml,
    )
}

/// Parse and validate an Anthropic `POST /v1/messages` request using the served
/// model's [`crate::parsers::OutputFormat`].
pub fn parse_messages_request_for_format(
    body: &[u8],
    served_model: &str,
    limits: &Limits,
    output_format: crate::parsers::OutputFormat,
) -> Result<AnthropicRequest, AnthropicError> {
    parse_request_inner(body, served_model, limits, true, output_format)
}

/// Parse and validate an Anthropic `POST /v1/messages/count_tokens` request.
pub fn parse_count_tokens_request(
    body: &[u8],
    served_model: &str,
    limits: &Limits,
) -> Result<AnthropicRequest, AnthropicError> {
    parse_count_tokens_request_for_format(
        body,
        served_model,
        limits,
        crate::parsers::OutputFormat::QwenXml,
    )
}

/// Parse and validate an Anthropic `POST /v1/messages/count_tokens` request
/// using the target model's native [`crate::parsers::OutputFormat`].
pub fn parse_count_tokens_request_for_format(
    body: &[u8],
    served_model: &str,
    limits: &Limits,
    output_format: crate::parsers::OutputFormat,
) -> Result<AnthropicRequest, AnthropicError> {
    parse_request_inner(body, served_model, limits, false, output_format)
}

fn parse_request_inner(
    body: &[u8],
    served_model: &str,
    limits: &Limits,
    require_max_tokens: bool,
    output_format: crate::parsers::OutputFormat,
) -> Result<AnthropicRequest, AnthropicError> {
    let document: Value = serde_json::from_slice(body)
        .map_err(|err| AnthropicError::from_api_error(&ApiError::invalid_json(err.to_string())))?;
    let object = document.as_object().ok_or_else(|| {
        AnthropicError::new(
            400,
            "invalid_request_error",
            "the request body must be a JSON object",
        )
    })?;

    let model = string_field(object.get("model"), "model")
        .map_err(|err| AnthropicError::from_api_error(&err))?;
    if model != served_model {
        return Err(AnthropicError::new(
            404,
            "not_found_error",
            format!("The model '{model}' does not exist"),
        ));
    }

    let max_tokens = parse_max_tokens(object.get("max_tokens"), limits, require_max_tokens)?;
    let system_message = parse_system(object.get("system"))?;
    let raw_messages = object
        .get("messages")
        .ok_or_else(|| AnthropicError::from_api_error(&ApiError::missing_parameter("messages")))?;
    let mut pending_videos = Vec::new();
    let mut messages = parse_anthropic_messages(raw_messages, system_message, &mut pending_videos)?;

    let tools = match object.get("tools") {
        None | Some(Value::Null) => Vec::new(),
        Some(value) => parse_anthropic_tools(value)?,
    };
    let tool_choice = match object.get("tool_choice") {
        None | Some(Value::Null) => ResolvedToolChoice::Auto,
        Some(value) => parse_anthropic_tool_choice(value, &tools)?,
    };

    let temperature = sampling_number(object, "temperature", 0.0, 2.0)
        .map_err(|err| AnthropicError::from_api_error(&err))?;
    let top_p = sampling_number(object, "top_p", 0.0, 1.0)
        .map_err(|err| AnthropicError::from_api_error(&err))?;
    let top_k =
        match integer_u32(object, "top_k").map_err(|err| AnthropicError::from_api_error(&err))? {
            None => None,
            Some(k) if k > i32::MAX as u32 => {
                return Err(AnthropicError::new(
                    400,
                    "invalid_request_error",
                    "'top_k' is out of range",
                ));
            }
            Some(k) => Some(k),
        };
    let stop_sequences = match object.get("stop_sequences") {
        None | Some(Value::Null) => Vec::new(),
        Some(value) => {
            parse_stop(Some(value), limits).map_err(|err| AnthropicError::from_api_error(&err))?
        }
    };
    let stream = match object.get("stream") {
        None | Some(Value::Null) => false,
        Some(value) => value.as_bool().ok_or_else(|| {
            AnthropicError::new(400, "invalid_request_error", "'stream' must be a boolean")
        })?,
    };
    let (thinking_enabled, thinking_budget) = parse_thinking(object.get("thinking"))?;
    let (cfg_enable_thinking, cfg_effort_value) =
        parse_output_config_effort(object.get("output_config"), output_format)?;
    let (top_enable_thinking, top_effort_value) = parse_anthropic_effort_value(
        object.get("reasoning_effort"),
        "reasoning_effort",
        false,
        output_format,
    )?;
    let (effort_enable_thinking, effort_value) = match (
        (cfg_enable_thinking, cfg_effort_value),
        (top_enable_thinking, top_effort_value),
    ) {
        ((Some(false), _), (_, Some(b))) | ((_, Some(b)), (Some(false), _)) => {
            return Err(AnthropicError::new(
                400,
                "invalid_request_error",
                format!("'output_config.effort' and 'reasoning_effort' ({b}) disagree on thinking"),
            ));
        }
        ((_, Some(a)), (_, Some(b))) if a != b => {
            return Err(AnthropicError::new(
                400,
                "invalid_request_error",
                format!("'output_config.effort' ({a}) and 'reasoning_effort' ({b}) disagree"),
            ));
        }
        ((Some(false), _), _) | (_, (Some(false), _)) => (Some(false), None),
        ((a_et, Some(a)), _) => (a_et, Some(a)),
        (_, (b_et, b)) => (b_et, b),
    };
    let (enable_thinking, reasoning_effort) = match (thinking_enabled, effort_enable_thinking) {
        (Some(false), _) => (Some(false), None),
        (Some(true), Some(false)) => {
            return Err(AnthropicError::new(
                400,
                "invalid_request_error",
                "thinking disabled via 'output_config.effort' or 'reasoning_effort', which conflicts with 'thinking.type' = 'enabled'",
            ));
        }
        (None, Some(false)) => (Some(false), effort_value),
        (et, _) => (et, effort_value),
    };
    let history_policy = parse_anthropic_context_management(object.get("context_management"))?;
    prune_thinking_history(&mut messages, history_policy);

    // Benign metadata fields sent by Claude Code (`metadata`, `betas`,
    // `service_tier`, `cache_control`, `speed`, `container`, `mcp_servers`,
    // `anthropic_version`, and non-effort keys inside `output_config`) are
    // ignored intentionally so coding agents do not fail with 400.

    let estimated_input_tokens = estimate_input_tokens(&messages, &tools);

    Ok(AnthropicRequest {
        model,
        messages,
        max_tokens,
        temperature,
        top_p,
        top_k,
        stop_sequences,
        stream,
        tools,
        tool_choice,
        enable_thinking,
        reasoning_effort,
        thinking_budget,
        estimated_input_tokens,
        pending_videos,
    })
}

fn parse_max_tokens(
    value: Option<&Value>,
    limits: &Limits,
    required: bool,
) -> Result<usize, AnthropicError> {
    let Some(value) = value else {
        if required {
            return Err(AnthropicError::from_api_error(
                &ApiError::missing_parameter("max_tokens"),
            ));
        }
        return Ok(limits.context);
    };
    let number = value.as_u64().ok_or_else(|| {
        AnthropicError::new(
            400,
            "invalid_request_error",
            "'max_tokens' must be a positive integer",
        )
    })?;
    if number < 1 {
        return Err(AnthropicError::new(
            400,
            "invalid_request_error",
            "'max_tokens' must be at least 1",
        ));
    }
    let number = usize::try_from(number).unwrap_or(usize::MAX);
    // Clamp to server context so coding agents with large default max_tokens
    // (e.g. 16384 or 32000) work seamlessly against smaller --context bounds.
    Ok(number.min(limits.context))
}

fn parse_system(value: Option<&Value>) -> Result<Option<Message>, AnthropicError> {
    let Some(value) = value else {
        return Ok(None);
    };
    match value {
        Value::Null => Ok(None),
        Value::String(text) => {
            if text.is_empty() {
                Ok(None)
            } else {
                Ok(Some(Message {
                    role: Role::System,
                    content: Content::text(text.clone()),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    reasoning_content: None,
                }))
            }
        }
        Value::Array(blocks) => {
            let mut texts = Vec::with_capacity(blocks.len());
            for (idx, block) in blocks.iter().enumerate() {
                let obj = block.as_object().ok_or_else(|| {
                    AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("system[{idx}] must be an object"),
                    )
                })?;
                let kind = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
                    AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("system[{idx}].type must be 'text'"),
                    )
                })?;
                if kind != "text" {
                    return Err(AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("system[{idx}].type = '{kind}' is not supported; use 'text'"),
                    ));
                }
                let text = obj.get("text").and_then(Value::as_str).ok_or_else(|| {
                    AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("system[{idx}].text must be a string"),
                    )
                })?;
                if !text.is_empty() {
                    texts.push(text);
                }
            }
            if texts.is_empty() {
                Ok(None)
            } else {
                Ok(Some(Message {
                    role: Role::System,
                    content: Content::text(texts.join("\n\n")),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    reasoning_content: None,
                }))
            }
        }
        _ => Err(AnthropicError::new(
            400,
            "invalid_request_error",
            "'system' must be a string or an array of text blocks",
        )),
    }
}

fn parse_anthropic_messages(
    value: &Value,
    top_level_system: Option<Message>,
    pending_videos: &mut Vec<PendingVideo>,
) -> Result<Vec<Message>, AnthropicError> {
    let array = value.as_array().ok_or_else(|| {
        AnthropicError::new(400, "invalid_request_error", "'messages' must be an array")
    })?;
    if array.is_empty() {
        return Err(AnthropicError::new(
            400,
            "invalid_request_error",
            "'messages' must contain at least one message",
        ));
    }

    let mut leading_system_texts: Vec<String> = Vec::new();
    if let Some(sys) = top_level_system {
        for part in sys.content.parts() {
            if let ContentPart::Text(t) = part {
                if !t.as_str().is_empty() {
                    leading_system_texts.push(t.as_str().to_string());
                }
            }
        }
    }

    let mut out = Vec::with_capacity(array.len() + 1);
    let mut known_tool_ids: HashSet<String> = HashSet::new();

    for (index, entry) in array.iter().enumerate() {
        let obj = entry.as_object().ok_or_else(|| {
            AnthropicError::new(
                400,
                "invalid_request_error",
                format!("messages[{index}] must be an object"),
            )
        })?;
        let role = obj.get("role").and_then(Value::as_str).ok_or_else(|| {
            AnthropicError::new(
                400,
                "invalid_request_error",
                format!("messages[{index}].role must be a string"),
            )
        })?;
        if !matches!(role, "user" | "assistant" | "system" | "developer") {
            return Err(AnthropicError::new(
                400,
                "invalid_request_error",
                format!(
                    "messages[{index}].role = '{role}' is invalid; use 'user', 'assistant', or 'system'"
                ),
            ));
        }

        let content_val = obj.get("content").ok_or_else(|| {
            AnthropicError::new(
                400,
                "invalid_request_error",
                format!("messages[{index}].content is required"),
            )
        })?;

        if matches!(role, "system" | "developer") {
            let text = parse_system_content_in_message(content_val, index)?;
            if !text.is_empty() {
                if out.is_empty() {
                    // Leading system messages fold into the single leading system turn.
                    leading_system_texts.push(text);
                } else {
                    // Mid-conversation system reminders (for example Claude Code hooks or
                    // context notes) stay in chronological order as a user turn so templates
                    // that require system messages only at index 0 never fail and the
                    // leading radix prefix cache stays intact.
                    out.push(Message {
                        role: Role::User,
                        content: Content::text(text),
                        tool_calls: Vec::new(),
                        tool_call_id: None,
                        reasoning_content: None,
                    });
                }
            }
            continue;
        }

        match content_val {
            Value::String(text) => {
                out.push(Message {
                    role: if role == "user" {
                        Role::User
                    } else {
                        Role::Assistant
                    },
                    content: Content::text(text.clone()),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    reasoning_content: None,
                });
            }
            Value::Array(blocks) => {
                if blocks.is_empty() {
                    return Err(AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("messages[{index}].content must not be empty"),
                    ));
                }
                if role == "assistant" {
                    out.push(parse_assistant_blocks(blocks, index, &mut known_tool_ids)?);
                } else {
                    parse_user_blocks(blocks, index, &known_tool_ids, &mut out, pending_videos)?;
                }
            }
            _ => {
                return Err(AnthropicError::new(
                    400,
                    "invalid_request_error",
                    format!("messages[{index}].content must be a string or an array"),
                ));
            }
        }
    }

    if !leading_system_texts.is_empty() {
        out.insert(
            0,
            Message {
                role: Role::System,
                content: Content::text(leading_system_texts.join("\n\n")),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            },
        );
    }

    Ok(out)
}

fn parse_system_content_in_message(
    content: &Value,
    msg_index: usize,
) -> Result<String, AnthropicError> {
    match content {
        Value::String(text) => Ok(text.clone()),
        Value::Array(blocks) => {
            let mut texts = Vec::new();
            for (block_idx, block) in blocks.iter().enumerate() {
                let obj = block.as_object().ok_or_else(|| {
                    AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("messages[{msg_index}].content[{block_idx}] must be an object"),
                    )
                })?;
                let kind = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
                    AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("messages[{msg_index}].content[{block_idx}].type must be a string"),
                    )
                })?;
                if kind != "text" {
                    return Err(AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!(
                            "messages[{msg_index}].content[{block_idx}].type = '{kind}' is not supported in system messages; use 'text'"
                        ),
                    ));
                }
                let text = obj.get("text").and_then(Value::as_str).ok_or_else(|| {
                    AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("messages[{msg_index}].content[{block_idx}].text must be a string"),
                    )
                })?;
                if !text.is_empty() {
                    texts.push(text);
                }
            }
            Ok(texts.join("\n\n"))
        }
        _ => Err(AnthropicError::new(
            400,
            "invalid_request_error",
            format!("messages[{msg_index}].content must be a string or an array"),
        )),
    }
}

fn parse_assistant_blocks(
    blocks: &[Value],
    msg_index: usize,
    known_tool_ids: &mut HashSet<String>,
) -> Result<Message, AnthropicError> {
    let mut text_parts: Vec<ContentPart> = Vec::new();
    let mut thinking_buf = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();

    for (block_idx, block) in blocks.iter().enumerate() {
        let obj = block.as_object().ok_or_else(|| {
            AnthropicError::new(
                400,
                "invalid_request_error",
                format!("messages[{msg_index}].content[{block_idx}] must be an object"),
            )
        })?;
        let kind = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
            AnthropicError::new(
                400,
                "invalid_request_error",
                format!("messages[{msg_index}].content[{block_idx}].type must be a string"),
            )
        })?;
        match kind {
            "text" => {
                let text = obj.get("text").and_then(Value::as_str).ok_or_else(|| {
                    AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("messages[{msg_index}].content[{block_idx}].text must be a string"),
                    )
                })?;
                if !text.is_empty() {
                    text_parts.push(ContentPart::Text(TextPart::from(text)));
                }
            }
            "thinking" => {
                let thinking = obj.get("thinking").and_then(Value::as_str).ok_or_else(|| {
                    AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!(
                            "messages[{msg_index}].content[{block_idx}].thinking must be a string"
                        ),
                    )
                })?;
                if !thinking.is_empty() {
                    if !thinking_buf.is_empty() {
                        thinking_buf.push('\n');
                    }
                    thinking_buf.push_str(thinking);
                }
            }
            "redacted_thinking" => {
                // Opaque thinking signature block; safe to omit from prompt replay.
            }
            "tool_use" => {
                let id = obj.get("id").and_then(Value::as_str).ok_or_else(|| {
                    AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("messages[{msg_index}].content[{block_idx}].id must be a string"),
                    )
                })?;
                if id.is_empty() {
                    return Err(AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("messages[{msg_index}].content[{block_idx}].id must not be empty"),
                    ));
                }
                let name = obj.get("name").and_then(Value::as_str).ok_or_else(|| {
                    AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("messages[{msg_index}].content[{block_idx}].name must be a string"),
                    )
                })?;
                if name.is_empty() {
                    return Err(AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!(
                            "messages[{msg_index}].content[{block_idx}].name must not be empty"
                        ),
                    ));
                }
                let input = obj.get("input").cloned().unwrap_or_else(|| json!({}));
                if !input.is_object() {
                    return Err(AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!(
                            "messages[{msg_index}].content[{block_idx}].input must be a JSON object"
                        ),
                    ));
                }
                if !known_tool_ids.insert(id.to_string()) {
                    return Err(AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("duplicate tool_use id '{id}'"),
                    ));
                }
                tool_calls.push(ToolCall {
                    id: id.to_string(),
                    name: name.to_string(),
                    arguments: input,
                });
            }
            other => {
                return Err(AnthropicError::new(
                    400,
                    "invalid_request_error",
                    format!(
                        "messages[{msg_index}].content[{block_idx}].type = '{other}' is not supported on assistant messages"
                    ),
                ));
            }
        }
    }

    let content = if text_parts.is_empty() {
        Content::default()
    } else {
        Content::from_parts(text_parts)
    };
    let reasoning_content = (!thinking_buf.is_empty()).then_some(thinking_buf);

    Ok(Message {
        role: Role::Assistant,
        content,
        tool_calls,
        tool_call_id: None,
        reasoning_content,
    })
}

fn parse_user_blocks(
    blocks: &[Value],
    msg_index: usize,
    known_tool_ids: &HashSet<String>,
    out: &mut Vec<Message>,
    pending_videos: &mut Vec<PendingVideo>,
) -> Result<(), AnthropicError> {
    let mut user_parts: Vec<ContentPart> = Vec::new();

    for (block_idx, block) in blocks.iter().enumerate() {
        let obj = block.as_object().ok_or_else(|| {
            AnthropicError::new(
                400,
                "invalid_request_error",
                format!("messages[{msg_index}].content[{block_idx}] must be an object"),
            )
        })?;
        let kind = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
            AnthropicError::new(
                400,
                "invalid_request_error",
                format!("messages[{msg_index}].content[{block_idx}].type must be a string"),
            )
        })?;
        match kind {
            "text" => {
                let text = obj.get("text").and_then(Value::as_str).ok_or_else(|| {
                    AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("messages[{msg_index}].content[{block_idx}].text must be a string"),
                    )
                })?;
                user_parts.push(ContentPart::Text(TextPart::from(text)));
            }
            "image" => {
                let field = format!("messages[{msg_index}].content[{block_idx}].source");
                let source = obj.get("source").ok_or_else(|| {
                    AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("{field} is required"),
                    )
                })?;
                let visual = parse_anthropic_image(source, &field)?;
                user_parts.push(ContentPart::Visual(visual));
            }
            "video" => {
                let field = format!("messages[{msg_index}].content[{block_idx}].source");
                let source = obj.get("source").ok_or_else(|| {
                    AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("{field} is required"),
                    )
                })?;
                let video_source = parse_anthropic_video_source(source, &field)
                    .map_err(|err| AnthropicError::from_api_error(&err))?;
                pending_videos.push(PendingVideo {
                    field,
                    source: video_source,
                });
                user_parts.push(ContentPart::Visual(placeholder_visual_part()));
            }
            "video_url" => {
                let field = format!("messages[{msg_index}].content[{block_idx}].video_url");
                let video_url = obj.get("video_url").ok_or_else(|| {
                    AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("{field} is required"),
                    )
                })?;
                let video_source = parse_video_url_value(video_url, &field)
                    .map_err(|err| AnthropicError::from_api_error(&err))?;
                pending_videos.push(PendingVideo {
                    field,
                    source: video_source,
                });
                user_parts.push(ContentPart::Visual(placeholder_visual_part()));
            }
            "tool_result" => {
                // Flush any user parts accumulated prior to this tool_result
                // only after tool results? Actually in Anthropic user messages
                // tool_result blocks precede follow-up user text. Flushing
                // accumulated user parts first if any keeps exact block order.
                if !user_parts.is_empty() {
                    out.push(Message {
                        role: Role::User,
                        content: Content::from_parts(std::mem::take(&mut user_parts)),
                        tool_calls: Vec::new(),
                        tool_call_id: None,
                        reasoning_content: None,
                    });
                }
                let tool_use_id = obj
                    .get("tool_use_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        AnthropicError::new(
                            400,
                            "invalid_request_error",
                            format!(
                                "messages[{msg_index}].content[{block_idx}].tool_use_id must be a string"
                            ),
                        )
                    })?;
                if tool_use_id.is_empty() || !known_tool_ids.contains(tool_use_id) {
                    return Err(AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!(
                            "messages[{msg_index}].content[{block_idx}].tool_use_id '{tool_use_id}' does not match a prior tool_use"
                        ),
                    ));
                }
                let content = parse_tool_result_content(
                    obj.get("content"),
                    &format!("messages[{msg_index}].content[{block_idx}].content"),
                )?;
                out.push(Message {
                    role: Role::Tool,
                    content,
                    tool_calls: Vec::new(),
                    tool_call_id: Some(tool_use_id.to_string()),
                    reasoning_content: None,
                });
            }
            other => {
                return Err(AnthropicError::new(
                    400,
                    "invalid_request_error",
                    format!(
                        "messages[{msg_index}].content[{block_idx}].type = '{other}' is not supported on user messages"
                    ),
                ));
            }
        }
    }

    if !user_parts.is_empty() {
        out.push(Message {
            role: Role::User,
            content: Content::from_parts(user_parts),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        });
    }

    Ok(())
}

fn parse_tool_result_content(
    value: Option<&Value>,
    field: &str,
) -> Result<Content, AnthropicError> {
    let Some(value) = value else {
        return Ok(Content::text(""));
    };
    match value {
        Value::Null => Ok(Content::text("")),
        Value::String(text) => Ok(Content::text(text.clone())),
        Value::Array(items) => {
            if items.is_empty() {
                return Ok(Content::text(""));
            }
            let mut parts = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let obj = item.as_object().ok_or_else(|| {
                    AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("{field}[{idx}] must be an object"),
                    )
                })?;
                let kind = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
                    AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("{field}[{idx}].type must be a string"),
                    )
                })?;
                match kind {
                    "text" => {
                        let text = obj.get("text").and_then(Value::as_str).ok_or_else(|| {
                            AnthropicError::new(
                                400,
                                "invalid_request_error",
                                format!("{field}[{idx}].text must be a string"),
                            )
                        })?;
                        parts.push(ContentPart::Text(TextPart::from(text)));
                    }
                    "image" => {
                        let src_field = format!("{field}[{idx}].source");
                        let source = obj.get("source").ok_or_else(|| {
                            AnthropicError::new(
                                400,
                                "invalid_request_error",
                                format!("{src_field} is required"),
                            )
                        })?;
                        parts.push(ContentPart::Visual(parse_anthropic_image(
                            source, &src_field,
                        )?));
                    }
                    other => {
                        return Err(AnthropicError::new(
                            400,
                            "invalid_request_error",
                            format!("{field}[{idx}].type = '{other}' is not supported"),
                        ));
                    }
                }
            }
            Ok(Content::from_parts(parts))
        }
        _ => Err(AnthropicError::new(
            400,
            "invalid_request_error",
            format!("{field} must be a string or array"),
        )),
    }
}

fn parse_anthropic_image(value: &Value, field: &str) -> Result<VisualPart, AnthropicError> {
    let obj = value.as_object().ok_or_else(|| {
        AnthropicError::new(
            400,
            "invalid_request_error",
            format!("{field} must be an object"),
        )
    })?;
    let kind = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
        AnthropicError::new(
            400,
            "invalid_request_error",
            format!("{field}.type must be a string"),
        )
    })?;
    let source = match kind {
        "base64" => {
            let media_type = obj
                .get("media_type")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("{field}.media_type must be a string"),
                    )
                })?;
            if !matches!(media_type, "image/jpeg" | "image/png" | "image/webp") {
                return Err(AnthropicError::new(
                    400,
                    "invalid_request_error",
                    format!("{field}.media_type '{media_type}' is not supported"),
                ));
            }
            let data = obj.get("data").and_then(Value::as_str).ok_or_else(|| {
                AnthropicError::new(
                    400,
                    "invalid_request_error",
                    format!("{field}.data must be a base64 string"),
                )
            })?;
            if data.is_empty() {
                return Err(AnthropicError::new(
                    400,
                    "invalid_request_error",
                    format!("{field}.data must not be empty"),
                ));
            }
            let bytes = base64_decode(data).map_err(|err| {
                AnthropicError::new(
                    400,
                    "invalid_request_error",
                    format!("{field}.data base64 decode failed: {err}"),
                )
            })?;
            VisualSource::Inline(bytes)
        }
        "url" => {
            let url = obj.get("url").and_then(Value::as_str).ok_or_else(|| {
                AnthropicError::new(
                    400,
                    "invalid_request_error",
                    format!("{field}.url must be a string"),
                )
            })?;
            if !(url.starts_with("http://") || url.starts_with("https://")) {
                return Err(AnthropicError::new(
                    400,
                    "invalid_request_error",
                    format!("{field}.url must be an http(s) URL"),
                ));
            }
            VisualSource::Reference(url.to_string())
        }
        other => {
            return Err(AnthropicError::new(
                400,
                "invalid_request_error",
                format!("{field}.type = '{other}' is not supported; use 'base64' or 'url'"),
            ));
        }
    };
    Ok(VisualPart {
        kind: VisualKind::Image,
        frames: vec![RawFrame {
            seconds: 0.0,
            source,
        }],
    })
}

fn parse_anthropic_tools(value: &Value) -> Result<Vec<ToolSpec>, AnthropicError> {
    let array = value.as_array().ok_or_else(|| {
        AnthropicError::new(400, "invalid_request_error", "'tools' must be an array")
    })?;
    let mut tools = Vec::with_capacity(array.len());
    for (index, entry) in array.iter().enumerate() {
        let obj = entry.as_object().ok_or_else(|| {
            AnthropicError::new(
                400,
                "invalid_request_error",
                format!("tools[{index}] must be an object"),
            )
        })?;
        let name = obj.get("name").and_then(Value::as_str).ok_or_else(|| {
            AnthropicError::new(
                400,
                "invalid_request_error",
                format!("tools[{index}].name must be a string"),
            )
        })?;
        if name.is_empty() {
            return Err(AnthropicError::new(
                400,
                "invalid_request_error",
                format!("tools[{index}].name must not be empty"),
            ));
        }
        if tools.iter().any(|tool: &ToolSpec| tool.name == name) {
            return Err(AnthropicError::new(
                400,
                "invalid_request_error",
                format!("tool '{name}' is defined more than once"),
            ));
        }
        let description = match obj.get("description") {
            None | Some(Value::Null) => None,
            Some(val) => Some(
                val.as_str()
                    .ok_or_else(|| {
                        AnthropicError::new(
                            400,
                            "invalid_request_error",
                            format!("tools[{index}].description must be a string"),
                        )
                    })?
                    .to_string(),
            ),
        };
        let parameters = match obj.get("input_schema") {
            None | Some(Value::Null) => None,
            Some(val) => {
                if !val.is_object() {
                    return Err(AnthropicError::new(
                        400,
                        "invalid_request_error",
                        format!("tools[{index}].input_schema must be a JSON object"),
                    ));
                }
                Some(val.clone())
            }
        };
        tools.push(ToolSpec {
            name: name.to_string(),
            description,
            parameters,
        });
    }
    Ok(tools)
}

fn parse_anthropic_tool_choice(
    value: &Value,
    tools: &[ToolSpec],
) -> Result<ResolvedToolChoice, AnthropicError> {
    let obj = value.as_object().ok_or_else(|| {
        AnthropicError::new(
            400,
            "invalid_request_error",
            "'tool_choice' must be an object",
        )
    })?;
    let kind = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
        AnthropicError::new(
            400,
            "invalid_request_error",
            "'tool_choice.type' must be a string",
        )
    })?;
    match kind {
        "auto" => Ok(ResolvedToolChoice::Auto),
        "none" => Ok(ResolvedToolChoice::None),
        "any" => require_tools(tools, ResolvedToolChoice::Required)
            .map_err(|err| AnthropicError::from_api_error(&err)),
        "tool" => {
            let name = obj.get("name").and_then(Value::as_str).ok_or_else(|| {
                AnthropicError::new(
                    400,
                    "invalid_request_error",
                    "'tool_choice.name' must be a string",
                )
            })?;
            if !tools.iter().any(|tool| tool.name == name) {
                return Err(AnthropicError::new(
                    400,
                    "invalid_request_error",
                    format!("tool '{name}' is not defined in tools"),
                ));
            }
            Ok(ResolvedToolChoice::Named(name.to_string()))
        }
        other => Err(AnthropicError::new(
            400,
            "invalid_request_error",
            format!("'tool_choice.type' = '{other}' is not valid; use auto, any, tool or none"),
        )),
    }
}

fn parse_thinking(value: Option<&Value>) -> Result<(Option<bool>, Option<usize>), AnthropicError> {
    let Some(value) = value else {
        return Ok((None, None));
    };
    if value.is_null() {
        return Ok((None, None));
    }
    let obj = value.as_object().ok_or_else(|| {
        AnthropicError::new(400, "invalid_request_error", "'thinking' must be an object")
    })?;
    let kind = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
        AnthropicError::new(
            400,
            "invalid_request_error",
            "'thinking.type' must be a string",
        )
    })?;
    match kind {
        "enabled" => {
            let budget_tokens = match obj.get("budget_tokens") {
                None => None,
                Some(budget) => {
                    let n = budget.as_u64().ok_or_else(|| {
                        AnthropicError::new(
                            400,
                            "invalid_request_error",
                            "'thinking.budget_tokens' must be a positive integer",
                        )
                    })?;
                    if n < 1 {
                        return Err(AnthropicError::new(
                            400,
                            "invalid_request_error",
                            "'thinking.budget_tokens' must be at least 1",
                        ));
                    }
                    let parsed = usize::try_from(n).map_err(|_| {
                        AnthropicError::new(
                            400,
                            "invalid_request_error",
                            "'thinking.budget_tokens' is out of range",
                        )
                    })?;
                    Some(parsed)
                }
            };
            Ok((Some(true), budget_tokens))
        }
        "disabled" => Ok((Some(false), None)),
        "adaptive" => Ok((None, None)),
        other => Err(AnthropicError::new(
            400,
            "invalid_request_error",
            format!(
                "'thinking.type' = '{other}' is not supported; use enabled, disabled or adaptive"
            ),
        )),
    }
}

fn parse_anthropic_effort_value(
    value: Option<&Value>,
    param: &str,
    anthropic_mode: bool,
    output_format: crate::parsers::OutputFormat,
) -> Result<(Option<bool>, Option<String>), AnthropicError> {
    let Some(effort_val) = value else {
        return Ok((None, None));
    };
    if effort_val.is_null() {
        return Ok((None, None));
    }
    output_format
        .normalize_reasoning_effort_value(
            effort_val,
            param,
            anthropic_mode,
            crate::parsers::EffortValidationPolicy::TolerateUnknownNonNumericOnLegacy,
        )
        .map(|(et, norm)| (et, norm.map(str::to_string)))
        .map_err(|detail| AnthropicError::new(400, "invalid_request_error", detail))
}

fn parse_output_config_effort(
    value: Option<&Value>,
    output_format: crate::parsers::OutputFormat,
) -> Result<(Option<bool>, Option<String>), AnthropicError> {
    let Some(value) = value else {
        return Ok((None, None));
    };
    if value.is_null() {
        return Ok((None, None));
    }
    let obj = value.as_object().ok_or_else(|| {
        AnthropicError::new(
            400,
            "invalid_request_error",
            "'output_config' must be an object",
        )
    })?;
    parse_anthropic_effort_value(
        obj.get("effort"),
        "output_config.effort",
        true,
        output_format,
    )
}

/// Deterministic, tokenizer- and video-decoder-free input token estimate for
/// `/v1/messages/count_tokens` and `message_start` SSE usage headers.
///
/// Counts UTF-8 bytes across message roles/content/tool calls and tool schemas at
/// ~4 bytes per token plus small framing overhead per message and tool. Pending
/// video placeholders are counted as a fast lower-bound proxy (`256` tokens per
/// video) without running out-of-process AVFoundation decoding.
pub fn estimate_input_tokens(messages: &[Message], tools: &[ToolSpec]) -> u64 {
    let mut bytes = 0usize;
    let mut overhead = 3usize;
    for msg in messages {
        overhead += 4;
        for part in msg.content.parts() {
            match part {
                ContentPart::Text(text) => bytes += text.as_str().len(),
                ContentPart::Visual(visual) => {
                    // Fixed per-frame visual token proxy when no tokenizer is exposed
                    // (a pending video placeholder before decode counts as at least 1 frame).
                    overhead += visual.frames.len().max(1) * 256;
                }
            }
        }
        if let Some(reasoning) = &msg.reasoning_content {
            bytes += reasoning.len();
        }
        for call in &msg.tool_calls {
            overhead += 6;
            bytes += call.name.len() + call.arguments.to_string().len();
        }
    }
    for tool in tools {
        overhead += 8;
        bytes += tool.name.len();
        if let Some(desc) = &tool.description {
            bytes += desc.len();
        }
        if let Some(params) = &tool.parameters {
            bytes += params.to_string().len();
        }
    }
    (bytes.div_ceil(4) + overhead).max(1) as u64
}

pub fn message_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let serial = COUNTER.fetch_add(1, Ordering::Relaxed) & 0xff_ffff;
    format!("msg_{nanos:016x}{serial:06x}")
}

fn anthropic_tool_id(raw_id: &str) -> String {
    if raw_id.starts_with("toolu_") {
        raw_id.to_string()
    } else if let Some(rest) = raw_id.strip_prefix("call_") {
        format!("toolu_{rest}")
    } else {
        format!("toolu_{raw_id}")
    }
}

fn stop_reason_str(stop: CompletionStop) -> &'static str {
    match stop {
        CompletionStop::Stop => "end_turn",
        CompletionStop::Length => "max_tokens",
        CompletionStop::ToolCalls => "tool_use",
    }
}

fn tool_call_parts(call: &Value) -> (String, String, Value) {
    let raw_id = call["id"].as_str().unwrap_or("call_0");
    let id = anthropic_tool_id(raw_id);
    let name = call["function"]["name"].as_str().unwrap_or("").to_string();
    let args_str = call["function"]["arguments"].as_str().unwrap_or("{}");
    let input = serde_json::from_str::<Value>(args_str).unwrap_or_else(|_| json!({}));
    (id, name, input)
}

fn usage_json(usage: &Usage) -> Value {
    let cache_read_input_tokens = usage.cached_tokens.min(usage.prompt_tokens);
    let cache_creation_input_tokens = usage
        .cache_creation_tokens
        .min(usage.prompt_tokens.saturating_sub(cache_read_input_tokens));
    let input_tokens = usage
        .prompt_tokens
        .saturating_sub(cache_read_input_tokens + cache_creation_input_tokens);
    json!({
        "input_tokens": input_tokens,
        "cache_creation_input_tokens": cache_creation_input_tokens,
        "cache_read_input_tokens": cache_read_input_tokens,
        "output_tokens": usage.completion_tokens,
    })
}

/// Render a non-streaming Anthropic Message JSON response.
pub fn message_json(
    id: &str,
    model: &str,
    message: &AssistantMessage,
    stop: CompletionStop,
    usage: &Usage,
) -> String {
    let mut content: Vec<Value> = Vec::new();
    if let Some(reasoning) = &message.reasoning_content {
        if !reasoning.is_empty() {
            content.push(json!({
                "type": "thinking",
                "thinking": reasoning,
            }));
        }
    }
    if !message.content.is_empty() || (content.is_empty() && message.tool_calls.is_empty()) {
        content.push(json!({
            "type": "text",
            "text": message.content,
        }));
    }
    for call in &message.tool_calls {
        let (call_id, name, input) = tool_call_parts(call);
        content.push(json!({
            "type": "tool_use",
            "id": call_id,
            "name": name,
            "input": input,
        }));
    }

    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason_str(stop),
        "stop_sequence": Value::Null,
        "usage": usage_json(usage),
    })
    .to_string()
}

/// Map an engine failure emitted mid-collection to an Anthropic HTTP error.
pub fn failure_to_anthropic_error(
    kind: Option<EngineErrorKind>,
    code: &'static str,
    message: String,
) -> AnthropicError {
    match kind {
        Some(EngineErrorKind::PromptTooLong) => AnthropicError::prompt_too_long(&message),
        Some(EngineErrorKind::InvalidRequest | EngineErrorKind::Unsupported) => {
            AnthropicError::new(400, "invalid_request_error", message)
        }
        _ => {
            let _ = code;
            AnthropicError::new(500, "api_error", message)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveBlock {
    Thinking(usize),
    Text(usize),
}

/// Stateful converter from internal [`StreamItem`]s into Anthropic SSE events.
pub(crate) struct AnthropicSseState {
    id: String,
    model: String,
    estimated_input_tokens: u64,
    next_index: usize,
    active_block: Option<ActiveBlock>,
}

impl AnthropicSseState {
    pub fn new(id: String, model: String, estimated_input_tokens: u64) -> Self {
        Self {
            id,
            model,
            estimated_input_tokens,
            next_index: 0,
            active_block: None,
        }
    }

    fn close_active(&mut self, out: &mut VecDeque<Event>) {
        if let Some(block) = self.active_block.take() {
            let index = match block {
                ActiveBlock::Thinking(idx) | ActiveBlock::Text(idx) => idx,
            };
            out.push_back(sse_event(
                "content_block_stop",
                &json!({
                    "type": "content_block_stop",
                    "index": index,
                }),
            ));
        }
    }

    pub fn on_item(&mut self, item: StreamItem, out: &mut VecDeque<Event>, ended: &mut bool) {
        match item {
            StreamItem::Role => {
                out.push_back(sse_event(
                    "message_start",
                    &json!({
                        "type": "message_start",
                        "message": {
                            "id": self.id,
                            "type": "message",
                            "role": "assistant",
                            "content": [],
                            "model": self.model,
                            "stop_reason": Value::Null,
                            "stop_sequence": Value::Null,
                            "usage": {
                                "input_tokens": self.estimated_input_tokens,
                                "cache_creation_input_tokens": 0,
                                "cache_read_input_tokens": 0,
                                "output_tokens": 0,
                            }
                        }
                    }),
                ));
            }
            StreamItem::Reasoning(text) => {
                let idx = match self.active_block {
                    Some(ActiveBlock::Thinking(idx)) => idx,
                    _ => {
                        self.close_active(out);
                        let idx = self.next_index;
                        self.next_index += 1;
                        self.active_block = Some(ActiveBlock::Thinking(idx));
                        out.push_back(sse_event(
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {
                                    "type": "thinking",
                                    "thinking": "",
                                }
                            }),
                        ));
                        idx
                    }
                };
                out.push_back(sse_event(
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {
                            "type": "thinking_delta",
                            "thinking": text,
                        }
                    }),
                ));
            }
            StreamItem::Content(text) => {
                let idx = match self.active_block {
                    Some(ActiveBlock::Text(idx)) => idx,
                    _ => {
                        self.close_active(out);
                        let idx = self.next_index;
                        self.next_index += 1;
                        self.active_block = Some(ActiveBlock::Text(idx));
                        out.push_back(sse_event(
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {
                                    "type": "text",
                                    "text": "",
                                }
                            }),
                        ));
                        idx
                    }
                };
                out.push_back(sse_event(
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {
                            "type": "text_delta",
                            "text": text,
                        }
                    }),
                ));
            }
            StreamItem::ToolCall(call) => {
                self.close_active(out);
                let idx = self.next_index;
                self.next_index += 1;
                let (call_id, name, _input) = tool_call_parts(&call);
                let raw_args = call["function"]["arguments"].as_str().unwrap_or("{}");
                out.push_back(sse_event(
                    "content_block_start",
                    &json!({
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": call_id,
                            "name": name,
                            "input": Map::new(),
                        }
                    }),
                ));
                out.push_back(sse_event(
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": raw_args,
                        }
                    }),
                ));
                out.push_back(sse_event(
                    "content_block_stop",
                    &json!({
                        "type": "content_block_stop",
                        "index": idx,
                    }),
                ));
            }
            StreamItem::Finished { stop, usage, .. } => {
                self.close_active(out);
                out.push_back(sse_event(
                    "message_delta",
                    &json!({
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": stop_reason_str(stop),
                            "stop_sequence": Value::Null,
                        },
                        "usage": usage_json(&usage),
                    }),
                ));
                out.push_back(sse_event(
                    "message_stop",
                    &json!({ "type": "message_stop" }),
                ));
                *ended = true;
            }
            StreamItem::Failed {
                kind,
                code,
                message,
            } => {
                self.close_active(out);
                let err = failure_to_anthropic_error(kind, code, message);
                out.push_back(sse_event(
                    "error",
                    &json!({
                        "type": "error",
                        "error": {
                            "type": err.error_type,
                            "message": err.message,
                        }
                    }),
                ));
                *ended = true;
            }
            StreamItem::Shutdown => {
                self.close_active(out);
                out.push_back(sse_event(
                    "error",
                    &json!({
                        "type": "error",
                        "error": {
                            "type": "overloaded_error",
                            "message": "The server is shutting down.",
                        }
                    }),
                ));
                *ended = true;
            }
            StreamItem::Done => {
                *ended = true;
            }
        }
    }
}

impl crate::api::SseMapper for AnthropicSseState {
    fn on_item(&mut self, item: StreamItem, out: &mut VecDeque<Event>, ended: &mut bool) {
        self.on_item(item, out, ended);
    }
}

fn sse_event(name: &str, data: &Value) -> Event {
    Event::default().event(name).data(data.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_partitions_input_and_cache_tokens_across_cold_write_and_partial_hit() {
        let cases = [
            // Cold miss
            (Usage::new(120, 10), 120, 0, 0),
            // Cache write (cold miss that wrote 96 tokens into cache)
            (Usage::new(120, 10).with_cache(0, 96), 24, 96, 0),
            // Partial cache hit (64 read + 64 newly written out of 140 total)
            (Usage::new(140, 15).with_cache(64, 64), 12, 64, 64),
            // Full prefix cache hit (all reusable tokens read, 0 created)
            (Usage::new(100, 8).with_cache(96, 0), 4, 0, 96),
        ];

        for (usage, expected_input, expected_creation, expected_read) in cases {
            let msg = message_json(
                "msg_1",
                "m",
                &AssistantMessage {
                    content: "ok".into(),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                },
                CompletionStop::Stop,
                &usage,
            );
            let parsed: Value = serde_json::from_str(&msg).unwrap();
            let u = &parsed["usage"];
            assert_eq!(u["input_tokens"], expected_input);
            assert_eq!(u["cache_creation_input_tokens"], expected_creation);
            assert_eq!(u["cache_read_input_tokens"], expected_read);
            assert_eq!(u["output_tokens"], usage.completion_tokens);
            assert_eq!(
                u["input_tokens"].as_u64().unwrap()
                    + u["cache_creation_input_tokens"].as_u64().unwrap()
                    + u["cache_read_input_tokens"].as_u64().unwrap(),
                usage.prompt_tokens as u64
            );
        }
    }

    #[test]
    fn anthropic_thinking_budget_and_context_management_prune_history() {
        let limits = Limits::default();
        let make_body = |extra: &str| {
            format!(
                r#"{{
                    "model": "m",
                    "max_tokens": 128,
                    {extra}
                    "messages": [
                        {{"role": "user", "content": "q1"}},
                        {{"role": "assistant", "content": [{{"type": "thinking", "thinking": "t1"}}, {{"type": "text", "text": "a1"}}]}},
                        {{"role": "user", "content": "q2"}},
                        {{"role": "assistant", "content": [{{"type": "thinking", "thinking": "t2"}}, {{"type": "text", "text": "a2"}}]}},
                        {{"role": "user", "content": "q3"}}
                    ]
                }}"#
            )
        };

        // Budget + default clear_thinking_20251015 (keep last 1 assistant turn).
        let req = parse_messages_request(
            make_body(r#""thinking":{"type":"enabled","budget_tokens":32},"context_management":{"edits":[{"type":"clear_thinking_20251015"}]},"#).as_bytes(),
            "m",
            &limits,
        )
        .unwrap();
        assert_eq!(req.enable_thinking, Some(true));
        assert_eq!(req.thinking_budget, Some(32));
        assert_eq!(req.messages[1].reasoning_content, None);
        assert_eq!(req.messages[3].reasoning_content.as_deref(), Some("t2"));

        // keep: "all" preserves all turns.
        let req_all = parse_messages_request(
            make_body(r#""context_management":{"edits":[{"type":"clear_thinking_20251015","keep":"all"}]},"#).as_bytes(),
            "m",
            &limits,
        )
        .unwrap();
        assert_eq!(req_all.messages[1].reasoning_content.as_deref(), Some("t1"));
        assert_eq!(req_all.messages[3].reasoning_content.as_deref(), Some("t2"));

        // keep: thinking_turns value 0 clears all prior turns.
        let req_zero = parse_messages_request(
            make_body(r#""context_management":{"edits":[{"type":"clear_thinking_20251015","keep":{"type":"thinking_turns","value":0}}]},"#).as_bytes(),
            "m",
            &limits,
        )
        .unwrap();
        assert_eq!(req_zero.messages[1].reasoning_content, None);
        assert_eq!(req_zero.messages[3].reasoning_content, None);

        // keep: thinking_turns value 2 keeps both.
        let req_two = parse_messages_request(
            make_body(r#""context_management":{"edits":[{"type":"clear_thinking_20251015","keep":{"type":"thinking_turns","value":2}}]},"#).as_bytes(),
            "m",
            &limits,
        )
        .unwrap();
        assert_eq!(req_two.messages[1].reasoning_content.as_deref(), Some("t1"));
        assert_eq!(req_two.messages[3].reasoning_content.as_deref(), Some("t2"));

        // thinking.budget_tokens = 0 is rejected with 400.
        let bad_budget = parse_messages_request(
            make_body(r#""thinking":{"type":"enabled","budget_tokens":0},"#).as_bytes(),
            "m",
            &limits,
        )
        .unwrap_err();
        assert_eq!(bad_budget.status, 400);
    }

    #[test]
    fn anthropic_parses_output_config_effort_across_formats() {
        let limits = Limits::default();
        let make = |extra: &str| {
            format!(
                r#"{{"model":"m","max_tokens":128,{extra}"messages":[{{"role":"user","content":"hi"}}]}}"#
            )
        };

        // QwenXml maps standard Anthropic efforts (`low`/`medium`/`high`/`max`).
        let high = parse_messages_request(
            make(r#""thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"#).as_bytes(),
            "m",
            &limits,
        )
        .unwrap();
        assert_eq!(high.reasoning_effort.as_deref(), Some("xhigh"));
        assert_eq!(
            high.into_generate().reasoning_effort.as_deref(),
            Some("xhigh")
        );

        let low = parse_messages_request(
            make(r#""output_config":{"effort":"low","format":{"type":"json_schema"}},"#).as_bytes(),
            "m",
            &limits,
        )
        .unwrap();
        assert_eq!(low.reasoning_effort.as_deref(), Some("low"));

        // Hy4Opensource preserves distinct native `high` vs `max`.
        let hy4_high = parse_messages_request_for_format(
            make(r#""output_config":{"effort":"high"},"#).as_bytes(),
            "m",
            &limits,
            crate::parsers::OutputFormat::Hy4Opensource,
        )
        .unwrap();
        assert_eq!(hy4_high.reasoning_effort.as_deref(), Some("high"));
        let hy4_max = parse_messages_request_for_format(
            make(r#""output_config":{"effort":"max"},"#).as_bytes(),
            "m",
            &limits,
            crate::parsers::OutputFormat::Hy4Opensource,
        )
        .unwrap();
        assert_eq!(hy4_max.reasoning_effort.as_deref(), Some("max"));

        // Explicit `thinking.type: disabled` overrides effort.
        let disabled = parse_messages_request(
            make(r#""thinking":{"type":"disabled"},"output_config":{"effort":"high"},"#).as_bytes(),
            "m",
            &limits,
        )
        .unwrap();
        assert_eq!(disabled.enable_thinking, Some(false));
        assert_eq!(disabled.reasoning_effort, None);

        // `output_config.effort: none` conflicts with `thinking.type: enabled`.
        let conflict = parse_messages_request(
            make(r#""thinking":{"type":"enabled","budget_tokens":64},"output_config":{"effort":"none"},"#).as_bytes(),
            "m",
            &limits,
        )
        .unwrap_err();
        assert_eq!(conflict.status, 400);

        // Non-string effort returns 400.
        let bad_type = parse_messages_request(
            make(r#""output_config":{"effort":123},"#).as_bytes(),
            "m",
            &limits,
        )
        .unwrap_err();
        assert_eq!(bad_type.status, 400);
    }

    #[test]
    fn accepts_leading_and_mid_conversation_system_messages() {
        let limits = Limits::default();
        // Leading system message in `messages` merges with top-level `system`, while
        // mid-conversation `role: "system"` stays in chronological order as `Role::User`
        // so strict leading-system Jinja templates and prefix caching both work.
        let body = json!({
            "model": "model",
            "max_tokens": 64,
            "system": "Top system.",
            "messages": [
                {"role": "system", "content": "Leading message system."},
                {"role": "user", "content": "Hello"},
                {"role": "system", "content": [{"type": "text", "text": "<system-reminder>Check tests</system-reminder>"}]},
                {"role": "assistant", "content": "Hi"},
                {"role": "developer", "content": "Keep answers short."},
                {"role": "user", "content": "Continue"}
            ]
        })
        .to_string();

        let req = parse_messages_request(body.as_bytes(), "model", &limits).unwrap();
        assert_eq!(req.messages.len(), 6);
        assert_eq!(req.messages[0].role, Role::System);
        assert_eq!(
            req.messages[0].content,
            Content::text("Top system.\n\nLeading message system.")
        );
        assert_eq!(req.messages[1].role, Role::User);
        assert_eq!(req.messages[1].content, Content::text("Hello"));
        assert_eq!(req.messages[2].role, Role::User);
        assert_eq!(
            req.messages[2].content,
            Content::text("<system-reminder>Check tests</system-reminder>")
        );
        assert_eq!(req.messages[3].role, Role::Assistant);
        assert_eq!(req.messages[4].role, Role::User);
        assert_eq!(
            req.messages[4].content,
            Content::text("Keep answers short.")
        );
        assert_eq!(req.messages[5].role, Role::User);
        assert_eq!(req.messages[5].content, Content::text("Continue"));

        // Unknown roles still return 400.
        let bad_role = json!({
            "model": "model",
            "max_tokens": 64,
            "messages": [{"role": "tool", "content": "nope"}]
        })
        .to_string();
        let err = parse_messages_request(bad_role.as_bytes(), "model", &limits).unwrap_err();
        assert_eq!(err.status, 400);
    }

    #[test]
    fn anthropic_deepseek_v4_numeric_and_alias_effort() {
        let limits = Limits::default();
        let parse_ds = |extra: &str| {
            let body = format!(
                r#"{{"model":"m","max_tokens":128,{extra}"messages":[{{"role":"user","content":"hi"}}]}}"#
            );
            parse_messages_request_for_format(
                body.as_bytes(),
                "m",
                &limits,
                crate::parsers::OutputFormat::DeepSeekV4,
            )
        };

        for (raw, exp_et, exp_effort) in [
            ("50", None, Some("50")),
            ("\"75\"", None, Some("75")),
            ("\"low\"", None, Some("25")),
            ("\"medium\"", None, Some("50")),
            ("\"high\"", None, Some("75")),
            ("\"xhigh\"", None, Some("90")),
            ("\"max\"", None, Some("100")),
            ("0", Some(false), None),
            ("\"off\"", Some(false), None),
            ("\"none\"", Some(false), None),
        ] {
            let req = parse_ds(&format!(r#""output_config":{{"effort":{raw}}},"#)).unwrap();
            assert_eq!(req.enable_thinking, exp_et, "raw={raw}");
            assert_eq!(req.reasoning_effort.as_deref(), exp_effort, "raw={raw}");
        }

        // Top-level `reasoning_effort` works alongside `output_config.effort`.
        let top_only = parse_ds(r#""reasoning_effort":60,"#).unwrap();
        assert_eq!(top_only.reasoning_effort.as_deref(), Some("60"));
        assert_eq!(top_only.enable_thinking, None);

        let top_zero = parse_ds(r#""reasoning_effort":0,"#).unwrap();
        assert_eq!(top_zero.enable_thinking, Some(false));
        assert_eq!(top_zero.reasoning_effort, None);

        // Conflicts return 400.
        let conflict_thinking = parse_ds(
            r#""thinking":{"type":"enabled","budget_tokens":64},"output_config":{"effort":0},"#,
        )
        .unwrap_err();
        assert_eq!(conflict_thinking.status, 400);

        let conflict_both =
            parse_ds(r#""output_config":{"effort":25},"reasoning_effort":75,"#).unwrap_err();
        assert_eq!(conflict_both.status, 400);

        // `thinking.type: disabled` overrides effort.
        let disabled =
            parse_ds(r#""thinking":{"type":"disabled"},"output_config":{"effort":50},"#).unwrap();
        assert_eq!(disabled.enable_thinking, Some(false));
        assert_eq!(disabled.reasoning_effort, None);

        // Invalid values return 400.
        for bad in [
            "50.5",
            "50.0",
            "\"50.5\"",
            "-1",
            "\"-1\"",
            "101",
            "\"101\"",
            "true",
            "[]",
            "\"turbo\"",
        ] {
            let err = parse_ds(&format!(r#""output_config":{{"effort":{bad}}},"#)).unwrap_err();
            assert_eq!(err.status, 400, "bad={bad}");
        }

        // Non-DeepSeekV4 formats reject numeric string and integer efforts.
        for val in ["50", "\"50\""] {
            let body = format!(
                r#"{{"model":"m","max_tokens":128,"output_config":{{"effort":{val}}},"messages":[{{"role":"user","content":"hi"}}]}}"#
            );
            let err = parse_messages_request_for_format(
                body.as_bytes(),
                "m",
                &limits,
                crate::parsers::OutputFormat::QwenXml,
            )
            .unwrap_err();
            assert_eq!(err.status, 400, "val={val}");
        }
    }
}
