//! Stateless OpenAI Responses API (`/v1/responses`).
//!
//! Translates Responses API request payloads (`instructions`, string or
//! structured-item `input`, flat `tools`, `max_output_tokens`) into
//! [`crate::engine::GenerateParams`], explicitly rejects stateful
//! `previous_response_id`, and renders Response JSON and SSE event streams.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::response::sse::Event;
use serde_json::{json, Value};

use crate::api::StreamItem;
use crate::engine::{
    Content, ContentPart, EngineErrorKind, GenerateParams, Message, RawFrame, Role,
    SamplingOverrides, TextPart, ToolCall, ToolChoiceDirective, ToolSpec, Usage, VisualKind,
    VisualPart,
};
use crate::error::ApiError;
use crate::protocol::{
    integer_u32, parse_image_url, require_tools, sampling_number, string_field, AssistantMessage,
    CompletionStop, ResolvedToolChoice,
};
use crate::thinking::{
    merge_non_conflicting_usize, parse_optional_bool, parse_optional_non_negative_usize,
    prune_thinking_history, resolve_effective_enable_thinking, ThinkingHistoryPolicy,
};
use crate::Limits;

/// A validated stateless OpenAI `/v1/responses` request.
#[derive(Debug, Clone)]
pub struct ResponsesRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub max_output_tokens: usize,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub stream: bool,
    pub tools: Vec<ToolSpec>,
    pub tool_choice: ResolvedToolChoice,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub thinking_budget: Option<usize>,
    pub preserve_thinking: Option<bool>,
}

impl ResponsesRequest {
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

    pub fn into_generate(mut self) -> GenerateParams {
        let tools = self.filtered_tools();
        if self.preserve_thinking == Some(false) {
            prune_thinking_history(&mut self.messages, ThinkingHistoryPolicy::ClearAll);
        }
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
                ..SamplingOverrides::default()
            },
            max_tokens: self.max_output_tokens,
            stop: Vec::new(),
            seed: None,
            tools,
            tool_choice,
            enable_thinking: resolve_effective_enable_thinking(
                self.enable_thinking,
                self.thinking_budget,
            ),
            reasoning_effort: self.reasoning_effort,
            thinking_budget: self.thinking_budget,
            ignore_eos: false,
        }
    }
}

/// Parse and validate a stateless OpenAI `POST /v1/responses` request.
pub fn parse_responses_request(
    body: &[u8],
    served_model: &str,
    limits: &Limits,
) -> Result<ResponsesRequest, ApiError> {
    parse_responses_request_for_format(
        body,
        served_model,
        limits,
        crate::parsers::OutputFormat::QwenXml,
    )
}

/// Parse and validate a stateless OpenAI `POST /v1/responses` request using the
/// served model's [`crate::parsers::OutputFormat`].
pub fn parse_responses_request_for_format(
    body: &[u8],
    served_model: &str,
    limits: &Limits,
    output_format: crate::parsers::OutputFormat,
) -> Result<ResponsesRequest, ApiError> {
    let document: Value =
        serde_json::from_slice(body).map_err(|err| ApiError::invalid_json(err.to_string()))?;
    let object = document.as_object().ok_or_else(|| {
        ApiError::invalid_value("body", "the request body must be a JSON object".into())
    })?;

    if let Some(prev) = object.get("previous_response_id") {
        if !prev.is_null() {
            return Err(ApiError::unsupported_parameter(
                "previous_response_id",
                "Responses API is stateless on this server; 'previous_response_id' is not supported"
                    .into(),
            ));
        }
    }

    let model = string_field(object.get("model"), "model")?;
    if model != served_model {
        return Err(ApiError::model_not_found(&model));
    }

    let instructions = match object.get("instructions") {
        None | Some(Value::Null) => None,
        Some(val) => {
            let text = val.as_str().ok_or_else(|| {
                ApiError::invalid_value("instructions", "'instructions' must be a string".into())
            })?;
            (!text.is_empty()).then(|| text.to_string())
        }
    };

    let input = object
        .get("input")
        .filter(|val| !val.is_null())
        .ok_or_else(|| ApiError::missing_parameter("input"))?;
    let mut messages = parse_input(input)?;
    if let Some(instr) = instructions {
        messages.insert(
            0,
            Message {
                role: Role::System,
                content: Content::text(instr),
                tool_calls: Vec::new(),
                tool_call_id: None,
                reasoning_content: None,
            },
        );
    }

    let tools = match object.get("tools") {
        None | Some(Value::Null) => Vec::new(),
        Some(value) => parse_flat_tools(value)?,
    };
    let tool_choice = match object.get("tool_choice") {
        None | Some(Value::Null) => ResolvedToolChoice::Auto,
        Some(value) => parse_responses_tool_choice(value, &tools)?,
    };

    let max_output_tokens = match object.get("max_output_tokens") {
        None | Some(Value::Null) => limits.context,
        Some(value) => {
            let number = value.as_u64().ok_or_else(|| {
                ApiError::invalid_value(
                    "max_output_tokens",
                    "'max_output_tokens' must be a positive integer".into(),
                )
            })?;
            if number < 1 {
                return Err(ApiError::invalid_value(
                    "max_output_tokens",
                    "'max_output_tokens' must be at least 1".into(),
                ));
            }
            usize::try_from(number)
                .unwrap_or(usize::MAX)
                .min(limits.context)
        }
    };

    let temperature = sampling_number(object, "temperature", 0.0, 2.0)?;
    let top_p = sampling_number(object, "top_p", 0.0, 1.0)?;
    let _ = integer_u32(object, "max_tool_calls")?;
    let stream = match object.get("stream") {
        None | Some(Value::Null) => false,
        Some(value) => value.as_bool().ok_or_else(|| {
            ApiError::invalid_value("stream", "'stream' must be a boolean".into())
        })?,
    };

    let ParsedReasoning {
        enable_thinking,
        effort: reasoning_effort,
        budget_tokens: reasoning_budget,
    } = parse_reasoning(object.get("reasoning"), output_format)?;
    let top_thinking_budget =
        parse_optional_non_negative_usize(object.get("thinking_budget"), "thinking_budget", true)?;
    let thinking_budget = merge_non_conflicting_usize(
        top_thinking_budget,
        reasoning_budget,
        "thinking_budget",
        "reasoning.budget_tokens",
    )?;
    let preserve_thinking =
        parse_optional_bool(object.get("preserve_thinking"), "preserve_thinking", true)?;

    // Validate optional stateless/benign fields type-safely when present.
    if let Some(store) = object.get("store") {
        if !store.is_null() && !store.is_boolean() {
            return Err(ApiError::invalid_value(
                "store",
                "'store' must be a boolean".into(),
            ));
        }
    }

    Ok(ResponsesRequest {
        model,
        messages,
        max_output_tokens,
        temperature,
        top_p,
        stream,
        tools,
        tool_choice,
        enable_thinking,
        reasoning_effort,
        thinking_budget,
        preserve_thinking,
    })
}

struct ParsedReasoning {
    enable_thinking: Option<bool>,
    effort: Option<String>,
    budget_tokens: Option<usize>,
}

fn parse_reasoning(
    value: Option<&Value>,
    output_format: crate::parsers::OutputFormat,
) -> Result<ParsedReasoning, ApiError> {
    let empty = ParsedReasoning {
        enable_thinking: None,
        effort: None,
        budget_tokens: None,
    };
    let Some(value) = value else {
        return Ok(empty);
    };
    if value.is_null() {
        return Ok(empty);
    }
    let obj = value.as_object().ok_or_else(|| {
        ApiError::invalid_value("reasoning", "'reasoning' must be an object".into())
    })?;
    let budget_tokens = parse_optional_non_negative_usize(
        obj.get("budget_tokens"),
        "reasoning.budget_tokens",
        true,
    )?;
    let Some(effort_val) = obj.get("effort") else {
        return Ok(ParsedReasoning {
            enable_thinking: None,
            effort: None,
            budget_tokens,
        });
    };
    if effort_val.is_null() {
        return Ok(ParsedReasoning {
            enable_thinking: None,
            effort: None,
            budget_tokens,
        });
    }
    let effort = effort_val.as_str().ok_or_else(|| {
        ApiError::invalid_value(
            "reasoning.effort",
            "'reasoning.effort' must be a string".into(),
        )
    })?;
    let (enable_thinking, effort) = output_format
        .normalize_reasoning_effort(effort)
        .map(|(et, norm)| (et, norm.map(str::to_string)))
        .unwrap_or((None, None));
    Ok(ParsedReasoning {
        enable_thinking,
        effort,
        budget_tokens,
    })
}

fn parse_input(value: &Value) -> Result<Vec<Message>, ApiError> {
    match value {
        Value::String(text) => Ok(vec![Message {
            role: Role::User,
            content: Content::text(text.clone()),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        }]),
        Value::Array(items) => {
            if items.is_empty() {
                return Err(ApiError::invalid_value(
                    "input",
                    "'input' array must contain at least one item".into(),
                ));
            }
            parse_input_items(items)
        }
        _ => Err(ApiError::invalid_value(
            "input",
            "'input' must be a string or an array of input items".into(),
        )),
    }
}

fn parse_input_items(items: &[Value]) -> Result<Vec<Message>, ApiError> {
    let mut out: Vec<Message> = Vec::with_capacity(items.len());
    let mut known_call_ids: HashSet<String> = HashSet::new();

    for (index, item) in items.iter().enumerate() {
        let obj = item.as_object().ok_or_else(|| {
            ApiError::invalid_value(format!("input[{index}]"), "must be an object".into())
        })?;
        let item_type = match obj.get("type") {
            Some(val) => val.as_str().ok_or_else(|| {
                ApiError::invalid_value(format!("input[{index}].type"), "must be a string".into())
            })?,
            None => "message",
        };
        match item_type {
            "message" => {
                let role_str = obj.get("role").and_then(Value::as_str).ok_or_else(|| {
                    ApiError::invalid_value(
                        format!("input[{index}].role"),
                        "must be a string".into(),
                    )
                })?;
                let role = match role_str {
                    "system" | "developer" => Role::System,
                    "user" => Role::User,
                    "assistant" => Role::Assistant,
                    other => {
                        return Err(ApiError::invalid_value(
                            format!("input[{index}].role"),
                            format!(
                                "'{other}' is not supported; use system, developer, user or assistant"
                            ),
                        ));
                    }
                };
                let content_val = obj.get("content").ok_or_else(|| {
                    ApiError::missing_parameter(format!("input[{index}].content"))
                })?;
                let content = parse_item_content(content_val, index, role)?;
                if role == Role::Assistant {
                    if let Some(prev) = out.last_mut().filter(|m| m.role == Role::Assistant) {
                        if prev.content.parts().is_empty()
                            || (prev.content.parts().len() == 1
                                && matches!(
                                    &prev.content.parts()[0],
                                    ContentPart::Text(t) if t.as_str().is_empty()
                                ))
                        {
                            prev.content = content;
                            continue;
                        }
                    }
                }
                out.push(Message {
                    role,
                    content,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    reasoning_content: None,
                });
            }
            "reasoning" => {
                let text = extract_reasoning_text(obj);
                if let Some(text) = text {
                    if let Some(prev) = out.last_mut().filter(|m| m.role == Role::Assistant) {
                        match &mut prev.reasoning_content {
                            Some(existing) => {
                                existing.push('\n');
                                existing.push_str(&text);
                            }
                            None => prev.reasoning_content = Some(text),
                        }
                    } else {
                        out.push(Message {
                            role: Role::Assistant,
                            content: Content::default(),
                            tool_calls: Vec::new(),
                            tool_call_id: None,
                            reasoning_content: Some(text),
                        });
                    }
                }
            }
            "function_call" => {
                let call_id = obj
                    .get("call_id")
                    .or_else(|| obj.get("id"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ApiError::missing_parameter(format!("input[{index}].call_id"))
                    })?;
                if call_id.is_empty() {
                    return Err(ApiError::invalid_value(
                        format!("input[{index}].call_id"),
                        "must not be empty".into(),
                    ));
                }
                let name = string_field(obj.get("name"), &format!("input[{index}].name"))?;
                if name.is_empty() {
                    return Err(ApiError::invalid_value(
                        format!("input[{index}].name"),
                        "must not be empty".into(),
                    ));
                }
                let args_str =
                    string_field(obj.get("arguments"), &format!("input[{index}].arguments"))?;
                let arguments: Value = serde_json::from_str(&args_str).map_err(|err| {
                    ApiError::invalid_value(
                        format!("input[{index}].arguments"),
                        format!("must be a JSON object encoded as a string: {err}"),
                    )
                })?;
                if !arguments.is_object() {
                    return Err(ApiError::invalid_value(
                        format!("input[{index}].arguments"),
                        "must be a JSON object encoded as a string".into(),
                    ));
                }
                if !known_call_ids.insert(call_id.to_string()) {
                    return Err(ApiError::invalid_value(
                        format!("input[{index}].call_id"),
                        format!("duplicate call_id '{call_id}'"),
                    ));
                }
                let call = ToolCall {
                    id: call_id.to_string(),
                    name,
                    arguments,
                };
                if let Some(prev) = out.last_mut().filter(|m| m.role == Role::Assistant) {
                    prev.tool_calls.push(call);
                } else {
                    out.push(Message {
                        role: Role::Assistant,
                        content: Content::default(),
                        tool_calls: vec![call],
                        tool_call_id: None,
                        reasoning_content: None,
                    });
                }
            }
            "function_call_output" => {
                let call_id = string_field(obj.get("call_id"), &format!("input[{index}].call_id"))?;
                if call_id.is_empty() || !known_call_ids.contains(&call_id) {
                    return Err(ApiError::invalid_value(
                        format!("input[{index}].call_id"),
                        format!(
                            "'{call_id}' does not reference a function_call from an earlier item"
                        ),
                    ));
                }
                let output_val = obj
                    .get("output")
                    .ok_or_else(|| ApiError::missing_parameter(format!("input[{index}].output")))?;
                let content = match output_val {
                    Value::String(text) => Content::text(text.clone()),
                    Value::Array(_) => parse_item_content(output_val, index, Role::Tool)?,
                    _ => {
                        return Err(ApiError::invalid_value(
                            format!("input[{index}].output"),
                            "must be a string or an array of content parts".into(),
                        ));
                    }
                };
                out.push(Message {
                    role: Role::Tool,
                    content,
                    tool_calls: Vec::new(),
                    tool_call_id: Some(call_id),
                    reasoning_content: None,
                });
            }
            other => {
                return Err(ApiError::unsupported_parameter(
                    format!("input[{index}].type"),
                    format!("input item type '{other}' is not supported"),
                ));
            }
        }
    }

    Ok(out)
}

fn extract_reasoning_text(obj: &serde_json::Map<String, Value>) -> Option<String> {
    let mut buf = String::new();
    for key in ["content", "summary"] {
        if let Some(Value::Array(items)) = obj.get(key) {
            for item in items {
                if let Some(text) = item.get("text").and_then(Value::as_str) {
                    if !text.is_empty() {
                        if !buf.is_empty() {
                            buf.push('\n');
                        }
                        buf.push_str(text);
                    }
                }
            }
            if !buf.is_empty() {
                return Some(buf);
            }
        }
    }
    None
}

fn parse_item_content(value: &Value, index: usize, role: Role) -> Result<Content, ApiError> {
    match value {
        Value::String(text) => Ok(Content::text(text.clone())),
        Value::Array(parts) => {
            if parts.is_empty() {
                return Err(ApiError::invalid_value(
                    format!("input[{index}].content"),
                    "must contain at least one part".into(),
                ));
            }
            let mut out = Vec::with_capacity(parts.len());
            for (part_idx, part) in parts.iter().enumerate() {
                let obj = part.as_object().ok_or_else(|| {
                    ApiError::invalid_value(
                        format!("input[{index}].content[{part_idx}]"),
                        "must be an object".into(),
                    )
                })?;
                let kind = obj.get("type").and_then(Value::as_str).ok_or_else(|| {
                    ApiError::missing_parameter(format!("input[{index}].content[{part_idx}].type"))
                })?;
                match kind {
                    "input_text" | "output_text" | "text" => {
                        let text = obj.get("text").and_then(Value::as_str).ok_or_else(|| {
                            ApiError::missing_parameter(format!(
                                "input[{index}].content[{part_idx}].text"
                            ))
                        })?;
                        out.push(ContentPart::Text(TextPart::from(text)));
                    }
                    "refusal" => {
                        if let Some(text) = obj.get("refusal").and_then(Value::as_str) {
                            out.push(ContentPart::Text(TextPart::from(text)));
                        }
                    }
                    "input_image" => {
                        if role != Role::User {
                            return Err(ApiError::unsupported_parameter(
                                format!("input[{index}].content[{part_idx}].type"),
                                "input_image is only supported on user messages".into(),
                            ));
                        }
                        if let Some(detail) = obj.get("detail") {
                            if !detail.is_null() {
                                let detail_field =
                                    format!("input[{index}].content[{part_idx}].detail");
                                let detail_str = detail.as_str().ok_or_else(|| {
                                    ApiError::invalid_value(
                                        &detail_field,
                                        "'detail' must be one of 'auto', 'low', or 'high'".into(),
                                    )
                                })?;
                                if !matches!(detail_str, "auto" | "low" | "high") {
                                    return Err(ApiError::invalid_value(
                                        &detail_field,
                                        format!(
                                            "'detail' value '{detail_str}' is not supported; use 'auto', 'low', or 'high'"
                                        ),
                                    ));
                                }
                            }
                        }
                        let field = format!("input[{index}].content[{part_idx}].image_url");
                        let url_val = obj
                            .get("image_url")
                            .ok_or_else(|| ApiError::missing_parameter(&field))?;
                        let wrapped = match url_val {
                            Value::String(s) => json!({ "url": s }),
                            other => other.clone(),
                        };
                        let source = parse_image_url(&wrapped, &field)?;
                        out.push(ContentPart::Visual(VisualPart {
                            kind: VisualKind::Image,
                            frames: vec![RawFrame {
                                seconds: 0.0,
                                source,
                            }],
                        }));
                    }
                    other => {
                        return Err(ApiError::unsupported_parameter(
                            format!("input[{index}].content[{part_idx}].type"),
                            format!("content part type '{other}' is not supported"),
                        ));
                    }
                }
            }
            Ok(Content::from_parts(out))
        }
        _ => Err(ApiError::invalid_value(
            format!("input[{index}].content"),
            "must be a string or an array".into(),
        )),
    }
}

fn parse_flat_tools(value: &Value) -> Result<Vec<ToolSpec>, ApiError> {
    let array = value
        .as_array()
        .ok_or_else(|| ApiError::invalid_value("tools", "'tools' must be an array".into()))?;
    let mut tools = Vec::with_capacity(array.len());
    for (index, entry) in array.iter().enumerate() {
        let at = |field: &str| format!("tools[{index}].{field}");
        let obj = entry.as_object().ok_or_else(|| {
            ApiError::invalid_value(format!("tools[{index}]"), "must be an object".into())
        })?;
        let kind = obj
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| ApiError::missing_parameter(at("type")))?;
        if kind != "function" {
            return Err(ApiError::unsupported_parameter(
                at("type"),
                format!("only 'function' tools are supported (got '{kind}')"),
            ));
        }
        let name = string_field(obj.get("name"), &at("name"))?;
        if name.is_empty() {
            return Err(ApiError::invalid_value(
                at("name"),
                "must not be empty".into(),
            ));
        }
        if tools.iter().any(|tool: &ToolSpec| tool.name == name) {
            return Err(ApiError::invalid_value(
                at("name"),
                format!("'{name}' is defined more than once"),
            ));
        }
        let description = match obj.get("description") {
            None | Some(Value::Null) => None,
            Some(val) => Some(
                val.as_str()
                    .ok_or_else(|| {
                        ApiError::invalid_value(at("description"), "must be a string".into())
                    })?
                    .to_string(),
            ),
        };
        let parameters = match obj.get("parameters") {
            None | Some(Value::Null) => None,
            Some(val) => {
                if !val.is_object() {
                    return Err(ApiError::invalid_value(
                        at("parameters"),
                        "must be a JSON Schema object".into(),
                    ));
                }
                Some(val.clone())
            }
        };
        tools.push(ToolSpec {
            name,
            description,
            parameters,
        });
    }
    Ok(tools)
}

fn parse_responses_tool_choice(
    value: &Value,
    tools: &[ToolSpec],
) -> Result<ResolvedToolChoice, ApiError> {
    match value {
        Value::String(text) => match text.as_str() {
            "none" => Ok(ResolvedToolChoice::None),
            "auto" => Ok(ResolvedToolChoice::Auto),
            "required" => require_tools(tools, ResolvedToolChoice::Required),
            other => Err(ApiError::invalid_value(
                "tool_choice",
                format!("'{other}' is not valid; use none, auto, required or a named function"),
            )),
        },
        Value::Object(obj) => {
            if obj.get("type").and_then(Value::as_str) != Some("function") {
                return Err(ApiError::invalid_value(
                    "tool_choice",
                    "only '{\"type\": \"function\", \"name\": ...}' choices are supported".into(),
                ));
            }
            let name = obj
                .get("name")
                .or_else(|| obj.get("function").and_then(|f| f.get("name")))
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    ApiError::invalid_value(
                        "tool_choice",
                        "'name' must name one provided tool".into(),
                    )
                })?;
            if !tools.iter().any(|tool| tool.name == name) {
                return Err(ApiError::invalid_value(
                    "tool_choice",
                    format!("function '{name}' is not defined in tools"),
                ));
            }
            Ok(ResolvedToolChoice::Named(name.to_string()))
        }
        _ => Err(ApiError::invalid_value(
            "tool_choice",
            "'tool_choice' must be a string or an object".into(),
        )),
    }
}

pub fn response_id() -> String {
    unique_id("resp_")
}

fn unique_id(prefix: &str) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let serial = COUNTER.fetch_add(1, Ordering::Relaxed) & 0xff_ffff;
    format!("{prefix}{nanos:016x}{serial:06x}")
}

fn status_and_incomplete(stop: CompletionStop) -> (&'static str, Value) {
    match stop {
        CompletionStop::Length => ("incomplete", json!({ "reason": "max_output_tokens" })),
        CompletionStop::Stop | CompletionStop::ToolCalls => ("completed", Value::Null),
    }
}

fn usage_json(usage: &Usage) -> Value {
    let cached_tokens = usage.cached_tokens.min(usage.prompt_tokens);
    json!({
        "input_tokens": usage.prompt_tokens,
        "input_tokens_details": {
            "cached_tokens": cached_tokens,
        },
        "output_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens + usage.completion_tokens,
    })
}

/// Render a non-streaming OpenAI Responses API JSON body.
pub fn response_json(
    id: &str,
    created_at: u64,
    model: &str,
    message: &AssistantMessage,
    stop: CompletionStop,
    usage: &Usage,
) -> String {
    let mut output: Vec<Value> = Vec::new();
    if let Some(reasoning) = &message.reasoning_content {
        if !reasoning.is_empty() {
            output.push(json!({
                "id": unique_id("rs_"),
                "type": "reasoning",
                "status": "completed",
                "summary": [{"type": "summary_text", "text": reasoning}],
                "content": [{"type": "reasoning_text", "text": reasoning}],
            }));
        }
    }
    if !message.content.is_empty() || (output.is_empty() && message.tool_calls.is_empty()) {
        output.push(json!({
            "id": unique_id("msg_"),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": message.content,
                "annotations": [],
            }],
        }));
    }
    for call in &message.tool_calls {
        let call_id = call["id"].as_str().unwrap_or("call_0");
        let name = call["function"]["name"].as_str().unwrap_or("");
        let arguments = call["function"]["arguments"].as_str().unwrap_or("{}");
        output.push(json!({
            "id": unique_id("fc_"),
            "type": "function_call",
            "status": "completed",
            "call_id": call_id,
            "name": name,
            "arguments": arguments,
        }));
    }

    let (status, incomplete_details) = status_and_incomplete(stop);
    json!({
        "id": id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "incomplete_details": incomplete_details,
        "model": model,
        "output": output,
        "output_text": message.content,
        "usage": usage_json(usage),
    })
    .to_string()
}

pub fn failure_to_api_error(
    kind: Option<EngineErrorKind>,
    code: &'static str,
    message: String,
) -> ApiError {
    match kind {
        Some(
            EngineErrorKind::PromptTooLong
            | EngineErrorKind::InvalidRequest
            | EngineErrorKind::Unsupported,
        ) => ApiError::invalid_value("input", message),
        _ => ApiError::server(code, message),
    }
}

enum ActiveItem {
    Reasoning {
        item_id: String,
        output_index: usize,
        text: String,
    },
    Message {
        item_id: String,
        output_index: usize,
        text: String,
    },
}

/// Stateful converter from internal [`StreamItem`]s into OpenAI Responses SSE events.
pub(crate) struct ResponsesSseState {
    id: String,
    created_at: u64,
    model: String,
    seq: u64,
    next_output_index: usize,
    active: Option<ActiveItem>,
    completed_items: Vec<Value>,
    full_text: String,
}

impl ResponsesSseState {
    pub fn new(id: String, created_at: u64, model: String) -> Self {
        Self {
            id,
            created_at,
            model,
            seq: 0,
            next_output_index: 0,
            active: None,
            completed_items: Vec::new(),
            full_text: String::new(),
        }
    }

    fn next_seq(&mut self) -> u64 {
        let current = self.seq;
        self.seq += 1;
        current
    }

    fn emit(&mut self, event_name: &str, mut body: Value, out: &mut VecDeque<Event>) {
        if let Some(obj) = body.as_object_mut() {
            obj.insert("type".to_string(), Value::String(event_name.to_string()));
            obj.insert(
                "sequence_number".to_string(),
                Value::Number(self.next_seq().into()),
            );
        }
        out.push_back(Event::default().event(event_name).data(body.to_string()));
    }

    fn close_active(&mut self, out: &mut VecDeque<Event>) {
        let Some(active) = self.active.take() else {
            return;
        };
        match active {
            ActiveItem::Reasoning {
                item_id,
                output_index,
                text,
            } => {
                self.emit(
                    "response.reasoning_text.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                    }),
                    out,
                );
                let part = json!({ "type": "reasoning_text", "text": text });
                self.emit(
                    "response.content_part.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": part,
                    }),
                    out,
                );
                let completed = json!({
                    "id": item_id,
                    "type": "reasoning",
                    "status": "completed",
                    "summary": [{"type": "summary_text", "text": text}],
                    "content": [{"type": "reasoning_text", "text": text}],
                });
                self.emit(
                    "response.output_item.done",
                    json!({
                        "output_index": output_index,
                        "item": completed,
                    }),
                    out,
                );
                self.completed_items.push(completed);
            }
            ActiveItem::Message {
                item_id,
                output_index,
                text,
            } => {
                self.emit(
                    "response.output_text.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "text": text,
                    }),
                    out,
                );
                let part = json!({
                    "type": "output_text",
                    "text": text,
                    "annotations": [],
                });
                self.emit(
                    "response.content_part.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": part,
                    }),
                    out,
                );
                let completed = json!({
                    "id": item_id,
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [part],
                });
                self.emit(
                    "response.output_item.done",
                    json!({
                        "output_index": output_index,
                        "item": completed,
                    }),
                    out,
                );
                self.completed_items.push(completed);
            }
        }
    }

    pub fn on_item(&mut self, item: StreamItem, out: &mut VecDeque<Event>, ended: &mut bool) {
        match item {
            StreamItem::Role => {
                let shell = json!({
                    "id": self.id,
                    "object": "response",
                    "created_at": self.created_at,
                    "status": "in_progress",
                    "model": self.model,
                    "output": [],
                    "usage": Value::Null,
                });
                self.emit("response.created", json!({ "response": shell }), out);
                self.emit("response.in_progress", json!({ "response": shell }), out);
            }
            StreamItem::Reasoning(delta) => {
                if !matches!(self.active, Some(ActiveItem::Reasoning { .. })) {
                    self.close_active(out);
                    let output_index = self.next_output_index;
                    self.next_output_index += 1;
                    let item_id = unique_id("rs_");
                    self.emit(
                        "response.output_item.added",
                        json!({
                            "output_index": output_index,
                            "item": {
                                "id": item_id,
                                "type": "reasoning",
                                "status": "in_progress",
                                "summary": [],
                                "content": [],
                            }
                        }),
                        out,
                    );
                    self.emit(
                        "response.content_part.added",
                        json!({
                            "item_id": item_id,
                            "output_index": output_index,
                            "content_index": 0,
                            "part": { "type": "reasoning_text", "text": "" },
                        }),
                        out,
                    );
                    self.active = Some(ActiveItem::Reasoning {
                        item_id,
                        output_index,
                        text: String::new(),
                    });
                }
                if let Some(ActiveItem::Reasoning {
                    item_id,
                    output_index,
                    text,
                }) = &mut self.active
                {
                    let item_id = item_id.clone();
                    let output_index = *output_index;
                    text.push_str(&delta);
                    self.emit(
                        "response.reasoning_text.delta",
                        json!({
                            "item_id": item_id,
                            "output_index": output_index,
                            "content_index": 0,
                            "delta": delta,
                        }),
                        out,
                    );
                }
            }
            StreamItem::Content(delta) => {
                if !matches!(self.active, Some(ActiveItem::Message { .. })) {
                    self.close_active(out);
                    let output_index = self.next_output_index;
                    self.next_output_index += 1;
                    let item_id = unique_id("msg_");
                    self.emit(
                        "response.output_item.added",
                        json!({
                            "output_index": output_index,
                            "item": {
                                "id": item_id,
                                "type": "message",
                                "status": "in_progress",
                                "role": "assistant",
                                "content": [],
                            }
                        }),
                        out,
                    );
                    self.emit(
                        "response.content_part.added",
                        json!({
                            "item_id": item_id,
                            "output_index": output_index,
                            "content_index": 0,
                            "part": {
                                "type": "output_text",
                                "text": "",
                                "annotations": [],
                            },
                        }),
                        out,
                    );
                    self.active = Some(ActiveItem::Message {
                        item_id,
                        output_index,
                        text: String::new(),
                    });
                }
                self.full_text.push_str(&delta);
                if let Some(ActiveItem::Message {
                    item_id,
                    output_index,
                    text,
                }) = &mut self.active
                {
                    let item_id = item_id.clone();
                    let output_index = *output_index;
                    text.push_str(&delta);
                    self.emit(
                        "response.output_text.delta",
                        json!({
                            "item_id": item_id,
                            "output_index": output_index,
                            "content_index": 0,
                            "delta": delta,
                        }),
                        out,
                    );
                }
            }
            StreamItem::ToolCall(call) => {
                self.close_active(out);
                let output_index = self.next_output_index;
                self.next_output_index += 1;
                let item_id = unique_id("fc_");
                let call_id = call["id"].as_str().unwrap_or("call_0").to_string();
                let name = call["function"]["name"].as_str().unwrap_or("").to_string();
                let arguments = call["function"]["arguments"]
                    .as_str()
                    .unwrap_or("{}")
                    .to_string();

                self.emit(
                    "response.output_item.added",
                    json!({
                        "output_index": output_index,
                        "item": {
                            "id": item_id,
                            "type": "function_call",
                            "status": "in_progress",
                            "call_id": call_id,
                            "name": name,
                            "arguments": "",
                        }
                    }),
                    out,
                );
                self.emit(
                    "response.function_call_arguments.delta",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "delta": arguments,
                    }),
                    out,
                );
                self.emit(
                    "response.function_call_arguments.done",
                    json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "arguments": arguments,
                    }),
                    out,
                );
                let completed = json!({
                    "id": item_id,
                    "type": "function_call",
                    "status": "completed",
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments,
                });
                self.emit(
                    "response.output_item.done",
                    json!({
                        "output_index": output_index,
                        "item": completed,
                    }),
                    out,
                );
                self.completed_items.push(completed);
            }
            StreamItem::Finished { stop, usage, .. } => {
                self.close_active(out);
                let (status, incomplete_details) = status_and_incomplete(stop);
                let event_name = if stop == CompletionStop::Length {
                    "response.incomplete"
                } else {
                    "response.completed"
                };
                let final_response = json!({
                    "id": self.id,
                    "object": "response",
                    "created_at": self.created_at,
                    "status": status,
                    "incomplete_details": incomplete_details,
                    "model": self.model,
                    "output": self.completed_items,
                    "output_text": self.full_text,
                    "usage": usage_json(&usage),
                });
                self.emit(event_name, json!({ "response": final_response }), out);
                *ended = true;
            }
            StreamItem::Failed {
                kind,
                code,
                message,
            } => {
                self.close_active(out);
                let err = failure_to_api_error(kind, code, message);
                self.emit(
                    "error",
                    json!({
                        "code": err.code,
                        "message": err.message,
                        "param": err.param,
                    }),
                    out,
                );
                *ended = true;
            }
            StreamItem::Shutdown => {
                self.close_active(out);
                self.emit(
                    "error",
                    json!({
                        "code": "shutting_down",
                        "message": "The server is shutting down.",
                        "param": Value::Null,
                    }),
                    out,
                );
                *ended = true;
            }
            StreamItem::Done => {
                *ended = true;
            }
        }
    }
}

impl crate::api::SseMapper for ResponsesSseState {
    fn on_item(&mut self, item: StreamItem, out: &mut VecDeque<Event>, ended: &mut bool) {
        self.on_item(item, out, ended);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn response_json_reports_cached_tokens_across_cold_write_and_partial_hit() {
        for (usage, expected_cached) in [
            (Usage::new(100, 12), 0),
            (Usage::new(100, 12).with_cache(0, 96), 0),
            (Usage::new(140, 15).with_cache(64, 64), 64),
        ] {
            let body = response_json(
                "resp_1",
                1,
                "m",
                &AssistantMessage {
                    content: "ok".into(),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                },
                CompletionStop::Stop,
                &usage,
            );
            let parsed: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(parsed["usage"]["input_tokens"], usage.prompt_tokens);
            assert_eq!(
                parsed["usage"]["input_tokens_details"]["cached_tokens"],
                expected_cached
            );
            assert_eq!(parsed["usage"]["output_tokens"], usage.completion_tokens);
            assert_eq!(
                parsed["usage"]["total_tokens"],
                usage.prompt_tokens + usage.completion_tokens
            );
        }
    }

    #[test]
    fn responses_parses_thinking_budget_reasoning_budget_and_preserve_thinking() {
        let limits = Limits::default();
        let req = parse_responses_request(
            br#"{
                "model": "m",
                "thinking_budget": 64,
                "preserve_thinking": false,
                "input": [
                    {"type": "message", "role": "user", "content": "q1"},
                    {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "r1"}]},
                    {"type": "message", "role": "assistant", "content": "a1"},
                    {"type": "message", "role": "user", "content": "q2"}
                ]
            }"#,
            "m",
            &limits,
        )
        .unwrap();
        assert_eq!(req.thinking_budget, Some(64));
        assert_eq!(req.preserve_thinking, Some(false));
        let params = req.into_generate();
        assert_eq!(params.thinking_budget, Some(64));
        assert_eq!(params.messages[1].reasoning_content, None);

        // Nested reasoning.budget_tokens without effort.
        let nested = parse_responses_request(
            br#"{"model":"m","reasoning":{"budget_tokens":48},"input":"hi"}"#,
            "m",
            &limits,
        )
        .unwrap();
        assert_eq!(nested.thinking_budget, Some(48));

        // Conflicting top-level thinking_budget vs reasoning.budget_tokens rejects with 400.
        let conflict = parse_responses_request(
            br#"{"model":"m","thinking_budget":10,"reasoning":{"budget_tokens":20},"input":"hi"}"#,
            "m",
            &limits,
        )
        .unwrap_err();
        assert_eq!(conflict.status, 400);
        assert_eq!(conflict.code, "invalid_value");

        // Negative budget rejects with 400.
        let neg = parse_responses_request(
            br#"{"model":"m","reasoning":{"budget_tokens":-5},"input":"hi"}"#,
            "m",
            &limits,
        )
        .unwrap_err();
        assert_eq!(neg.status, 400);
        assert_eq!(neg.param.as_deref(), Some("reasoning.budget_tokens"));
    }
}
