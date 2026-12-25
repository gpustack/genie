//! The OpenAI-compatible wire protocol.
//!
//! This module owns two jobs. It parses and validates chat completion
//! requests with an explicit allowlist: every known-but-unsupported field is
//! rejected by name, every unknown field is rejected, and nothing is
//! silently ignored, so compatibility is never faked. It also renders the
//! response bodies: the OpenAI/Anthropic-aligned models list and model object,
//! completion objects with reasoning and tool calls, and SSE chunks.
//!
//! Tools close the loop without executing anything: definitions and
//! `tool_choice` are validated and filtered, assistant `tool_calls` and
//! `tool` results are checked for referential integrity, and the model's
//! native tool-call output is parsed elsewhere (`toolparse`).

use serde_json::{json, Map, Value};

use crate::engine::{
    Content, ContentPart, GenerateParams, Message, ModelEntry, ModelKind, RawFrame, Role,
    SamplingOverrides, ToolCall, ToolChoiceDirective, ToolSpec, Usage, VisualKind, VisualPart,
    VisualSource,
};
use crate::error::ApiError;
use crate::thinking::{
    merge_non_conflicting_bool, parse_chat_template_kwargs, parse_optional_bool,
    parse_optional_non_negative_usize, prune_thinking_history, resolve_effective_enable_thinking,
    ThinkingHistoryPolicy,
};
use crate::timing::Timings;
use crate::video_ingress::{parse_video_url_value, placeholder_visual_part, PendingVideo};
use crate::Limits;

/// One chat message after validation.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatMessage {
    pub role: MessageRole,
    /// Ordered content: a single text part for the legacy string form, or
    /// an array of text and visual parts when the request carries
    /// multimodal content. A `Content::default()` (no parts) is what an
    /// assistant message with a null body becomes.
    pub content: Content,
    /// Assistant messages only: the calls the assistant already made.
    pub tool_calls: Vec<ToolCallInput>,
    /// `tool` messages only: which assistant call this result answers.
    pub tool_call_id: Option<String>,
    /// Assistant messages only: prior reasoning, for history round-trip.
    pub reasoning_content: Option<String>,
}

/// A function call inside an incoming assistant message.
///
/// `arguments` is the parsed JSON object; the wire format's JSON string is
/// parsed during validation, because the model template needs a mapping.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCallInput {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

/// The roles the model template understands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MessageRole {
    System,
    User,
    Assistant,
    Tool,
}

/// How the client wants the model to use tools.
#[derive(Debug, Clone, PartialEq)]
pub enum ResolvedToolChoice {
    /// No tools are offered to the model at all.
    None,
    /// The model decides; every provided tool is offered.
    Auto,
    /// The model must call a tool; verified after generation.
    Required,
    /// The model must call this one function; verified after generation.
    Named(String),
}

/// OpenAI `stream_options` configuration for `/v1/chat/completions`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StreamOptions {
    pub include_usage: Option<bool>,
}

/// A validated chat completion request.
///
/// `max_tokens` is filled with the context capacity when the request omits
/// both `max_tokens` and `max_completion_tokens`; sampling fields stay `None`
/// so the engine's own merge order (request, launch overrides, model
/// configuration, neutral default) decides the effective values.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<u32>,
    pub min_p: Option<f64>,
    pub repetition_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub max_tokens: usize,
    pub stop: Vec<String>,
    pub seed: Option<u64>,
    pub stream: bool,
    pub stream_options: Option<StreamOptions>,
    pub ignore_eos: bool,
    /// Token identifiers the model must not emit. Identifiers, not text:
    /// mapping text to identifiers is the tokenizer's job engine-side.
    pub banned_tokens: Option<Vec<u32>>,
    /// How far back repeated suffixes are penalized; `usize::MAX` means all.
    pub suffix_repetition_length: Option<usize>,
    /// Every tool the client provided.
    pub tools: Vec<ToolSpec>,
    pub tool_choice: ResolvedToolChoice,
    /// Thinking switch; `None` keeps the template default.
    pub enable_thinking: Option<bool>,
    /// Reasoning effort; `None` keeps the template default.
    pub reasoning_effort: Option<String>,
    /// Optional token budget for thinking; `0` disables thinking / closes immediately.
    pub thinking_budget: Option<usize>,
    /// Whether to preserve prior assistant turns' `reasoning_content`; `Some(false)` prunes them.
    pub preserve_thinking: Option<bool>,
    /// Video parts (`video_url`) awaiting HTTP fetch + isolated out-of-process decoding.
    pub(crate) pending_videos: Vec<PendingVideo>,
}

/// Parse and validate a chat completion request body.
///
/// Protocol compatibility policy (matching `/v1/messages`, `/v1/responses`,
/// and standard OpenAI-compatible local servers):
/// - Extract only the fields Genie actually consumes; never validate or reject
///   fields Genie does not care about (no closed-world key allow-lists, no
///   top-level `UNSUPPORTED_FIELDS` blacklists, no `#[serde(deny_unknown_fields)]`),
///   and treat explicit `null` on optional fields identically to omission.
/// - Leave prompt formatting and model-specific turn structure to the model's
///   `chat_template.jinja` renderer.
pub fn parse_chat_request(
    body: &[u8],
    served_model: &str,
    limits: &Limits,
) -> Result<ChatRequest, ApiError> {
    parse_chat_request_for_format(
        body,
        served_model,
        limits,
        crate::parsers::OutputFormat::QwenXml,
    )
}

/// Parse and validate a chat completion request body for a specific template [`crate::parsers::OutputFormat`].
pub fn parse_chat_request_for_format(
    body: &[u8],
    served_model: &str,
    limits: &Limits,
    output_format: crate::parsers::OutputFormat,
) -> Result<ChatRequest, ApiError> {
    let document: Value =
        serde_json::from_slice(body).map_err(|error| ApiError::invalid_json(error.to_string()))?;
    let object = document.as_object().ok_or_else(|| {
        ApiError::invalid_value("body", "the request body must be a JSON object".into())
    })?;

    let model = string_field(object.get("model"), "model")?;
    if model != served_model {
        return Err(ApiError::model_not_found(&model));
    }

    let messages = object
        .get("messages")
        .ok_or_else(|| ApiError::missing_parameter("messages"))?;
    let mut pending_videos = Vec::new();
    let messages = parse_messages(messages, &mut pending_videos)?;

    let tools = match object.get("tools") {
        None | Some(Value::Null) => Vec::new(),
        Some(value) => parse_tools(value)?,
    };
    // An unstated choice behaves like auto: the model may answer in prose
    // or call one of the tools it was offered, matching the engine default.
    let tool_choice = match object.get("tool_choice") {
        None | Some(Value::Null) => ResolvedToolChoice::Auto,
        Some(value) => parse_tool_choice(value, &tools)?,
    };

    let temperature = sampling_number(object, "temperature", 0.0, 2.0)?;
    let top_p = sampling_number(object, "top_p", 0.0, 1.0)?;
    let min_p = sampling_number(object, "min_p", 0.0, 1.0)?;
    let repetition_penalty = sampling_f32_above(object, "repetition_penalty", 0.0)?;
    let presence_penalty = sampling_number(object, "presence_penalty", -2.0, 2.0)?;
    let frequency_penalty = sampling_number(object, "frequency_penalty", -2.0, 2.0)?;
    let top_k = match integer_u32(object, "top_k")? {
        None => None,
        // The engine stores top_k as i32; refuse an absurd value here with
        // a message that names the field rather than wrapping it silently.
        Some(k) if k > i32::MAX as u32 => {
            return Err(ApiError::invalid_value(
                "top_k",
                "'top_k' is out of range".into(),
            ))
        }
        Some(k) => Some(k),
    };

    let max_tokens_explicit =
        parse_token_limit(object.get("max_tokens"), "max_tokens", limits.context)?;
    let max_completion_tokens = parse_token_limit(
        object.get("max_completion_tokens"),
        "max_completion_tokens",
        limits.context,
    )?;
    let max_tokens = match (max_tokens_explicit, max_completion_tokens) {
        (Some(a), Some(b)) if a != b => {
            return Err(ApiError::invalid_value(
                "max_completion_tokens",
                "'max_completion_tokens' conflicts with 'max_tokens'".into(),
            ));
        }
        (Some(a), _) | (None, Some(a)) => a,
        (None, None) => limits.context,
    };

    let stop = parse_stop(object.get("stop"), limits)?;
    let seed = match object.get("seed") {
        None | Some(Value::Null) => None,
        Some(value) => Some(value.as_u64().ok_or_else(|| {
            ApiError::invalid_value("seed", "'seed' must be a non-negative integer".into())
        })?),
    };
    let stream = match object.get("stream") {
        None | Some(Value::Null) => false,
        Some(value) => value.as_bool().ok_or_else(|| {
            ApiError::invalid_value("stream", "'stream' must be a boolean".into())
        })?,
    };
    let stream_options = parse_stream_options(object.get("stream_options"))?;
    let ignore_eos =
        parse_optional_bool(object.get("ignore_eos"), "ignore_eos", true)?.unwrap_or(false);
    let top_enable_thinking =
        parse_optional_bool(object.get("enable_thinking"), "enable_thinking", true)?;
    let thinking_budget =
        parse_optional_non_negative_usize(object.get("thinking_budget"), "thinking_budget", true)?;
    let top_preserve_thinking =
        parse_optional_bool(object.get("preserve_thinking"), "preserve_thinking", true)?;
    let (kw_enable_thinking, kw_preserve_thinking) =
        parse_chat_template_kwargs(object.get("chat_template_kwargs"))?;
    let enable_thinking = merge_non_conflicting_bool(
        top_enable_thinking,
        kw_enable_thinking,
        "enable_thinking",
        "chat_template_kwargs.enable_thinking",
    )?;
    let preserve_thinking = merge_non_conflicting_bool(
        top_preserve_thinking,
        kw_preserve_thinking,
        "preserve_thinking",
        "chat_template_kwargs.preserve_thinking",
    )?;
    let (effort_enable_thinking, top_reasoning_effort) = parse_reasoning_effort_field(
        object.get("reasoning_effort"),
        "reasoning_effort",
        output_format,
    )?;
    let kw_effort_val = object
        .get("chat_template_kwargs")
        .and_then(Value::as_object)
        .and_then(|kw| kw.get("reasoning_effort"));
    let (kw_effort_enable_thinking, kw_reasoning_effort) = parse_reasoning_effort_field(
        kw_effort_val,
        "chat_template_kwargs.reasoning_effort",
        output_format,
    )?;
    let parsed_reasoning = parse_chat_reasoning_object(object.get("reasoning"), output_format)?;
    let enable_thinking = merge_non_conflicting_bool(
        enable_thinking,
        effort_enable_thinking,
        "enable_thinking",
        "reasoning_effort",
    )?;
    let enable_thinking = merge_non_conflicting_bool(
        enable_thinking,
        kw_effort_enable_thinking,
        "enable_thinking",
        "chat_template_kwargs.reasoning_effort",
    )?;
    let enable_thinking = merge_non_conflicting_bool(
        enable_thinking,
        parsed_reasoning.enable_thinking,
        "enable_thinking",
        "reasoning",
    )?;
    let top_reasoning_effort = match (top_reasoning_effort, kw_reasoning_effort) {
        (Some(a), Some(b)) if a != b => {
            return Err(ApiError::invalid_value(
                "chat_template_kwargs.reasoning_effort",
                format!(
                    "'reasoning_effort' ({a}) and 'chat_template_kwargs.reasoning_effort' ({b}) disagree"
                ),
            ));
        }
        (Some(a), _) => Some(a),
        (None, b) => b,
    };
    let reasoning_effort = match (top_reasoning_effort, parsed_reasoning.effort) {
        (Some(a), Some(b)) if a != b => {
            return Err(ApiError::invalid_value(
                "reasoning.effort",
                format!("'reasoning_effort' ({a}) and 'reasoning.effort' ({b}) disagree"),
            ));
        }
        (Some(a), _) => Some(a),
        (None, b) => b,
    };
    let thinking_budget = match (thinking_budget, parsed_reasoning.thinking_budget) {
        (Some(a), Some(b)) if a != b => {
            return Err(ApiError::invalid_value(
                "reasoning.max_tokens",
                format!("'thinking_budget' ({a}) and 'reasoning.max_tokens' ({b}) disagree"),
            ));
        }
        (Some(a), _) => Some(a),
        (None, b) => b,
    };
    let banned_tokens = match object.get("banned_tokens") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let list = value.as_array().ok_or_else(|| {
                ApiError::invalid_value(
                    "banned_tokens",
                    "'banned_tokens' must be an array of token identifiers".into(),
                )
            })?;
            let mut tokens = Vec::with_capacity(list.len());
            for (index, item) in list.iter().enumerate() {
                let number = item.as_u64().ok_or_else(|| {
                    ApiError::invalid_value(
                        "banned_tokens",
                        format!("banned_tokens[{index}] must be a non-negative token identifier"),
                    )
                })?;
                let token = u32::try_from(number).map_err(|_| {
                    ApiError::invalid_value(
                        "banned_tokens",
                        format!(
                            "banned_tokens[{index}] is outside the tokenizer's identifier range"
                        ),
                    )
                })?;
                tokens.push(token);
            }
            Some(tokens)
        }
    };
    let suffix_repetition_length = match object.get("suffix_repetition_length") {
        None | Some(Value::Null) => None,
        Some(value) => Some(value.as_u64().ok_or_else(|| {
            ApiError::invalid_value(
                "suffix_repetition_length",
                "'suffix_repetition_length' must be a non-negative integer".into(),
            )
        })?),
    };
    let suffix_repetition_length = match suffix_repetition_length {
        None => None,
        Some(number) => Some(usize::try_from(number).map_err(|_| {
            ApiError::invalid_value(
                "suffix_repetition_length",
                "'suffix_repetition_length' is out of range".into(),
            )
        })?),
    };
    if let Some(value) = object.get("n") {
        if !value.is_null() {
            let one = value.as_u64() == Some(1);
            if !one {
                return Err(ApiError::unsupported_parameter(
                    "n",
                    "'n' greater than 1 is not supported by this server; one choice is generated"
                        .into(),
                ));
            }
        }
    }

    Ok(ChatRequest {
        model,
        messages,
        temperature,
        top_p,
        top_k,
        min_p,
        repetition_penalty,
        presence_penalty,
        frequency_penalty,
        max_tokens,
        stop,
        seed,
        stream,
        stream_options,
        ignore_eos,
        banned_tokens,
        suffix_repetition_length,
        tools,
        tool_choice,
        enable_thinking,
        reasoning_effort,
        thinking_budget,
        preserve_thinking,
        pending_videos,
    })
}

fn parse_token_limit(
    value: Option<&Value>,
    field: &str,
    max_context: usize,
) -> Result<Option<usize>, ApiError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let number = value.as_u64().ok_or_else(|| {
        ApiError::invalid_value(field, format!("'{field}' must be a non-negative integer"))
    })?;
    if number < 1 {
        return Err(ApiError::invalid_value(
            field,
            format!("'{field}' must be at least 1"),
        ));
    }
    let number = usize::try_from(number)
        .map_err(|_| ApiError::invalid_value(field, format!("'{field}' is out of range")))?;
    if number > max_context {
        return Err(ApiError::invalid_value(
            field,
            format!("'{field}' is {number} but the server context holds only {max_context} tokens"),
        ));
    }
    Ok(Some(number))
}

fn parse_stream_options(value: Option<&Value>) -> Result<Option<StreamOptions>, ApiError> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let object = value.as_object().ok_or_else(|| {
        ApiError::invalid_value(
            "stream_options",
            "'stream_options' must be an object".into(),
        )
    })?;
    let include_usage = parse_optional_bool(
        object.get("include_usage"),
        "stream_options.include_usage",
        true,
    )?;
    Ok(Some(StreamOptions { include_usage }))
}

fn parse_reasoning_effort_field(
    value: Option<&Value>,
    param: &str,
    output_format: crate::parsers::OutputFormat,
) -> Result<(Option<bool>, Option<String>), ApiError> {
    match value {
        None | Some(Value::Null) => Ok((None, None)),
        Some(value) => output_format
            .normalize_reasoning_effort_value(
                value,
                param,
                false,
                crate::parsers::EffortValidationPolicy::Strict,
            )
            .map(|(et, norm)| (et, norm.map(str::to_string)))
            .map_err(|detail| ApiError::invalid_value(param, detail)),
    }
}

#[derive(Default)]
struct ParsedChatReasoning {
    enable_thinking: Option<bool>,
    effort: Option<String>,
    thinking_budget: Option<usize>,
}

/// Parse an optional OpenAI/OpenRouter-style `reasoning` object on
/// `/v1/chat/completions` (`effort`, `enabled`, `max_tokens`/`budget_tokens`,
/// `summary`, `exclude`).
fn parse_chat_reasoning_object(
    value: Option<&Value>,
    output_format: crate::parsers::OutputFormat,
) -> Result<ParsedChatReasoning, ApiError> {
    let Some(value) = value else {
        return Ok(ParsedChatReasoning::default());
    };
    if value.is_null() {
        return Ok(ParsedChatReasoning::default());
    }
    let obj = value.as_object().ok_or_else(|| {
        ApiError::invalid_value("reasoning", "'reasoning' must be a JSON object".into())
    })?;

    let (effort_enable, effort) =
        parse_reasoning_effort_field(obj.get("effort"), "reasoning.effort", output_format)?;
    let explicit_enabled = parse_optional_bool(obj.get("enabled"), "reasoning.enabled", true)?;
    let max_tokens =
        parse_optional_non_negative_usize(obj.get("max_tokens"), "reasoning.max_tokens", true)?;
    let budget_tokens = parse_optional_non_negative_usize(
        obj.get("budget_tokens"),
        "reasoning.budget_tokens",
        true,
    )?;
    if let Some(summary) = obj.get("summary") {
        if !summary.is_null() && !summary.is_string() {
            return Err(ApiError::invalid_value(
                "reasoning.summary",
                "'reasoning.summary' must be a string or null".into(),
            ));
        }
    }
    let _ = parse_optional_bool(obj.get("exclude"), "reasoning.exclude", true)?;

    let enable_thinking = merge_non_conflicting_bool(
        explicit_enabled,
        effort_enable,
        "reasoning.enabled",
        "reasoning.effort",
    )?;
    let thinking_budget = match (max_tokens, budget_tokens) {
        (Some(a), Some(b)) if a != b => {
            return Err(ApiError::invalid_value(
                "reasoning.budget_tokens",
                format!(
                    "'reasoning.max_tokens' ({a}) and 'reasoning.budget_tokens' ({b}) disagree"
                ),
            ));
        }
        (Some(a), _) => Some(a),
        (None, b) => b,
    };

    Ok(ParsedChatReasoning {
        enable_thinking,
        effort,
        thinking_budget,
    })
}

impl ChatRequest {
    /// The tool set actually offered to the model, filtered by `tool_choice`.
    ///
    /// `none` offers nothing, a named choice offers exactly that function,
    /// and `auto` and `required` offer everything.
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

    /// Convert a validated request into an engine order.
    ///
    /// The engine receives the tool set already filtered by `tool_choice`,
    /// and it resolves every unset sampling and thinking field with the
    /// approved merge order.
    pub fn into_generate(self) -> GenerateParams {
        let tools = self.filtered_tools();
        let messages: Vec<Message> = self
            .messages
            .into_iter()
            .map(|message| Message {
                role: match message.role {
                    MessageRole::System => Role::System,
                    MessageRole::User => Role::User,
                    MessageRole::Assistant => Role::Assistant,
                    MessageRole::Tool => Role::Tool,
                },
                // The legacy wire form is one text part or one array;
                // the parser already produced a `Content`, so it carries
                // through unchanged. The structured form keeps the
                // legacy `Content::text(s)` byte-equivalence: an array
                // of `[Text(s)]` parses to `Content::text(s)`.
                content: message.content,
                tool_calls: message
                    .tool_calls
                    .into_iter()
                    .map(|call| ToolCall {
                        id: call.id,
                        name: call.name,
                        arguments: call.arguments,
                    })
                    .collect(),
                tool_call_id: message.tool_call_id,
                reasoning_content: message.reasoning_content,
            })
            .collect();
        let mut messages = normalize_system_messages(messages);
        if self.preserve_thinking == Some(false) {
            prune_thinking_history(&mut messages, ThinkingHistoryPolicy::ClearAll);
        }
        let tool_choice = match self.tool_choice {
            ResolvedToolChoice::None => ToolChoiceDirective::None,
            ResolvedToolChoice::Auto => ToolChoiceDirective::Auto,
            ResolvedToolChoice::Required => ToolChoiceDirective::Required,
            ResolvedToolChoice::Named(name) => ToolChoiceDirective::Named(name),
        };
        GenerateParams {
            messages,
            sampling: SamplingOverrides {
                temperature: self.temperature,
                top_p: self.top_p,
                top_k: self.top_k,
                min_p: self.min_p,
                repetition_penalty: self.repetition_penalty,
                presence_penalty: self.presence_penalty,
                frequency_penalty: self.frequency_penalty,
                banned_tokens: self.banned_tokens,
                suffix_repetition_length: self.suffix_repetition_length,
            },
            max_tokens: self.max_tokens,
            stop: self.stop,
            seed: self.seed,
            tools,
            tool_choice,
            enable_thinking: resolve_effective_enable_thinking(
                self.enable_thinking,
                self.thinking_budget,
            ),
            reasoning_effort: self.reasoning_effort,
            thinking_budget: self.thinking_budget,
            ignore_eos: self.ignore_eos,
        }
    }
}

pub(crate) fn content_plain_text(content: &Content) -> String {
    let mut text = String::new();
    for part in content.parts() {
        if let ContentPart::Text(segment) = part {
            text.push_str(segment.as_str());
        }
    }
    text
}

/// Normalize system/developer messages so strict templates (such as Qwen3.5)
/// never reject multi-system or mid-conversation system payloads:
/// - Merge leading consecutive `Role::System` turns (before any non-system
///   turn) into a single `messages[0]` `Role::System` turn joined by `"\n\n"`,
///   skipping empty leading system text.
/// - Downgrade mid-conversation `Role::System` turns (occurring after any
///   `user`, `assistant`, or `tool` turn) to `Role::User` in chronological
///   order while preserving content.
pub(crate) fn normalize_system_messages(messages: Vec<Message>) -> Vec<Message> {
    let mut out: Vec<Message> = Vec::with_capacity(messages.len());
    let mut leading_system: Vec<String> = Vec::new();
    let mut seen_non_system = false;

    for mut msg in messages {
        if msg.role == Role::System {
            if !seen_non_system {
                let text = content_plain_text(&msg.content);
                if !text.is_empty() {
                    leading_system.push(text);
                }
            } else {
                msg.role = Role::User;
                out.push(msg);
            }
        } else {
            if !seen_non_system && !leading_system.is_empty() {
                out.push(Message {
                    role: Role::System,
                    content: Content::text(leading_system.join("\n\n")),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    reasoning_content: None,
                });
                leading_system.clear();
            }
            seen_non_system = true;
            out.push(msg);
        }
    }

    if !leading_system.is_empty() {
        out.push(Message {
            role: Role::System,
            content: Content::text(leading_system.join("\n\n")),
            tool_calls: Vec::new(),
            tool_call_id: None,
            reasoning_content: None,
        });
    }

    out
}

pub(crate) fn string_field(value: Option<&Value>, field: &str) -> Result<String, ApiError> {
    match value {
        None => Err(ApiError::missing_parameter(field)),
        Some(value) => value
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| ApiError::invalid_value(field, format!("'{field}' must be a string"))),
    }
}

fn parse_messages(
    value: &Value,
    pending_videos: &mut Vec<PendingVideo>,
) -> Result<Vec<ChatMessage>, ApiError> {
    let array = value
        .as_array()
        .ok_or_else(|| ApiError::invalid_value("messages", "'messages' must be an array".into()))?;
    if array.is_empty() {
        return Err(ApiError::invalid_value(
            "messages",
            "'messages' must contain at least one message".into(),
        ));
    }
    let mut messages = Vec::with_capacity(array.len());
    let mut known_tool_call_ids: std::collections::HashSet<String> =
        std::collections::HashSet::new();
    for (index, entry) in array.iter().enumerate() {
        let message = entry.as_object().ok_or_else(|| {
            ApiError::invalid_value("messages", format!("messages[{index}] must be an object"))
        })?;
        let role = parse_role(message.get("role"), index)?;
        let at = |field: &str| format!("messages[{index}].{field}");
        for (key, value) in message {
            if value.is_null() {
                continue;
            }
            let unsupported_detail = match key.as_str() {
                "function_call" => Some(format!(
                    "{} is not supported; this server serves text chat with function tools only",
                    at(key)
                )),
                "tool_calls" if role != MessageRole::Assistant => Some(format!(
                    "{} is not supported; this server serves text chat with function tools only",
                    at(key)
                )),
                "reasoning_content" if role != MessageRole::Assistant => {
                    Some("reasoning_content is only accepted on assistant messages".to_string())
                }
                "tool_call_id" if role != MessageRole::Tool => {
                    Some(format!("{} is only accepted on tool messages", at(key)))
                }
                "audio" => Some(format!("{} is not supported by this server", at(key))),
                // Unknown client extension / metadata fields (e.g. `name`,
                // `cache_control`, `startsNewUserRequest`) are ignored
                // tolerantly, matching top-level request parsing.
                _ => None,
            };
            if let Some(detail) = unsupported_detail {
                return Err(ApiError::unsupported_parameter(at(key), detail));
            }
        }
        let reasoning_content = if role == MessageRole::Assistant {
            match message.get("reasoning_content") {
                None | Some(Value::Null) => None,
                Some(value) => Some(
                    value
                        .as_str()
                        .ok_or_else(|| {
                            ApiError::invalid_value(
                                at("reasoning_content"),
                                "must be a string".into(),
                            )
                        })?
                        .to_string(),
                ),
            }
        } else {
            None
        };
        let content = parse_content(message.get("content"), index, role, pending_videos)?;
        let tool_calls = if role == MessageRole::Assistant {
            parse_assistant_tool_calls(message.get("tool_calls"), index, &mut known_tool_call_ids)?
        } else {
            Vec::new()
        };
        let tool_call_id = if role == MessageRole::Tool {
            let id = string_field(message.get("tool_call_id"), &at("tool_call_id"))?;
            if id.is_empty() {
                return Err(ApiError::invalid_value(
                    at("tool_call_id"),
                    "must not be empty".into(),
                ));
            }
            // Do not reject when `id` is absent from `known_tool_call_ids`:
            // coding agents that compact or slide conversation history can
            // retain a recent tool result whose originating assistant call was
            // trimmed out of the window.
            Some(id)
        } else {
            None
        };
        messages.push(ChatMessage {
            role,
            content,
            tool_calls,
            tool_call_id,
            reasoning_content,
        });
    }
    Ok(messages)
}

fn parse_role(value: Option<&Value>, index: usize) -> Result<MessageRole, ApiError> {
    let field = format!("messages[{index}].role");
    let text = value
        .and_then(|value| value.as_str())
        .ok_or_else(|| ApiError::invalid_value(&field, "must be a string".into()))?;
    match text {
        "system" | "developer" => Ok(MessageRole::System),
        "user" => Ok(MessageRole::User),
        "assistant" => Ok(MessageRole::Assistant),
        "tool" => Ok(MessageRole::Tool),
        other => Err(ApiError::invalid_value(
            &field,
            format!("'{other}' is not supported; use system, developer, user, assistant or tool"),
        )),
    }
}

/// Message content: a string for every role, with `null` allowed on an
/// assistant or tool message, **or** an array of
/// ordered text and visual parts when the request carries multimodal
/// content. The array form supports `text` / `image_url` /
/// `frame_sequence` parts (D3: the OpenAI multimodal wire shape, with a
/// `frame_sequence` extension); see [`parse_content_parts`] for the
/// per-part grammar.
///
/// Visual parts are accepted on user messages only; system, assistant
/// and tool messages that carry a visual part are refused by name. The
/// legacy string form is byte-equivalent to a single text part, and
/// stays so after parsing.
fn parse_content(
    value: Option<&Value>,
    index: usize,
    role: MessageRole,
    pending_videos: &mut Vec<PendingVideo>,
) -> Result<Content, ApiError> {
    let field = format!("messages[{index}].content");
    match value {
        None | Some(Value::Null) => {
            if matches!(role, MessageRole::Assistant | MessageRole::Tool) {
                Ok(Content::default())
            } else {
                Err(ApiError::missing_parameter(&field))
            }
        }
        Some(Value::String(text)) => Ok(Content::text(text.clone())),
        Some(Value::Array(parts)) => parse_content_parts(parts, index, role, pending_videos),
        Some(_) => Err(ApiError::invalid_value(
            &field,
            "must be a string or array".into(),
        )),
    }
}

/// Parse an array content body into ordered `ContentPart` values.
///
/// The per-part grammar (D3) is the OpenAI multimodal shape:
///
/// - `{ "type": "text", "text": "..." }` — prose.
/// - `{ "type": "image_url", "image_url": { "url": "..." } }` — a single
///   frame. The URL is `data:image/{jpeg|png|webp};base64,...` for
///   inline bytes (the bytes are decoded here), or `http(s)://...` for a
///   reference (passed through to the engine, which will refuse it at
///   admission per D6).
/// - `{ "type": "frame_sequence", "frames": [{"seconds": 0.0,
///   "image_url": {"url": "..."}}, ...] }` — an ordered frame sequence.
///   Each frame reuses the `image_url` URL grammar above; the `seconds`
///   field carries the frame's timestamp as a finite `f64`.
///
/// Visual parts are accepted on user messages only. Empty arrays,
/// unknown part types, missing fields, malformed data URLs, non-finite
/// timestamps and undeclared fields all refuse with the same 400 +
/// `param` shape used elsewhere in the parser.
fn parse_content_parts(
    parts: &[Value],
    index: usize,
    role: MessageRole,
    pending_videos: &mut Vec<PendingVideo>,
) -> Result<Content, ApiError> {
    let array_field = format!("messages[{index}].content");
    if parts.is_empty() {
        return Err(ApiError::invalid_value(
            &array_field,
            format!("'{array_field}' must contain at least one part"),
        ));
    }
    let mut out: Vec<ContentPart> = Vec::with_capacity(parts.len());
    for (part_index, part) in parts.iter().enumerate() {
        let at = |field: &str| format!("messages[{index}].content[{part_index}].{field}");
        let object = part
            .as_object()
            .ok_or_else(|| ApiError::invalid_value(at(""), "must be an object".into()))?;
        let type_field = at("type");
        let kind = object
            .get("type")
            .ok_or_else(|| ApiError::missing_parameter(&type_field))?
            .as_str()
            .ok_or_else(|| {
                ApiError::invalid_value(&type_field, "'type' must be a string".into())
            })?;
        match kind {
            "text" => {
                let text_field = at("text");
                let text = object
                    .get("text")
                    .ok_or_else(|| ApiError::missing_parameter(&text_field))?
                    .as_str()
                    .ok_or_else(|| {
                        ApiError::invalid_value(&text_field, "'text' must be a string".into())
                    })?;
                if role == MessageRole::Assistant && text.is_empty() {
                    // An empty text part on an assistant message is
                    // permitted when paired with tool_calls; the array
                    // path doesn't change that rule.
                }
                out.push(ContentPart::Text(crate::engine::TextPart::from(
                    text.to_string(),
                )));
            }
            "image_url" => {
                if role != MessageRole::User {
                    return Err(ApiError::unsupported_parameter(
                        &type_field,
                        format!(
                            "'{type_field}' is not supported on {role:?} messages; visual parts are only accepted on user messages"
                        ),
                    ));
                }
                let image_url_field = at("image_url");
                let image_url = object
                    .get("image_url")
                    .ok_or_else(|| ApiError::missing_parameter(&image_url_field))?;
                let source = parse_image_url(image_url, &image_url_field)?;
                out.push(ContentPart::Visual(VisualPart {
                    kind: VisualKind::Image,
                    frames: vec![RawFrame {
                        seconds: 0.0,
                        source,
                    }],
                }));
            }
            "frame_sequence" => {
                if role != MessageRole::User {
                    return Err(ApiError::unsupported_parameter(
                        &type_field,
                        format!(
                            "'{type_field}' is not supported on {role:?} messages; visual parts are only accepted on user messages"
                        ),
                    ));
                }
                let frames_field = at("frames");
                let frames = object
                    .get("frames")
                    .ok_or_else(|| ApiError::missing_parameter(&frames_field))?;
                let frames = parse_frame_sequence_frames(frames, index, part_index)?;
                out.push(ContentPart::Visual(VisualPart {
                    kind: VisualKind::FrameSequence,
                    frames,
                }));
            }
            "video_url" => {
                if role != MessageRole::User {
                    return Err(ApiError::unsupported_parameter(
                        &type_field,
                        format!(
                            "'{type_field}' is not supported on {role:?} messages; visual parts are only accepted on user messages"
                        ),
                    ));
                }
                let video_url_field = at("video_url");
                let video_url = object
                    .get("video_url")
                    .ok_or_else(|| ApiError::missing_parameter(&video_url_field))?;
                let source = parse_video_url_value(video_url, &video_url_field)?;
                pending_videos.push(PendingVideo {
                    field: video_url_field,
                    source,
                });
                out.push(ContentPart::Visual(placeholder_visual_part()));
            }
            other => {
                return Err(ApiError::unsupported_parameter(
                    &type_field,
                    format!("'{type_field}' = '{other}' is not supported; use 'text', 'image_url', 'frame_sequence' or 'video_url'"),
                ));
            }
        }
    }
    Ok(Content::from_parts(out))
}

/// Parse a single `image_url` object into a `VisualSource`. The
/// `image_url_field` is the full path the error message points at
/// (e.g. `messages[0].content[1].image_url.url`).
pub(crate) fn parse_image_url(
    value: &Value,
    image_url_field: &str,
) -> Result<VisualSource, ApiError> {
    let object = value.as_object().ok_or_else(|| {
        ApiError::invalid_value(
            image_url_field,
            format!("'{image_url_field}' must be an object"),
        )
    })?;
    if let Some(detail) = object.get("detail") {
        if !detail.is_null() {
            let detail_field = format!("{image_url_field}.detail");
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
    let url_field = format!("{image_url_field}.url");
    let url = object
        .get("url")
        .ok_or_else(|| ApiError::missing_parameter(&url_field))?
        .as_str()
        .ok_or_else(|| ApiError::invalid_value(&url_field, "'url' must be a string".into()))?;
    if url.is_empty() {
        return Err(ApiError::invalid_value(
            &url_field,
            "'url' must not be empty".into(),
        ));
    }
    if let Some(rest) = url.strip_prefix("data:") {
        // `data:[<mediatype>][;base64],<data>` — the mediatype is
        // validated against the wire whitelist (D3) but otherwise
        // discarded: the engine probes the byte header to pick a
        // decoder, so the mime is a wire-side lint, not a contract.
        let (header, payload) = rest.split_once(',').ok_or_else(|| {
            ApiError::invalid_value(
                &url_field,
                "data URL is missing a ',' between header and payload".to_string(),
            )
        })?;
        if payload.is_empty() {
            return Err(ApiError::invalid_value(
                &url_field,
                "data URL is empty".into(),
            ));
        }
        let mut header_parts = header.split(';');
        let mime = header_parts.next().unwrap_or("");
        if !matches!(mime, "image/jpeg" | "image/png" | "image/webp") {
            return Err(ApiError::invalid_value(
                &url_field,
                format!(
                    "data URL mime '{mime}' is not supported; use image/jpeg, image/png or image/webp"
                ),
            ));
        }
        let is_base64 = header_parts.any(|part| part.eq_ignore_ascii_case("base64"));
        if !is_base64 {
            return Err(ApiError::invalid_value(
                &url_field,
                "data URL must be base64-encoded; no other encoding is accepted".to_string(),
            ));
        }
        let bytes = base64_decode(payload).map_err(|error| {
            ApiError::invalid_value(
                &url_field,
                format!("data URL base64 decode failed: {error}"),
            )
        })?;
        Ok(VisualSource::Inline(bytes))
    } else if url.starts_with("http://") || url.starts_with("https://") {
        // Wire parsing records the remote reference without performing network
        // I/O; `api::start_generation` resolves `VisualSource::Reference` into
        // `VisualSource::Inline` before engine admission.
        Ok(VisualSource::Reference(url.to_string()))
    } else {
        Err(ApiError::invalid_value(
            &url_field,
            "url must be a data URL or http(s) URL".into(),
        ))
    }
}

/// Parse the `frames` array of a `frame_sequence` part.
fn parse_frame_sequence_frames(
    value: &Value,
    message_index: usize,
    part_index: usize,
) -> Result<Vec<RawFrame>, ApiError> {
    let frames_field = format!("messages[{message_index}].content[{part_index}].frames");
    let array = value.as_array().ok_or_else(|| {
        ApiError::invalid_value(
            &frames_field,
            format!("'{frames_field}' must be a non-empty array"),
        )
    })?;
    if array.is_empty() {
        return Err(ApiError::invalid_value(
            &frames_field,
            format!("'{frames_field}' must be a non-empty array"),
        ));
    }
    let mut frames = Vec::with_capacity(array.len());
    for (frame_index, frame) in array.iter().enumerate() {
        let at = |field: &str| {
            format!("messages[{message_index}].content[{part_index}].frames[{frame_index}].{field}")
        };
        let object = frame
            .as_object()
            .ok_or_else(|| ApiError::invalid_value(at(""), "must be an object".into()))?;
        let seconds_field = at("seconds");
        let seconds_value = object
            .get("seconds")
            .ok_or_else(|| ApiError::missing_parameter(&seconds_field))?;
        let seconds = match seconds_value {
            Value::Number(number) => number.as_f64().ok_or_else(|| {
                ApiError::invalid_value(&seconds_field, "'seconds' must be a finite number".into())
            })?,
            _ => {
                return Err(ApiError::invalid_value(
                    &seconds_field,
                    "'seconds' must be a finite number".into(),
                ));
            }
        };
        if !seconds.is_finite() {
            return Err(ApiError::invalid_value(
                &seconds_field,
                "'seconds' must be a finite number".into(),
            ));
        }
        let image_url_field = at("image_url");
        let image_url = object
            .get("image_url")
            .ok_or_else(|| ApiError::missing_parameter(&image_url_field))?;
        let source = parse_image_url(image_url, &image_url_field)?;
        frames.push(RawFrame { seconds, source });
    }
    Ok(frames)
}

/// Base64 decode with the standard alphabet, returning a human-readable
/// error message. The bytes are not validated against any mime type;
/// that's the engine's job.
///
/// A self-contained, dependency-free implementation: the standard
/// base64 alphabet encodes 6 bits per character, four characters fold
/// into three bytes, and the trailing `=` or `==` padding denotes one
/// or two leftover bytes. Whitespace is ignored. The "no new
/// dependency" rule (R2 owns) keeps this inline rather than pulling
/// the `base64` crate.
const BASE64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

const BASE64_DECODE_TABLE: [u8; 256] = {
    let mut table = [0xFFu8; 256];
    let mut index = 0;
    while index < BASE64_ALPHABET.len() {
        table[BASE64_ALPHABET[index] as usize] = index as u8;
        index += 1;
    }
    table
};

/// Standard RFC 4648 Base64 encoder (with `=` padding), matching [`base64_decode`].
pub(crate) fn base64_encode(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return String::new();
    }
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
        out.push(BASE64_ALPHABET[((triple >> 18) & 0x3F) as usize] as char);
        out.push(BASE64_ALPHABET[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(BASE64_ALPHABET[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(BASE64_ALPHABET[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

pub(crate) fn base64_decode(payload: &str) -> Result<Vec<u8>, String> {
    let mut bits: u32 = 0;
    let mut collected: u8 = 0;
    let mut out: Vec<u8> = Vec::with_capacity(payload.len() * 3 / 4);
    let mut padding = 0usize;
    for byte in payload.bytes() {
        match byte {
            b'=' => padding += 1,
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'+' | b'/' => {
                if padding > 0 {
                    return Err("'=' padding is not at the end of the payload".to_string());
                }
                let v = BASE64_DECODE_TABLE[byte as usize];
                bits = (bits << 6) | u32::from(v);
                collected += 1;
                if collected == 4 {
                    out.push((bits >> 16) as u8);
                    out.push((bits >> 8) as u8);
                    out.push(bits as u8);
                    bits = 0;
                    collected = 0;
                }
            }
            b' ' | b'\n' | b'\r' | b'\t' => {} // ignore ASCII whitespace
            _ => return Err(format!("invalid character 0x{byte:02x}")),
        }
    }
    match (collected, padding) {
        (0, 0) | (0, 1) | (0, 2) => Ok(out),
        (2, 0) | (2, 2) => {
            // Two sextets carry 12 bits: the high 8 of those 12 are the
            // last byte. The `==` padding is the canonical form for
            // exactly one leftover byte.
            out.push((bits >> 4) as u8);
            Ok(out)
        }
        (3, 0) | (3, 1) => {
            // Three sextets carry 18 bits: the high 8 and the next 8
            // are the last two bytes. The `=` padding is the canonical
            // form for exactly two leftover bytes.
            out.push((bits >> 10) as u8);
            out.push((bits >> 2) as u8);
            Ok(out)
        }
        _ => Err(format!(
            "trailing partial group of {collected} characters and {padding} padding bytes"
        )),
    }
}

fn parse_assistant_tool_calls(
    value: Option<&Value>,
    index: usize,
    known_ids: &mut std::collections::HashSet<String>,
) -> Result<Vec<ToolCallInput>, ApiError> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let array = value.as_array().ok_or_else(|| {
        ApiError::invalid_value(
            format!("messages[{index}].tool_calls"),
            "must be an array".into(),
        )
    })?;
    let mut calls = Vec::with_capacity(array.len());
    for (call_index, entry) in array.iter().enumerate() {
        let at = |field: &str| format!("messages[{index}].tool_calls[{call_index}].{field}");
        let call = entry.as_object().ok_or_else(|| {
            ApiError::invalid_value(
                format!("messages[{index}].tool_calls[{call_index}]"),
                "must be an object".into(),
            )
        })?;
        let id = string_field(call.get("id"), &at("id"))?;
        if id.is_empty() {
            return Err(ApiError::invalid_value(
                at("id"),
                "must not be empty".into(),
            ));
        }
        let kind = call
            .get("type")
            .ok_or_else(|| ApiError::missing_parameter(at("type")))?;
        if kind.as_str() != Some("function") {
            return Err(ApiError::invalid_value(
                at("type"),
                "only 'function' tool calls are supported".into(),
            ));
        }
        let function = call
            .get("function")
            .and_then(|value| value.as_object())
            .ok_or_else(|| ApiError::missing_parameter(at("function")))?;
        let name = string_field(function.get("name"), &at("function.name"))?;
        if name.is_empty() {
            return Err(ApiError::invalid_value(
                at("function.name"),
                "must not be empty".into(),
            ));
        }
        let arguments: Value = match function.get("arguments") {
            None | Some(Value::Null) => Value::Object(Map::new()),
            Some(Value::Object(map)) => Value::Object(map.clone()),
            Some(Value::String(raw)) => {
                if raw.trim().is_empty() {
                    Value::Object(Map::new())
                } else {
                    match serde_json::from_str::<Value>(raw) {
                        Ok(Value::Object(map)) => Value::Object(map),
                        // History echoed back after a truncated or malformed
                        // tool call must not permanently wedge the session.
                        _ => {
                            let mut wrapper = Map::new();
                            wrapper.insert("_raw".into(), Value::String(raw.clone()));
                            Value::Object(wrapper)
                        }
                    }
                }
            }
            Some(_) => {
                return Err(ApiError::invalid_value(
                    at("function.arguments"),
                    "must be a JSON object encoded as a string".into(),
                ));
            }
        };
        if !known_ids.insert(id.clone()) {
            return Err(ApiError::invalid_value(
                at("id"),
                format!("'{id}' is used by more than one tool call"),
            ));
        }
        calls.push(ToolCallInput {
            id,
            name,
            arguments,
        });
    }
    Ok(calls)
}

/// Validate the tool definitions; the JSON Schema objects are kept verbatim.
fn parse_tools(value: &Value) -> Result<Vec<ToolSpec>, ApiError> {
    let array = value
        .as_array()
        .ok_or_else(|| ApiError::invalid_value("tools", "'tools' must be an array".into()))?;
    let mut tools = Vec::with_capacity(array.len());
    for (index, entry) in array.iter().enumerate() {
        let at = |field: &str| format!("tools[{index}].{field}");
        let tool = entry.as_object().ok_or_else(|| {
            ApiError::invalid_value(at(""), format!("tools[{index}] must be an object"))
        })?;
        let kind = tool
            .get("type")
            .ok_or_else(|| ApiError::missing_parameter(at("type")))?;
        if kind.as_str() != Some("function") {
            return Err(ApiError::unsupported_parameter(
                at("type"),
                "only 'function' tools are supported by this server".into(),
            ));
        }
        let function = tool
            .get("function")
            .and_then(|value| value.as_object())
            .ok_or_else(|| ApiError::missing_parameter(at("function")))?;
        // Tolerate harmless client/SDK metadata on function tool specs
        // (such as `strict` or `cache_control`), matching the enclosing tool
        // object and top-level request handling.
        let name = string_field(function.get("name"), &at("function.name"))?;
        if name.is_empty() {
            return Err(ApiError::invalid_value(
                at("function.name"),
                "must not be empty".into(),
            ));
        }
        if tools.iter().any(|tool: &ToolSpec| tool.name == name) {
            return Err(ApiError::invalid_value(
                at("function.name"),
                format!("'{name}' is defined more than once"),
            ));
        }
        let description = match function.get("description") {
            None | Some(Value::Null) => None,
            Some(value) => Some(
                value
                    .as_str()
                    .ok_or_else(|| {
                        ApiError::invalid_value(
                            at("function.description"),
                            "must be a string".into(),
                        )
                    })?
                    .to_string(),
            ),
        };
        let parameters = match function.get("parameters") {
            None | Some(Value::Null) => None,
            Some(value) => {
                if !value.is_object() {
                    return Err(ApiError::invalid_value(
                        at("function.parameters"),
                        "must be a JSON Schema object".into(),
                    ));
                }
                Some(value.clone())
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

fn parse_tool_choice(value: &Value, tools: &[ToolSpec]) -> Result<ResolvedToolChoice, ApiError> {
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
        Value::Object(object) => {
            if object.get("type").and_then(|value| value.as_str()) != Some("function") {
                return Err(ApiError::invalid_value(
                    "tool_choice",
                    "only '{\"type\": \"function\"}' choices are supported".into(),
                ));
            }
            let name = object
                .get("function")
                .and_then(|value| value.get("name"))
                .and_then(|value| value.as_str())
                .ok_or_else(|| {
                    ApiError::invalid_value(
                        "tool_choice",
                        "'function.name' must name one provided tool".into(),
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

pub(crate) fn require_tools(
    tools: &[ToolSpec],
    choice: ResolvedToolChoice,
) -> Result<ResolvedToolChoice, ApiError> {
    if tools.is_empty() {
        return Err(ApiError::invalid_value(
            "tool_choice",
            "'tools' must be provided when 'tool_choice' requires function calls".into(),
        ));
    }
    Ok(choice)
}

/// A bounded number field: present means within `[low, high]`.
pub(crate) fn sampling_number(
    object: &Map<String, Value>,
    field: &str,
    low: f64,
    high: f64,
) -> Result<Option<f64>, ApiError> {
    let Some(value) = object.get(field) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let number = value
        .as_f64()
        .ok_or_else(|| ApiError::invalid_value(field, format!("'{field}' must be a number")))?;
    if !number.is_finite() || !(low..=high).contains(&number) {
        return Err(ApiError::invalid_value(
            field,
            format!("'{field}' must be between {low} and {high}"),
        ));
    }
    Ok(Some(number))
}

/// A bounded number field with only a lower bound.
/// Read `field` as a number the engine can actually hold.
///
/// The engine carries this as an `f32`, so the value that has to be usable is
/// the one it receives rather than the one the JSON spelled. A value below
/// the smallest `f32` narrows to zero and one past the largest narrows to
/// infinity, and the engine refuses both because its bound is finite and
/// above `low`. Checking the narrowed value here turns such a request into a
/// `400` naming the field instead of a `500` after the request has run.
fn sampling_f32_above(
    object: &Map<String, Value>,
    field: &str,
    low: f32,
) -> Result<Option<f64>, ApiError> {
    let Some(value) = object.get(field) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let number = value
        .as_f64()
        .ok_or_else(|| ApiError::invalid_value(field, format!("'{field}' must be a number")))?;
    let narrowed = number as f32;
    if !narrowed.is_finite() || narrowed <= low {
        return Err(ApiError::invalid_value(
            field,
            format!("'{field}' must be above {low} and fit in a 32-bit float"),
        ));
    }
    Ok(Some(number))
}

pub(crate) fn integer_u32(
    object: &Map<String, Value>,
    field: &str,
) -> Result<Option<u32>, ApiError> {
    let Some(value) = object.get(field) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let number = value.as_u64().ok_or_else(|| {
        ApiError::invalid_value(field, format!("'{field}' must be a non-negative integer"))
    })?;
    let number = u32::try_from(number)
        .map_err(|_| ApiError::invalid_value(field, format!("'{field}' is out of range")))?;
    Ok(Some(number))
}

pub(crate) fn parse_stop(value: Option<&Value>, limits: &Limits) -> Result<Vec<String>, ApiError> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let list: Vec<String> = match value {
        Value::String(text) => vec![text.clone()],
        Value::Array(items) => {
            let mut list = Vec::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                let text = item.as_str().ok_or_else(|| {
                    ApiError::invalid_value("stop", format!("stop[{index}] must be a string"))
                })?;
                list.push(text.to_string());
            }
            list
        }
        _ => {
            return Err(ApiError::invalid_value(
                "stop",
                "'stop' must be a string or an array of strings".into(),
            ));
        }
    };
    if list.iter().any(|text| text.is_empty()) {
        return Err(ApiError::invalid_value(
            "stop",
            "'stop' entries must not be empty".into(),
        ));
    }
    if list.len() > limits.max_stop_strings {
        return Err(ApiError::invalid_value(
            "stop",
            format!(
                "at most {} stop strings are supported",
                limits.max_stop_strings
            ),
        ));
    }
    Ok(list)
}

/// Why a completion ended, as the response reports it.
///
/// `ToolCalls` means at least one complete call was parsed; the mechanics
/// behind it stay in [`FinishReason`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletionStop {
    Stop,
    Length,
    ToolCalls,
}

impl CompletionStop {
    pub fn as_str(self) -> &'static str {
        match self {
            CompletionStop::Stop => "stop",
            CompletionStop::Length => "length",
            CompletionStop::ToolCalls => "tool_calls",
        }
    }
}

/// The assistant message of a completion response.
#[derive(Debug, Clone, Default)]
pub struct AssistantMessage {
    pub content: String,
    pub reasoning_content: Option<String>,
    /// Rendered OpenAI tool calls, in call order.
    pub tool_calls: Vec<Value>,
}

/// Format Unix seconds as an RFC-3339 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`).
fn format_rfc3339_utc(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let secs_of_day = unix_secs % 86_400;
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;

    // Howard Hinnant's civil-from-days conversion (proleptic Gregorian calendar).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// One model object aligned with the OpenAI and Anthropic Models APIs,
/// carrying additive Genie `kind` and `capabilities` metadata.
fn model_object(model_id: &str, created: u64, kind: ModelKind, limits: &Limits) -> Value {
    json!({
        "id": model_id,
        "object": "model",
        "type": "model",
        "kind": kind.as_str(),
        "capabilities": kind.capabilities(),
        "created": created,
        "created_at": format_rfc3339_utc(created),
        "owned_by": "genie",
        "display_name": model_id,
        "context_length": limits.context,
        "max_model_len": limits.context,
        "max_input_tokens": limits.context,
        "max_tokens": limits.context,
    })
}

/// The `GET /v1/models/{model_id}` single-model body for a generative model.
pub fn model_json(model_id: &str, created: u64, limits: &Limits) -> String {
    value_string(&model_object(
        model_id,
        created,
        ModelKind::Generation,
        limits,
    ))
}

/// The `GET /v1/models/{model_id}` single-model body preserving [`ModelEntry::kind`].
pub fn model_entry_json(entry: &ModelEntry) -> String {
    value_string(&model_object(
        &entry.id,
        entry.created,
        entry.kind,
        &entry.limits,
    ))
}

/// The `GET /v1/models` list body for 0, 1, or many attached models, aligned
/// with OpenAI (`object`, `data`) and Anthropic (`data`, `first_id`, `last_id`,
/// `has_more`) Models APIs.
pub fn models_list_json(entries: &[ModelEntry]) -> String {
    let data: Vec<Value> = entries
        .iter()
        .map(|entry| model_object(&entry.id, entry.created, entry.kind, &entry.limits))
        .collect();
    let first_id = entries
        .first()
        .map(|entry| Value::String(entry.id.clone()))
        .unwrap_or(Value::Null);
    let last_id = entries
        .last()
        .map(|entry| Value::String(entry.id.clone()))
        .unwrap_or(Value::Null);
    let body = json!({
        "object": "list",
        "data": data,
        "first_id": first_id,
        "last_id": last_id,
        "has_more": false,
    });
    value_string(&body)
}

/// The `GET /v1/models` list body aligned with OpenAI (`object`, `data`)
/// and Anthropic (`data`, `first_id`, `last_id`, `has_more`) Models APIs.
pub fn models_json(model_id: &str, created: u64, limits: &Limits) -> String {
    let entry = ModelEntry::generation(
        model_id,
        created,
        *limits,
        crate::parsers::OutputFormat::QwenXml,
    );
    models_list_json(&[entry])
}

/// The non-streaming completion body.
///
/// The message always carries `tool_calls`, as an array that is empty when
/// the turn made none. A client then reads one field instead of guessing
/// whether a missing field means "no calls" or "a server that does not
/// report calls".
pub fn completion_json(
    id: &str,
    created: u64,
    model: &str,
    message: &AssistantMessage,
    stop: CompletionStop,
    usage: &Usage,
    timings: Option<&Timings>,
) -> String {
    let mut message_json = json!({
        "role": "assistant",
        "content": message.content,
        "tool_calls": message.tool_calls.clone(),
    });
    if let Some(reasoning) = &message.reasoning_content {
        message_json["reasoning_content"] = Value::String(reasoning.clone());
    }
    let mut body = json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": message_json,
            "logprobs": Value::Null,
            "finish_reason": stop.as_str(),
        }],
        "usage": usage_json(usage),
    });
    if let Some(timings) = timings {
        body["genie.timings"] = timings_json(timings);
    }
    value_string(&body)
}

/// The timing extension that rides with a completion.
///
/// The namespaced `genie.timings` entry is the one place the server's
/// timings live, beside the `genie.sampling` entry in the models metadata.
/// A request that produced no token reports a null first-token time rather
/// than a zero, because zero would claim the token arrived with the
/// request.
pub fn timings_json(timings: &Timings) -> Value {
    json!({
        "ttft_ms": timings.ttft_ms,
        "total_ms": timings.total_ms,
    })
}

/// One SSE chunk body.
///
/// The final chunk carries the real usage object; earlier chunks omit the
/// field entirely, which clients treat like OpenAI's `null`. The same holds
/// for the timing extension: the final chunk carries `genie.timings`, and
/// earlier chunks omit it.
pub fn chunk_json(
    id: &str,
    created: u64,
    model: &str,
    delta: Value,
    stop: Option<CompletionStop>,
    usage: Option<&Usage>,
    timings: Option<&Timings>,
) -> String {
    let mut chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "logprobs": Value::Null,
            "finish_reason": stop.map(|stop| Value::from(stop.as_str())).unwrap_or(Value::Null),
        }],
    });
    if let Some(usage) = usage {
        chunk["usage"] = usage_json(usage);
    }
    if let Some(timings) = timings {
        chunk["genie.timings"] = timings_json(timings);
    }
    value_string(&chunk)
}

/// One `delta.tool_calls` entry: a complete call in one increment, with the
/// same index and id the follow-up round-trips back.
pub fn tool_call_json(index: usize, id: &str, name: &str, arguments: &str) -> Value {
    json!({
        "index": index,
        "id": id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": arguments,
        },
    })
}

/// The error event body used when a stream fails mid-flight.
pub fn stream_error_json(message: &str, code: &'static str) -> String {
    value_string(&json!({
        "error": {
            "message": message,
            "type": "server_error",
            "param": Value::Null,
            "code": code,
        },
    }))
}

pub fn usage_json(usage: &Usage) -> Value {
    let cached_tokens = usage.cached_tokens.min(usage.prompt_tokens);
    json!({
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.prompt_tokens + usage.completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cached_tokens,
        },
    })
}

fn value_string(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "{}".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::FinishReason;

    fn limits() -> Limits {
        Limits {
            context: 512,
            ..Limits::default()
        }
    }

    fn base_body() -> String {
        r#"{"model":"m","messages":[{"role":"user","content":"hi"}]}"#.to_string()
    }

    fn parse(body: &str) -> Result<ChatRequest, ApiError> {
        parse_chat_request(body.as_bytes(), "m", &limits())
    }

    fn parse_error(body: &str) -> ApiError {
        parse(body).expect_err("the request must be rejected")
    }

    #[test]
    fn minimal_request_defaults_to_context_bound_output() {
        let request = parse(&base_body()).unwrap();
        assert_eq!(request.model, "m");
        assert_eq!(request.messages.len(), 1);
        assert_eq!(request.messages[0].role, MessageRole::User);
        assert_eq!(request.max_tokens, 512);
        assert!(!request.stream);
        assert_eq!(request.stop.len(), 0);
        assert_eq!(request.temperature, None);
        assert_eq!(request.tools.len(), 0);
        assert_eq!(request.tool_choice, ResolvedToolChoice::Auto);
        assert_eq!(request.banned_tokens, None);
        assert_eq!(request.suffix_repetition_length, None);
    }

    #[test]
    fn all_roles_and_sampling_fields_parse() {
        let body = r#"{"model":"m","messages":[
            {"role":"system","content":"s"},
            {"role":"assistant","content":"a"},
            {"role":"user","content":"u"}],
            "temperature":0.5,"top_p":0.9,"top_k":40,"min_p":0.05,
            "repetition_penalty":1.1,"presence_penalty":0.2,"frequency_penalty":-1.0,
            "max_tokens":10,"stop":["END"],"seed":7,"stream":true,"n":1,
            "enable_thinking":false,"reasoning_effort":"low"}"#;
        let request = parse(body).unwrap();
        assert_eq!(request.messages.len(), 3);
        assert_eq!(request.temperature, Some(0.5));
        assert_eq!(request.top_k, Some(40));
        assert_eq!(request.max_tokens, 10);
        assert_eq!(request.seed, Some(7));
        assert!(request.stream);
        assert_eq!(request.enable_thinking, Some(false));
        assert_eq!(request.reasoning_effort.as_deref(), Some("low"));
    }

    /// The engine refuses a repetition penalty that is not above 0. This
    /// layer has to refuse the same values, or the request passes validation,
    /// runs, and comes back as a 500 for a field the caller got wrong.
    #[test]
    fn a_repetition_penalty_the_engine_refuses_is_rejected_here() {
        for value in ["0", "-0.5"] {
            let body = base_body().replace(
                r#""messages":"#,
                &format!(r#""repetition_penalty":{value},"messages":"#),
            );
            let error = parse_error(&body);
            assert_eq!(error.status, 400, "repetition_penalty {value}");
            assert_eq!(error.code, "invalid_value");
            assert!(
                error.message.contains("repetition_penalty"),
                "the message must name the field, got {:?}",
                error.message
            );
        }
    }

    /// The smallest penalty the engine accepts still has to get through.
    #[test]
    fn a_positive_repetition_penalty_is_still_accepted() {
        let body = base_body().replace(
            r#""messages":"#,
            r#""repetition_penalty":0.0001,"messages":"#,
        );
        assert_eq!(parse(&body).unwrap().repetition_penalty, Some(0.0001));
    }

    /// The engine carries this as an `f32`, so the value that has to be
    /// usable is the one it receives, not the one the JSON spelled. A
    /// penalty too small to survive the narrowing becomes `0` and one too
    /// large becomes `inf`, and the engine refuses both.
    #[test]
    fn a_repetition_penalty_that_does_not_survive_the_f32_is_rejected_here() {
        for value in ["1e-50", "1e100", "-1e100"] {
            let body = base_body().replace(
                r#""messages":"#,
                &format!(r#""repetition_penalty":{value},"messages":"#),
            );
            let error = parse_error(&body);
            assert_eq!(error.status, 400, "repetition_penalty {value}");
            assert_eq!(error.code, "invalid_value");
            assert!(
                error.message.contains("repetition_penalty"),
                "the message must name the field, got {:?}",
                error.message
            );
        }
    }

    /// The smallest penalty the engine can actually hold still has to get
    /// through, so the check is not simply a range.
    #[test]
    fn a_representable_repetition_penalty_is_still_accepted() {
        for value in ["1e-40", "0.0001", "1.1", "2"] {
            let body = base_body().replace(
                r#""messages":"#,
                &format!(r#""repetition_penalty":{value},"messages":"#),
            );
            let request = parse(&body)
                .unwrap_or_else(|error| panic!("repetition_penalty {value}: {error:?}"));
            assert!(request.repetition_penalty.unwrap() > 0.0);
        }
    }

    #[test]
    fn unimplemented_top_level_fields_are_ignored_tolerantly() {
        for extra in [
            r#""response_format":{"type":"text"}"#,
            r#""logprobs":false"#,
            r#""logit_bias":{}"#,
            r#""modalities":["text"]"#,
            r#""prediction":{"type":"content","content":"x"}"#,
            r#""web_search_options":{}"#,
            r#""best_of":1"#,
            r#""echo":false"#,
        ] {
            let body = base_body().replace(r#""messages":"#, &format!(r#"{extra},"messages":"#));
            let req = parse(&body).unwrap_or_else(|err| {
                panic!("unimplemented field {extra} should be ignored: {err:?}")
            });
            assert_eq!(req.model, "m");
        }
    }

    #[test]
    fn array_content_and_tool_calls_are_rejected_not_ignored() {
        // The content-array arm is no longer a rejection (T13): an array
        // of `text` parts is one text part on the engine's side. The
        // tool_calls-in-user-role arm stays rejected.
        let request = parse(
            r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]}"#,
        )
        .unwrap();
        assert_eq!(
            request.messages[0].content,
            Content::text("hi"),
            "a single text part is byte-equivalent to the legacy string form",
        );

        let error = parse_error(
            r#"{"model":"m","messages":[{"role":"user","content":"x","tool_calls":[]}]}"#,
        );
        assert_eq!(error.code, "unsupported_parameter");
        assert_eq!(error.param.as_deref(), Some("messages[0].tool_calls"));
    }

    #[test]
    fn array_content_with_a_text_part_only_is_byte_equivalent() {
        let request = parse(
            r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}"#,
        )
        .unwrap();
        assert_eq!(
            request.messages[0].content,
            Content::from_parts(vec![
                ContentPart::Text(crate::engine::TextPart::from("a".to_string())),
                ContentPart::Text(crate::engine::TextPart::from("b".to_string())),
            ]),
        );
    }

    #[test]
    fn array_content_with_unknown_part_type_is_unsupported() {
        let error = parse_error(
            r#"{"model":"m","messages":[{"role":"user","content":[{"type":"audio_url","audio_url":{"url":"x"}}]}]}"#,
        );
        assert_eq!(error.code, "unsupported_parameter");
        assert_eq!(error.param.as_deref(), Some("messages[0].content[0].type"),);
    }

    #[test]
    fn array_content_with_visual_on_a_system_message_is_unsupported() {
        let error = parse_error(
            r#"{"model":"m","messages":[{"role":"system","content":[{"type":"text","text":"sys"},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,AA"}}]}]}"#,
        );
        assert_eq!(error.code, "unsupported_parameter");
        assert_eq!(error.param.as_deref(), Some("messages[0].content[1].type"),);
    }

    #[test]
    fn array_content_with_visual_on_an_assistant_message_is_unsupported() {
        let error = parse_error(
            r#"{"model":"m","messages":[{"role":"assistant","content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,AA"}}],"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}]}"#,
        );
        assert_eq!(error.code, "unsupported_parameter");
        assert_eq!(error.param.as_deref(), Some("messages[0].content[0].type"),);
    }

    #[test]
    fn array_content_with_visual_on_a_tool_message_is_unsupported() {
        let error = parse_error(
            r#"{"model":"m","messages":[{"role":"tool","tool_call_id":"c1","content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,AA"}}]}]}"#,
        );
        assert_eq!(error.code, "unsupported_parameter");
        assert_eq!(error.param.as_deref(), Some("messages[0].content[0].type"),);
    }

    #[test]
    fn array_content_with_empty_array_is_invalid_value() {
        let error = parse_error(r#"{"model":"m","messages":[{"role":"user","content":[]}]}"#);
        assert_eq!(error.code, "invalid_value");
        assert_eq!(error.param.as_deref(), Some("messages[0].content"));
    }

    #[test]
    fn array_content_with_image_url_missing_url_is_missing_parameter() {
        let error = parse_error(
            r#"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{}}]}]}"#,
        );
        assert_eq!(error.code, "missing_required_parameter");
        assert_eq!(
            error.param.as_deref(),
            Some("messages[0].content[0].image_url.url"),
        );
    }

    #[test]
    fn array_content_with_image_url_bad_data_url_is_invalid_value() {
        let error = parse_error(
            r#"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,!!!"}}]}]}"#,
        );
        assert_eq!(error.code, "invalid_value");
        assert_eq!(
            error.param.as_deref(),
            Some("messages[0].content[0].image_url.url"),
        );
    }

    #[test]
    fn array_content_with_image_url_bad_mime_is_invalid_value() {
        let error = parse_error(
            r#"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/gif;base64,AA=="}}]}]}"#,
        );
        assert_eq!(error.code, "invalid_value");
        assert_eq!(
            error.param.as_deref(),
            Some("messages[0].content[0].image_url.url"),
        );
    }

    #[test]
    fn array_content_with_image_url_reference_is_carried_through() {
        let request = parse(
            r#"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png","detail":"high"}}]}]}"#,
        )
        .unwrap();
        match &request.messages[0].content.parts()[0] {
            ContentPart::Visual(visual) => {
                assert_eq!(visual.kind, VisualKind::Image);
                assert_eq!(visual.frames.len(), 1);
                assert_eq!(visual.frames[0].seconds, 0.0);
                assert_eq!(
                    visual.frames[0].source,
                    VisualSource::Reference("https://example.com/a.png".to_string())
                );
            }
            _ => panic!("the image_url part must be a visual"),
        }
    }

    #[test]
    fn array_content_with_image_url_detail_validates_enum() {
        for detail in ["auto", "low", "high"] {
            let body = format!(
                r#"{{"model":"m","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,AA==","detail":"{detail}"}}}}]}}]}}"#
            );
            assert!(parse(&body).is_ok(), "detail={detail} must be accepted");
        }
        let error = parse_error(
            r#"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA==","detail":"ultra"}}]}]}"#,
        );
        assert_eq!(error.code, "invalid_value");
        assert_eq!(
            error.param.as_deref(),
            Some("messages[0].content[0].image_url.detail"),
        );
    }

    #[test]
    fn array_content_with_frame_sequence_keeps_frames_in_order() {
        let request = parse(
            r#"{"model":"m","messages":[{"role":"user","content":[{"type":"frame_sequence","frames":[{"seconds":0.0,"image_url":{"url":"data:image/jpeg;base64,AA=="}},{"seconds":0.5,"image_url":{"url":"data:image/jpeg;base64,BB=="}}]}]}]}"#,
        )
        .unwrap();
        match &request.messages[0].content.parts()[0] {
            ContentPart::Visual(visual) => {
                assert_eq!(visual.kind, VisualKind::FrameSequence);
                assert_eq!(visual.frames.len(), 2);
                assert_eq!(visual.frames[0].seconds, 0.0);
                assert_eq!(visual.frames[1].seconds, 0.5);
            }
            _ => panic!("the frame_sequence part must be a visual"),
        }
    }

    #[test]
    fn array_content_with_frame_sequence_non_finite_seconds_is_invalid_value() {
        let body = r#"{"model":"m","messages":[{"role":"user","content":[{"type":"frame_sequence","frames":[{"seconds":"x","image_url":{"url":"data:image/jpeg;base64,AA=="}}]}]}]}"#;
        let error = parse_error(body);
        assert_eq!(error.code, "invalid_value");
        assert_eq!(
            error.param.as_deref(),
            Some("messages[0].content[0].frames[0].seconds"),
        );
    }

    #[test]
    fn array_content_part_ignores_unknown_metadata_fields() {
        let req = parse(
            r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hi","extra":"x","cache_control":{"type":"ephemeral"}}]}]}"#,
        )
        .expect("unknown extension fields inside content parts should be ignored tolerantly");
        assert_eq!(req.messages[0].content, Content::text("hi"));
    }

    #[test]
    fn array_content_text_part_can_be_empty() {
        let request = parse(
            r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":""}]}]}"#,
        )
        .unwrap();
        assert_eq!(
            request.messages[0].content,
            Content::text(""),
            "an empty text part is the structured form of an empty legacy string",
        );
    }

    #[test]
    fn unknown_and_metadata_fields_are_ignored_tolerantly() {
        let body = base_body().replace(
            r#""messages":"#,
            r#""totally_new":1,"user":"u1","metadata":{"k":"v"},"store":false,"service_tier":"default","parallel_tool_calls":true,"response_format":null,"messages":"#,
        );
        let req = parse(&body).expect("unknown and harmless metadata fields should be ignored");
        assert_eq!(req.model, "m");
    }

    #[test]
    fn message_and_tool_client_extension_fields_are_ignored_tolerantly() {
        let body = r#"{
            "model":"m",
            "messages":[
                {"role":"system","content":[{"type":"text","text":"sys","cache_control":{"type":"ephemeral"}}],"name":"sys_bot"},
                {"role":"user","content":"hi","startsNewUserRequest":true,"cache_control":{"type":"ephemeral"}},
                {"role":"assistant","content":null,"reasoning_content":null,"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"read","arguments":"{}"}}]},
                {"role":"tool","tool_call_id":"c1","name":"read","content":"ok"}
            ],
            "tools":[{"type":"function","cache_control":{"type":"ephemeral"},"function":{"name":"read","description":"read file","parameters":{"type":"object"},"strict":true}}]
        }"#;
        let req = parse(body).expect("client extension metadata on messages/tools should pass");
        assert_eq!(req.messages.len(), 4);
        assert_eq!(req.tools.len(), 1);

        // Misplaced or unsupported semantic message fields remain rejected.
        for bad in [
            r#"{"model":"m","messages":[{"role":"user","content":"hi","function_call":{"name":"f"}}]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi","tool_calls":[]}]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi","tool_call_id":"c1"}]}"#,
            r#"{"model":"m","messages":[{"role":"user","content":"hi","audio":{"id":"a1"}}]}"#,
        ] {
            assert_eq!(parse_error(bad).code, "unsupported_parameter", "case={bad}");
        }
    }

    #[test]
    fn wrong_model_is_model_not_found() {
        let error = parse_error(r#"{"model":"other","messages":[{"role":"user","content":"hi"}]}"#);
        assert_eq!(error.status, 404);
        assert_eq!(error.code, "model_not_found");
    }

    #[test]
    fn value_gates_reject_the_boundary_inputs() {
        let cases: [(&str, &str, &'static str); 9] = [
            ("temperature", "3", "invalid_value"),
            ("top_p", "1.5", "invalid_value"),
            ("min_p", "-0.1", "invalid_value"),
            ("presence_penalty", "5", "invalid_value"),
            ("frequency_penalty", "-3", "invalid_value"),
            ("top_k", "-1", "invalid_value"),
            ("seed", "-1", "invalid_value"),
            ("stream", "\"yes\"", "invalid_value"),
            ("enable_thinking", "\"yes\"", "invalid_value"),
        ];
        for (field, value, code) in cases {
            let body = base_body().replace(
                r#""messages":"#,
                &format!(r#""{field}":{value},"messages":"#),
            );
            let error = parse_error(&body);
            assert_eq!(error.status, 400, "{field}");
            assert_eq!(error.code, code, "{field}");
            assert_eq!(error.param.as_deref(), Some(field), "{field}");
        }
    }

    #[test]
    fn reasoning_effort_accepts_only_current_model_values() {
        let good = base_body().replace(
            r#""messages":"#,
            r#""reasoning_effort":"medium","messages":"#,
        );
        assert_eq!(
            parse(&good).unwrap().reasoning_effort.as_deref(),
            Some("medium")
        );

        // Standard OpenAI effort aliases normalize cleanly on QwenXml.
        let high =
            base_body().replace(r#""messages":"#, r#""reasoning_effort":"high","messages":"#);
        assert_eq!(
            parse(&high).unwrap().reasoning_effort.as_deref(),
            Some("xhigh")
        );
        let minimal = base_body().replace(
            r#""messages":"#,
            r#""reasoning_effort":"minimal","messages":"#,
        );
        assert_eq!(
            parse(&minimal).unwrap().reasoning_effort.as_deref(),
            Some("low")
        );
        let none =
            base_body().replace(r#""messages":"#, r#""reasoning_effort":"none","messages":"#);
        let parsed_none = parse(&none).unwrap();
        assert_eq!(parsed_none.enable_thinking, Some(false));
        assert_eq!(parsed_none.reasoning_effort, None);

        // Conflicting `enable_thinking: true` + `reasoning_effort: "none"` returns 400.
        let conflict = base_body().replace(
            r#""messages":"#,
            r#""enable_thinking":true,"reasoning_effort":"none","messages":"#,
        );
        assert_eq!(parse_error(&conflict).code, "invalid_value");

        let bad = base_body().replace(
            r#""messages":"#,
            r#""reasoning_effort":"extreme","messages":"#,
        );
        let error = parse_error(&bad);
        assert_eq!(error.code, "invalid_value");
        assert_eq!(error.param.as_deref(), Some("reasoning_effort"));
    }

    #[test]
    fn max_tokens_bounds_are_enforced() {
        let zero = base_body().replace(r#""messages":"#, r#""max_tokens":0,"messages":"#);
        assert_eq!(parse_error(&zero).code, "invalid_value");
        let over = base_body().replace(r#""messages":"#, r#""max_tokens":513,"messages":"#);
        let error = parse_error(&over);
        assert_eq!(error.code, "invalid_value");
        assert_eq!(error.param.as_deref(), Some("max_tokens"));
        let at_cap = base_body().replace(r#""messages":"#, r#""max_tokens":512,"messages":"#);
        assert_eq!(parse(&at_cap).unwrap().max_tokens, 512);
    }

    #[test]
    fn stop_is_validated_as_a_short_list_of_non_empty_strings() {
        let array = base_body().replace(r#""messages":"#, r#""stop":["a","b"],"messages":"#);
        assert_eq!(parse(&array).unwrap().stop.len(), 2);
        let empty = base_body().replace(r#""messages":"#, r#""stop":[""],"messages":"#);
        assert_eq!(parse_error(&empty).code, "invalid_value");
        let many = base_body().replace(
            r#""messages":"#,
            r#""stop":["1","2","3","4","5"],"messages":"#,
        );
        assert_eq!(parse_error(&many).code, "invalid_value");
        let number = base_body().replace(r#""messages":"#, r#""stop":5,"messages":"#);
        assert_eq!(parse_error(&number).code, "invalid_value");
    }

    #[test]
    fn malformed_bodies_report_invalid_json() {
        assert_eq!(parse_error("{").code, "invalid_json");
        assert_eq!(parse_error("[]").code, "invalid_value");
        assert_eq!(
            parse_error(r#"{"messages":[]}"#).code,
            "missing_required_parameter"
        );
        assert_eq!(
            parse_error(r#"{"messages":[{"role":"user","content":"hi"}]}"#).code,
            "missing_required_parameter"
        );
    }

    #[test]
    fn banned_tokens_and_suffix_repetition_length_parse_and_reject() {
        let good = base_body().replacen(
            r#""messages":"#,
            r#""banned_tokens":[1,2],"suffix_repetition_length":64,"messages":"#,
            1,
        );
        let request = parse(&good).unwrap();
        assert_eq!(request.banned_tokens, Some(vec![1, 2]));
        assert_eq!(request.suffix_repetition_length, Some(64));

        let bad_token = base_body().replacen(
            r#""messages":"#,
            r#""banned_tokens":[1,"x"],"messages":"#,
            1,
        );
        assert_eq!(
            parse_error(&bad_token).param.as_deref(),
            Some("banned_tokens")
        );

        let negative = base_body().replacen(
            r#""messages":"#,
            r#""suffix_repetition_length":-1,"messages":"#,
            1,
        );
        assert_eq!(
            parse_error(&negative).param.as_deref(),
            Some("suffix_repetition_length")
        );
    }

    #[test]
    fn tool_definitions_and_choices_validate() {
        let weather = r#"{"type":"function","function":{"name":"weather",
            "description":"get weather","parameters":{"type":"object","properties":{}}}}"#;
        let body = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],
                "tools":[{weather}],"tool_choice":"auto"}}"#
        );
        let request = parse(&body).unwrap();
        assert_eq!(request.tools.len(), 1);
        assert_eq!(request.tools[0].name, "weather");
        assert_eq!(request.tool_choice, ResolvedToolChoice::Auto);

        let named = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],
                "tools":[{weather}],"tool_choice":{{"type":"function","function":{{"name":"weather"}}}}}}"#
        );
        assert_eq!(
            parse(&named).unwrap().tool_choice,
            ResolvedToolChoice::Named("weather".into())
        );

        let unknown = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],
                "tools":[{weather}],"tool_choice":{{"type":"function","function":{{"name":"nope"}}}}}}"#
        );
        assert_eq!(parse_error(&unknown).param.as_deref(), Some("tool_choice"));

        let required_without_tools =
            base_body().replace(r#""messages":"#, r#""tool_choice":"required","messages":"#);
        assert_eq!(
            parse_error(&required_without_tools).param.as_deref(),
            Some("tool_choice")
        );

        let duplicate = format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":"hi"}}],
                "tools":[{weather},{weather}]}}"#
        );
        let error = parse_error(&duplicate);
        assert_eq!(error.param.as_deref(), Some("tools[1].function.name"));
    }

    #[test]
    fn assistant_tool_calls_and_tool_results_close_the_loop() {
        let body = r#"{"model":"m","messages":[
            {"role":"user","content":"hi"},
            {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function",
             "function":{"name":"weather","arguments":"{\"city\":\"lisbon\"}"}}]},
            {"role":"tool","tool_call_id":"call_1","content":"20C"},
            {"role":"assistant","content":"It is 20C"}]}"#;
        let request = parse(body).unwrap();
        assert_eq!(request.messages[1].tool_calls.len(), 1);
        assert_eq!(
            request.messages[1].tool_calls[0].arguments["city"],
            "lisbon"
        );
        assert_eq!(request.messages[2].tool_call_id.as_deref(), Some("call_1"));
    }

    #[test]
    fn tool_results_tolerate_pruned_history_and_reject_empty_id() {
        let orphan = r#"{"model":"m","messages":[
            {"role":"user","content":"hi"},
            {"role":"tool","tool_call_id":"call_missing","content":"20C"}]}"#;
        let req = parse(orphan).expect("pruned-history tool results should be tolerated");
        assert_eq!(
            req.messages[1].tool_call_id.as_deref(),
            Some("call_missing")
        );

        let empty_id = r#"{"model":"m","messages":[
            {"role":"user","content":"hi"},
            {"role":"tool","tool_call_id":"","content":"20C"}]}"#;
        assert_eq!(
            parse_error(empty_id).param.as_deref(),
            Some("messages[1].tool_call_id")
        );
    }

    #[test]
    fn tool_call_arguments_tolerate_malformed_history_and_reject_wrong_json_type() {
        let number_arguments = r#"{"model":"m","messages":[
            {"role":"user","content":"hi"},
            {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function",
             "function":{"name":"weather","arguments":"42"}}]}]}"#;
        let req =
            parse(number_arguments).expect("non-object historical arguments should fall back");
        assert_eq!(req.messages[1].tool_calls[0].arguments["_raw"], "42");

        let broken = r#"{"model":"m","messages":[
            {"role":"user","content":"hi"},
            {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function",
             "function":{"name":"weather","arguments":"{city}"}}]}]}"#;
        let req = parse(broken).expect("truncated historical arguments should fall back");
        assert_eq!(req.messages[1].tool_calls[0].arguments["_raw"], "{city}");

        let bad_type = r#"{"model":"m","messages":[
            {"role":"user","content":"hi"},
            {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function",
             "function":{"name":"weather","arguments":42}}]}]}"#;
        assert_eq!(
            parse_error(bad_type).param.as_deref(),
            Some("messages[1].tool_calls[0].function.arguments")
        );
    }

    #[test]
    fn assistant_content_and_developer_role_and_null_optionals_are_tolerated() {
        let body = r#"{
            "model":"m",
            "temperature":null,
            "top_p":null,
            "top_k":null,
            "min_p":null,
            "repetition_penalty":null,
            "presence_penalty":null,
            "frequency_penalty":null,
            "max_tokens":null,
            "max_completion_tokens":null,
            "stop":null,
            "seed":null,
            "stream":null,
            "stream_options":null,
            "ignore_eos":null,
            "enable_thinking":null,
            "thinking_budget":null,
            "preserve_thinking":null,
            "chat_template_kwargs":null,
            "banned_tokens":null,
            "suffix_repetition_length":null,
            "n":null,
            "tools":null,
            "tool_choice":null,
            "messages":[
                {"role":"developer","content":"be helpful"},
                {"role":"user","content":"hi"},
                {"role":"assistant","content":null,"reasoning_content":"partial thought"},
                {"role":"assistant","content":null,"tool_calls":null}
            ]
        }"#;
        let request = parse(body).expect(
            "developer role, null optionals, and blank/reasoning-only assistant turns should pass",
        );
        assert_eq!(request.messages[0].role, MessageRole::System);
        assert_eq!(request.messages[2].content, Content::default());
        assert_eq!(
            request.messages[2].reasoning_content.as_deref(),
            Some("partial thought")
        );
        assert_eq!(request.messages[3].content, Content::default());
    }

    #[test]
    fn reasoning_content_round_trips_on_assistant_messages_only() {
        let body = r#"{"model":"m","messages":[
            {"role":"assistant","content":"a","reasoning_content":"thought hard"},
            {"role":"user","content":"hi"}]}"#;
        let request = parse(body).unwrap();
        assert_eq!(
            request.messages[0].reasoning_content.as_deref(),
            Some("thought hard")
        );
        let on_user = r#"{"model":"m","messages":[
            {"role":"user","content":"hi","reasoning_content":"nope"}]}"#;
        assert_eq!(parse_error(on_user).code, "unsupported_parameter");
    }

    #[test]
    fn into_generate_filters_tools_by_choice() {
        let base = r#"{"model":"m","messages":[{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"weather"}},
                     {"type":"function","function":{"name":"time"}}],"tool_choice":"auto"}"#;
        let auto = parse(base).unwrap();
        assert_eq!(auto.into_generate().tools.len(), 2);
        let none = parse(&base.replace(r#""auto""#, r#""none""#)).unwrap();
        assert_eq!(none.into_generate().tools.len(), 0);
        let named = parse(&base.replace(
            r#""auto""#,
            r#"{"type":"function","function":{"name":"time"}}"#,
        ))
        .unwrap();
        let generated = named.into_generate();
        assert_eq!(generated.tools.len(), 1);
        assert_eq!(generated.tools[0].name, "time");
    }

    #[test]
    fn completion_json_has_the_openai_shape() {
        let text = completion_json(
            "chatcmpl-x",
            1,
            "m",
            &AssistantMessage {
                content: "hello".into(),
                reasoning_content: None,
                tool_calls: Vec::new(),
            },
            CompletionStop::Stop,
            &Usage::new(2, 3),
            None,
        );
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["object"], "chat.completion");
        assert_eq!(parsed["choices"][0]["finish_reason"], "stop");
        assert_eq!(parsed["choices"][0]["message"]["role"], "assistant");
        assert_eq!(parsed["choices"][0]["message"]["content"], "hello");
        assert_eq!(parsed["usage"]["total_tokens"], 5);
        assert_eq!(parsed["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
        assert!(parsed.get("system_fingerprint").is_none());
    }

    #[test]
    fn completion_json_carries_reasoning_and_tool_calls() {
        let call = tool_call_json(0, "call_1", "weather", r#"{"city":"lisbon"}"#);
        let text = completion_json(
            "chatcmpl-x",
            1,
            "m",
            &AssistantMessage {
                content: String::new(),
                reasoning_content: Some("thinking".into()),
                tool_calls: vec![call],
            },
            CompletionStop::ToolCalls,
            &Usage::new(2, 3),
            None,
        );
        let parsed: Value = serde_json::from_str(&text).unwrap();
        let message = &parsed["choices"][0]["message"];
        assert_eq!(message["reasoning_content"], "thinking");
        assert_eq!(message["tool_calls"][0]["id"], "call_1");
        assert_eq!(
            message["tool_calls"][0]["function"]["arguments"],
            r#"{"city":"lisbon"}"#
        );
        assert_eq!(parsed["choices"][0]["finish_reason"], "tool_calls");
    }

    #[test]
    fn chunk_json_carries_role_delta_then_usage_on_finish() {
        let first = chunk_json(
            "id",
            1,
            "m",
            json!({"role":"assistant","content":""}),
            None,
            None,
            None,
        );
        let parsed: Value = serde_json::from_str(&first).unwrap();
        assert_eq!(parsed["object"], "chat.completion.chunk");
        assert_eq!(parsed["choices"][0]["delta"]["role"], "assistant");
        assert!(parsed["choices"][0]["finish_reason"].is_null());
        assert!(parsed.get("usage").is_none());

        let finish = chunk_json(
            "id",
            1,
            "m",
            json!({}),
            Some(CompletionStop::Length),
            Some(&Usage::new(1, 1)),
            None,
        );
        let parsed: Value = serde_json::from_str(&finish).unwrap();
        assert_eq!(parsed["choices"][0]["finish_reason"], "length");
        assert_eq!(parsed["usage"]["completion_tokens"], 1);
        assert_eq!(parsed["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    }

    #[test]
    fn completion_json_carries_the_timing_extension() {
        let timings = Timings {
            ttft_ms: Some(12.5),
            total_ms: 40.0,
        };
        let text = completion_json(
            "chatcmpl-x",
            1,
            "m",
            &AssistantMessage {
                content: "hello".into(),
                reasoning_content: None,
                tool_calls: Vec::new(),
            },
            CompletionStop::Stop,
            &Usage::new(2, 3),
            Some(&timings),
        );
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["genie.timings"]["ttft_ms"], 12.5);
        assert_eq!(parsed["genie.timings"]["total_ms"], 40.0);
    }

    #[test]
    fn a_request_without_a_token_reports_a_null_first_token_time() {
        let timings = Timings {
            ttft_ms: None,
            total_ms: 40.0,
        };
        let text = completion_json(
            "chatcmpl-x",
            1,
            "m",
            &AssistantMessage {
                content: String::new(),
                reasoning_content: None,
                tool_calls: Vec::new(),
            },
            CompletionStop::Stop,
            &Usage::new(2, 0),
            Some(&timings),
        );
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert!(
            parsed["genie.timings"]["ttft_ms"].is_null(),
            "no token means no first-token time"
        );
        assert_eq!(parsed["genie.timings"]["total_ms"], 40.0);
    }

    #[test]
    fn the_final_chunk_carries_the_timing_extension() {
        let timings = Timings {
            ttft_ms: Some(12.5),
            total_ms: 40.0,
        };
        let finish = chunk_json(
            "id",
            1,
            "m",
            json!({}),
            Some(CompletionStop::Length),
            Some(&Usage::new(1, 1)),
            Some(&timings),
        );
        let parsed: Value = serde_json::from_str(&finish).unwrap();
        assert_eq!(parsed["genie.timings"]["ttft_ms"], 12.5);
        assert_eq!(parsed["genie.timings"]["total_ms"], 40.0);
    }

    #[test]
    fn models_json_aligns_with_openai_and_anthropic_models_api() {
        let created = 1_729_555_200; // 2024-10-22T00:00:00Z
        let text = models_json("model-q4", created, &limits());
        let parsed: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(parsed["object"], "list");
        assert_eq!(parsed["first_id"], "model-q4");
        assert_eq!(parsed["last_id"], "model-q4");
        assert_eq!(parsed["has_more"], false);
        let model = &parsed["data"][0];
        assert_eq!(model["id"], "model-q4");
        assert_eq!(model["object"], "model");
        assert_eq!(model["type"], "model");
        assert_eq!(model["kind"], "generation");
        assert_eq!(
            model["capabilities"],
            json!(["chat", "responses", "messages"])
        );
        assert_eq!(model["created"], created);
        assert_eq!(model["created_at"], "2024-10-22T00:00:00Z");
        assert_eq!(model["owned_by"], "genie");
        assert_eq!(model["display_name"], "model-q4");
        assert_eq!(model["context_length"], 512);
        assert_eq!(model["max_model_len"], 512);
        assert_eq!(model["max_input_tokens"], 512);
        assert_eq!(model["max_tokens"], 512);
        assert!(model.get("metadata").is_none());
        assert!(model.get("meta").is_none());
        assert!(!text.contains("/Users/"));

        let single: Value =
            serde_json::from_str(&model_json("model-q4", created, &limits())).unwrap();
        assert_eq!(&single, model);
    }

    #[test]
    fn format_rfc3339_utc_handles_epoch_and_leap_day() {
        assert_eq!(format_rfc3339_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_rfc3339_utc(1_709_251_199), "2024-02-29T23:59:59Z");
        assert_eq!(format_rfc3339_utc(1_729_555_200), "2024-10-22T00:00:00Z");
    }

    #[test]
    fn finish_reason_stays_mechanical() {
        assert_eq!(FinishReason::Stop.as_str(), "stop");
        assert_eq!(FinishReason::Length.as_str(), "length");
    }

    #[test]
    fn usage_json_reports_cached_tokens_across_cold_write_and_partial_hit() {
        for (usage, expected_cached) in [
            (Usage::new(100, 12), 0),
            (Usage::new(100, 12).with_cache(0, 96), 0),
            (Usage::new(140, 15).with_cache(64, 64), 64),
        ] {
            let body = completion_json(
                "chatcmpl-u",
                1,
                "m",
                &AssistantMessage::default(),
                CompletionStop::Stop,
                &usage,
                None,
            );
            let parsed: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(parsed["usage"]["prompt_tokens"], usage.prompt_tokens);
            assert_eq!(
                parsed["usage"]["completion_tokens"],
                usage.completion_tokens
            );
            assert_eq!(
                parsed["usage"]["total_tokens"],
                usage.prompt_tokens + usage.completion_tokens
            );
            assert_eq!(
                parsed["usage"]["prompt_tokens_details"]["cached_tokens"],
                expected_cached
            );

            let sse = chunk_json(
                "chatcmpl-u",
                1,
                "m",
                json!({}),
                Some(CompletionStop::Stop),
                Some(&usage),
                None,
            );
            let sse_parsed: Value = serde_json::from_str(&sse).unwrap();
            assert_eq!(sse_parsed["usage"]["prompt_tokens"], usage.prompt_tokens);
            assert_eq!(
                sse_parsed["usage"]["prompt_tokens_details"]["cached_tokens"],
                expected_cached
            );
        }
    }

    #[test]
    fn thinking_budget_chat_template_kwargs_and_preserve_thinking_parse_and_prune() {
        let req_str = r#"{
            "model":"m",
            "thinking_budget": 32,
            "chat_template_kwargs": {"enable_thinking": true, "preserve_thinking": false},
            "messages":[
                {"role":"user","content":"q1"},
                {"role":"assistant","content":"a1","reasoning_content":"r1"},
                {"role":"user","content":"q2"},
                {"role":"assistant","content":"a2","reasoning_content":"r2"},
                {"role":"user","content":"q3"}
            ]
        }"#;
        let parsed = parse(req_str).unwrap();
        assert_eq!(parsed.thinking_budget, Some(32));
        assert_eq!(parsed.enable_thinking, Some(true));
        assert_eq!(parsed.preserve_thinking, Some(false));

        let params = parsed.into_generate();
        assert_eq!(params.thinking_budget, Some(32));
        assert_eq!(params.enable_thinking, Some(true));
        assert_eq!(params.messages[1].reasoning_content, None);
        assert_eq!(params.messages[3].reasoning_content, None);

        // Zero budget with unset enable_thinking disables thinking cleanly.
        let zero_budget = parse(
            r#"{"model":"m","thinking_budget":0,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        assert_eq!(zero_budget.thinking_budget, Some(0));
        let zero_params = zero_budget.into_generate();
        assert_eq!(zero_params.enable_thinking, Some(false));
        assert_eq!(zero_params.thinking_budget, Some(0));

        // Conflicting top-level vs chat_template_kwargs values reject with 400.
        let conflict = parse_error(
            r#"{"model":"m","enable_thinking":true,"chat_template_kwargs":{"enable_thinking":false},"messages":[{"role":"user","content":"hi"}]}"#,
        );
        assert_eq!(conflict.status, 400);
        assert_eq!(conflict.code, "invalid_value");

        let preserve_conflict = parse_error(
            r#"{"model":"m","preserve_thinking":true,"chat_template_kwargs":{"preserve_thinking":false},"messages":[{"role":"user","content":"hi"}]}"#,
        );
        assert_eq!(preserve_conflict.status, 400);
        assert_eq!(preserve_conflict.code, "invalid_value");

        // Negative or non-integer thinking_budget rejects with 400.
        for bad in ["-1", "1.5", "\"32\"", "true"] {
            let body = format!(
                r#"{{"model":"m","thinking_budget":{bad},"messages":[{{"role":"user","content":"hi"}}]}}"#
            );
            let err = parse_error(&body);
            assert_eq!(err.status, 400);
            assert_eq!(err.code, "invalid_value");
            assert_eq!(err.param.as_deref(), Some("thinking_budget"));
        }

        // Unknown keys inside chat_template_kwargs are ignored tolerantly.
        let extra_kwarg = parse(
            r#"{"model":"m","chat_template_kwargs":{"enable_thinking":false,"unknown_flag":true},"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .expect("unknown chat_template_kwargs keys should be ignored");
        assert_eq!(extra_kwarg.enable_thinking, Some(false));
    }

    #[test]
    fn stream_options_parses_valid_shapes_and_rejects_bad_inputs() {
        let omitted = parse(&base_body()).unwrap();
        assert_eq!(omitted.stream_options, None);

        let empty_obj = parse(
            r#"{"model":"m","stream":true,"stream_options":{},"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        assert_eq!(
            empty_obj.stream_options,
            Some(StreamOptions {
                include_usage: None
            })
        );

        let with_false = parse(
            r#"{"model":"m","stream":true,"stream_options":{"include_usage":false},"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        assert_eq!(
            with_false.stream_options,
            Some(StreamOptions {
                include_usage: Some(false)
            })
        );

        let with_true = parse(
            r#"{"model":"m","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        assert_eq!(
            with_true.stream_options,
            Some(StreamOptions {
                include_usage: Some(true)
            })
        );

        for bad in ["true", "[]", r#""include_usage""#, "42"] {
            let body = format!(
                r#"{{"model":"m","stream_options":{bad},"messages":[{{"role":"user","content":"hi"}}]}}"#
            );
            let err = parse_error(&body);
            assert_eq!(err.status, 400, "stream_options={bad}");
            assert_eq!(err.code, "invalid_value");
            assert_eq!(err.param.as_deref(), Some("stream_options"));
        }

        let bad_nested = parse_error(
            r#"{"model":"m","stream_options":{"include_usage":"yes"},"messages":[{"role":"user","content":"hi"}]}"#,
        );
        assert_eq!(bad_nested.status, 400);
        assert_eq!(bad_nested.code, "invalid_value");
        assert_eq!(
            bad_nested.param.as_deref(),
            Some("stream_options.include_usage")
        );

        let unknown_nested = parse(
            r#"{"model":"m","stream_options":{"include_usage":true,"unknown_key":true},"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .expect("unknown stream_options keys should be ignored tolerantly");
        assert_eq!(
            unknown_nested.stream_options,
            Some(StreamOptions {
                include_usage: Some(true)
            })
        );
    }

    #[test]
    fn max_completion_tokens_aliases_and_validates_against_max_tokens() {
        let alias_only = parse(
            r#"{"model":"m","max_completion_tokens":128,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        assert_eq!(alias_only.max_tokens, 128);
        assert_eq!(alias_only.into_generate().max_tokens, 128);

        let identical = parse(
            r#"{"model":"m","max_tokens":64,"max_completion_tokens":64,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        assert_eq!(identical.max_tokens, 64);

        let conflict = parse_error(
            r#"{"model":"m","max_tokens":64,"max_completion_tokens":128,"messages":[{"role":"user","content":"hi"}]}"#,
        );
        assert_eq!(conflict.status, 400);
        assert_eq!(conflict.code, "invalid_value");
        assert_eq!(conflict.param.as_deref(), Some("max_completion_tokens"));

        for bad in ["0", "-5", "\"64\"", "513"] {
            let body = format!(
                r#"{{"model":"m","max_completion_tokens":{bad},"messages":[{{"role":"user","content":"hi"}}]}}"#
            );
            let err = parse_error(&body);
            assert_eq!(err.status, 400, "max_completion_tokens={bad}");
            assert_eq!(err.code, "invalid_value");
            assert_eq!(err.param.as_deref(), Some("max_completion_tokens"));
        }
    }

    #[test]
    fn ignore_eos_defaults_false_propagates_and_rejects_non_booleans() {
        let default_req = parse(&base_body()).unwrap();
        assert!(!default_req.ignore_eos);
        assert!(!default_req.into_generate().ignore_eos);

        let true_req =
            parse(r#"{"model":"m","ignore_eos":true,"messages":[{"role":"user","content":"hi"}]}"#)
                .unwrap();
        assert!(true_req.ignore_eos);
        assert!(true_req.into_generate().ignore_eos);

        for bad in ["1", "\"true\"", "{}"] {
            let body = format!(
                r#"{{"model":"m","ignore_eos":{bad},"messages":[{{"role":"user","content":"hi"}}]}}"#
            );
            let err = parse_error(&body);
            assert_eq!(err.status, 400, "ignore_eos={bad}");
            assert_eq!(err.code, "invalid_value");
            assert_eq!(err.param.as_deref(), Some("ignore_eos"));
        }
    }

    #[test]
    fn chat_reasoning_object_parses_effort_enabled_and_budget() {
        let with_effort = parse(
            r#"{"model":"m","reasoning":{"effort":"high","summary":"auto"},"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        assert_eq!(with_effort.reasoning_effort.as_deref(), Some("xhigh"));
        assert_eq!(with_effort.enable_thinking, None);

        let disabled = parse(
            r#"{"model":"m","reasoning":{"enabled":false},"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        assert_eq!(disabled.enable_thinking, Some(false));

        let with_budget = parse(
            r#"{"model":"m","reasoning":{"effort":"low","max_tokens":256,"exclude":false},"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        assert_eq!(with_budget.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(with_budget.thinking_budget, Some(256));

        let null_reasoning =
            parse(r#"{"model":"m","reasoning":null,"messages":[{"role":"user","content":"hi"}]}"#)
                .unwrap();
        assert_eq!(null_reasoning.reasoning_effort, None);
        assert_eq!(null_reasoning.enable_thinking, None);

        let conflict = parse_error(
            r#"{"model":"m","reasoning_effort":"low","reasoning":{"effort":"high"},"messages":[{"role":"user","content":"hi"}]}"#,
        );
        assert_eq!(conflict.status, 400);
        assert_eq!(conflict.code, "invalid_value");

        let bad_type = parse_error(
            r#"{"model":"m","reasoning":"high","messages":[{"role":"user","content":"hi"}]}"#,
        );
        assert_eq!(bad_type.status, 400);
        assert_eq!(bad_type.param.as_deref(), Some("reasoning"));
    }

    #[test]
    fn into_generate_merges_leading_system_and_downgrades_mid_conversation_system() {
        let req = parse(
            r#"{
                "model": "m",
                "messages": [
                    {"role": "system", "content": ""},
                    {"role": "system", "content": "Base policy."},
                    {"role": "developer", "content": "Extra policy."},
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello"},
                    {"role": "system", "content": "Mid reminder"},
                    {"role": "developer", "content": [{"type": "text", "text": "Tool note"}]},
                    {"role": "user", "content": "Next"}
                ]
            }"#,
        )
        .unwrap();

        let params = req.into_generate();
        assert_eq!(params.messages.len(), 6);
        assert_eq!(params.messages[0].role, Role::System);
        assert_eq!(
            content_plain_text(&params.messages[0].content),
            "Base policy.\n\nExtra policy."
        );
        assert_eq!(params.messages[1].role, Role::User);
        assert_eq!(params.messages[2].role, Role::Assistant);
        assert_eq!(params.messages[3].role, Role::User);
        assert_eq!(
            content_plain_text(&params.messages[3].content),
            "Mid reminder"
        );
        assert_eq!(params.messages[4].role, Role::User);
        assert_eq!(content_plain_text(&params.messages[4].content), "Tool note");
        assert_eq!(params.messages[5].role, Role::User);
        assert!(params
            .messages
            .iter()
            .skip(1)
            .all(|msg| msg.role != Role::System));
    }

    #[test]
    fn into_generate_skips_all_empty_leading_system_messages() {
        let req = parse(
            r#"{
                "model": "m",
                "messages": [
                    {"role": "system", "content": ""},
                    {"role": "user", "content": "Hi"}
                ]
            }"#,
        )
        .unwrap();

        let params = req.into_generate();
        assert_eq!(params.messages.len(), 1);
        assert_eq!(params.messages[0].role, Role::User);
        assert_eq!(content_plain_text(&params.messages[0].content), "Hi");
    }

    #[test]
    fn deepseek_v4_numeric_and_alias_reasoning_effort_validation() {
        let limits = Limits::default();
        let parse_ds = |extra: &str| {
            let body =
                format!(r#"{{"model":"m",{extra}"messages":[{{"role":"user","content":"hi"}}]}}"#);
            parse_chat_request_for_format(
                body.as_bytes(),
                "m",
                &limits,
                crate::parsers::OutputFormat::DeepSeekV4,
            )
        };

        let int_50 = parse_ds(r#""reasoning_effort":50,"#).unwrap();
        assert_eq!(int_50.reasoning_effort.as_deref(), Some("50"));
        assert_eq!(int_50.enable_thinking, None);

        let int_0 = parse_ds(r#""reasoning_effort":0,"#).unwrap();
        assert_eq!(int_0.reasoning_effort, None);
        assert_eq!(int_0.enable_thinking, Some(false));

        let str_75 = parse_ds(r#""reasoning_effort":"75","#).unwrap();
        assert_eq!(str_75.reasoning_effort.as_deref(), Some("75"));

        for (alias, expected) in [
            ("\"low\"", Some("25")),
            ("\"MINIMAL\"", Some("25")),
            ("\"medium\"", Some("50")),
            ("\"high\"", Some("75")),
            ("\"xhigh\"", Some("90")),
            ("\"max\"", Some("100")),
            ("\"1\"", Some("1")),
            ("\"100\"", Some("100")),
            ("1", Some("1")),
            ("100", Some("100")),
        ] {
            let req = parse_ds(&format!(r#""reasoning_effort":{alias},"#)).unwrap();
            assert_eq!(req.reasoning_effort.as_deref(), expected, "alias={alias}");
            assert_eq!(req.enable_thinking, None, "alias={alias}");
        }

        for disable in ["0", "\"0\"", "\"none\"", "\"OFF\"", "\"no_think\""] {
            let req = parse_ds(&format!(r#""reasoning_effort":{disable},"#)).unwrap();
            assert_eq!(req.reasoning_effort, None, "disable={disable}");
            assert_eq!(req.enable_thinking, Some(false), "disable={disable}");
        }

        // Nested `reasoning.effort` and `chat_template_kwargs.reasoning_effort` also accept ints.
        let nested = parse_ds(r#""reasoning":{"effort":42},"#).unwrap();
        assert_eq!(nested.reasoning_effort.as_deref(), Some("42"));
        let kwargs = parse_ds(r#""chat_template_kwargs":{"reasoning_effort":88},"#).unwrap();
        assert_eq!(kwargs.reasoning_effort.as_deref(), Some("88"));

        // Conflicts return 400.
        let conflict = parse_ds(r#""enable_thinking":true,"reasoning_effort":0,"#).unwrap_err();
        assert_eq!(conflict.status, 400);
        let kw_conflict =
            parse_ds(r#""reasoning_effort":25,"chat_template_kwargs":{"reasoning_effort":50},"#)
                .unwrap_err();
        assert_eq!(kw_conflict.status, 400);

        // Invalid numeric/float/out-of-range/unknown values return 400.
        for bad in [
            "50.0",
            "50.5",
            "\"50.5\"",
            "-1",
            "\"-1\"",
            "101",
            "\"101\"",
            "true",
            "[]",
            "{}",
            "\"turbo\"",
            "\"\"",
        ] {
            let err = parse_ds(&format!(r#""reasoning_effort":{bad},"#)).unwrap_err();
            assert_eq!(err.status, 400, "bad={bad}");
            assert_eq!(err.param.as_deref(), Some("reasoning_effort"));
        }

        // Non-DeepSeekV4 formats reject numeric integers and numeric strings.
        for fmt in [
            crate::parsers::OutputFormat::QwenXml,
            crate::parsers::OutputFormat::Qwen4,
            crate::parsers::OutputFormat::MuseGlimmer,
        ] {
            for val in ["50", "\"50\""] {
                let body = format!(
                    r#"{{"model":"m","reasoning_effort":{val},"messages":[{{"role":"user","content":"hi"}}]}}"#
                );
                let err =
                    parse_chat_request_for_format(body.as_bytes(), "m", &limits, fmt).unwrap_err();
                assert_eq!(err.status, 400, "fmt={fmt:?} val={val}");
            }
        }
    }
}
