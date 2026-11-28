//! Chat template rendering and streaming output framing for `Inkling2Loop`
//! (`thinkingmachines/Inkling-2-Mini`).
//!
//! Mirrors the checkpoint's `chat_template.jinja` and `response_template` rules:
//! - Optional `tool_declare` system message with canonical sorted-key compact JSON.
//! - `Thinking effort level: <num>` system message injected prior to the first
//!   non-system turn (or at the end when only system turns are present).
//! - Role headers (`<|message_system|>`, `<|message_user|>`, `<|message_model|>`,
//!   `<|message_tool|><name>`), `<|content_thinking|>`, `<|content_text|>`,
//!   `<|content_invoke_tool_json|>`, `<|end_message|>`, and
//!   `<|content_model_end_sampling|>`.
//! - Token-level streaming output state machine (`InklingStreamAdapter`) that
//!   strips Inkling structural framing tokens and translates `<|content_thinking|>`,
//!   `<|content_text|>`, and `<|content_invoke_tool_json|>` blocks into the
//!   `<think>`/`</think>` and `<tool_call>` markers consumed by the HTTP wire layer.

use std::collections::BTreeMap;
use std::fmt;

use serde_json::{Map, Value};

/// Special token strings used by `Inkling2Loop` chat turns.
pub const TOK_MESSAGE_USER: &str = "<|message_user|>";
pub const TOK_MESSAGE_MODEL: &str = "<|message_model|>";
pub const TOK_MESSAGE_SYSTEM: &str = "<|message_system|>";
pub const TOK_MESSAGE_TOOL: &str = "<|message_tool|>";
pub const TOK_CONTENT_TEXT: &str = "<|content_text|>";
pub const TOK_CONTENT_THINKING: &str = "<|content_thinking|>";
pub const TOK_CONTENT_IMAGE: &str = "<|content_image|>";
pub const TOK_IMAGE_PLACEHOLDER: &str = "<|unused_200054|>";
pub const TOK_CONTENT_XML: &str = "<|content_xml|>";
pub const TOK_CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const TOK_END_MESSAGE: &str = "<|end_message|>";
pub const TOK_END_SAMPLING: &str = "<|content_model_end_sampling|>";

/// Errors returned when rendering an `Inkling2Loop` chat prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatError {
    /// `reasoning_effort` named an unknown preset or out-of-range float.
    InvalidReasoningEffort(String),
    /// Image content appeared on a role other than `user` or `tool`.
    InvalidImageRole,
    /// Audio content was supplied, which `Inkling2Loop` refuses.
    AudioUnsupported,
    /// An unknown multimodal content part type was supplied.
    UnsupportedPart(String),
    /// An assistant turn's explicit `name` disagreed with its tool call name.
    MismatchedAssistantToolName { assistant: String, tool: String },
    /// Tool call arguments were not a JSON object.
    InvalidToolArguments(String),
    /// Placeholder image token count in the rendered prompt disagreed with attached images.
    ImagePlaceholderMismatch { expected: usize, found: usize },
}

impl fmt::Display for ChatError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidReasoningEffort(val) => {
                write!(formatter, "unknown or out-of-range reasoning_effort: {val}")
            }
            Self::InvalidImageRole => {
                formatter.write_str("image content is only supported for user and tool messages")
            }
            Self::AudioUnsupported => formatter.write_str("Inkling 2 does not accept audio input"),
            Self::UnsupportedPart(kind) => {
                write!(formatter, "unsupported content part type: {kind}")
            }
            Self::MismatchedAssistantToolName { assistant, tool } => write!(
                formatter,
                "assistant name {assistant} does not match its tool call {tool}"
            ),
            Self::InvalidToolArguments(reason) => {
                write!(formatter, "invalid tool call arguments: {reason}")
            }
            Self::ImagePlaceholderMismatch { expected, found } => write!(
                formatter,
                "image placeholder mismatch: expected {expected} placeholders, found {found}"
            ),
        }
    }
}

impl std::error::Error for ChatError {}

/// Role of one chat message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

impl ChatRole {
    const fn role_token(self) -> &'static str {
        match self {
            Self::User => TOK_MESSAGE_USER,
            Self::Assistant => TOK_MESSAGE_MODEL,
            Self::System => TOK_MESSAGE_SYSTEM,
            Self::Tool => TOK_MESSAGE_TOOL,
        }
    }
}

/// One structured part of a multi-part message body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatContentPart {
    Text(String),
    Image,
    Audio,
    Unsupported(String),
}

/// Body of a chat turn (`string` vs array of content parts in `chat_template.jinja`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatTurnContent {
    Text(String),
    Parts(Vec<ChatContentPart>),
}

/// One assistant tool call in conversation history.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatToolCall {
    pub id: Option<String>,
    pub name: String,
    pub arguments: Map<String, Value>,
}

/// One message turn fed into [`render_chat_prompt`].
#[derive(Debug, Clone, PartialEq)]
pub struct ChatTurn {
    pub role: ChatRole,
    pub name: Option<String>,
    pub tool_call_id: Option<String>,
    pub content: ChatTurnContent,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ChatToolCall>,
}

/// One tool specification declared for tool calling.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatToolSpec {
    pub tool_type: String,
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// Options controlling `Inkling2Loop` chat prompt rendering.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChatRenderOptions {
    pub tools: Vec<ChatToolSpec>,
    pub reasoning_effort: Option<String>,
    pub enable_thinking: Option<bool>,
}

fn canonicalize_value(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut sorted: BTreeMap<&str, Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.as_str(), canonicalize_value(v));
            }
            let mut out = Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k.to_string(), v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_value).collect()),
        other => other.clone(),
    }
}

fn compact_sorted_json(value: &Value) -> String {
    let canonical = canonicalize_value(value);
    serde_json::to_string(&canonical).unwrap_or_else(|_| "{}".to_string())
}

fn resolve_effort_string(
    reasoning_effort: Option<&str>,
    enable_thinking: Option<bool>,
) -> Result<String, ChatError> {
    if let Some(raw) = reasoning_effort {
        let key = raw.trim();
        let num = match key {
            "none" => 0.0f64,
            "minimal" => 0.1,
            "low" => 0.2,
            "medium" => 0.7,
            "high" => 0.9,
            "xhigh" | "max" => 0.99,
            _ => {
                return Err(ChatError::InvalidReasoningEffort(raw.to_string()));
            }
        };
        if !(0.0..=0.99).contains(&num) {
            return Err(ChatError::InvalidReasoningEffort(raw.to_string()));
        }
        if num == 0.0 {
            return Ok("0".to_string());
        }
        return Ok(format!("{num}"));
    }
    if enable_thinking == Some(false) {
        Ok("0".to_string())
    } else {
        Ok("0.9".to_string())
    }
}

fn emit_thinking_effort(out: &mut String, effort: &str) {
    out.push_str(TOK_MESSAGE_SYSTEM);
    out.push_str(TOK_CONTENT_TEXT);
    out.push_str("Thinking effort level: ");
    out.push_str(effort);
    out.push_str(TOK_END_MESSAGE);
}

/// Render `turns` and `options` according to `Inkling-2-Mini`'s `chat_template.jinja`.
pub fn render_chat_prompt(
    turns: &[ChatTurn],
    options: &ChatRenderOptions,
) -> Result<String, ChatError> {
    let effort =
        resolve_effort_string(options.reasoning_effort.as_deref(), options.enable_thinking)?;
    let mut out = String::new();

    if !options.tools.is_empty() {
        let mut specs = Vec::with_capacity(options.tools.len());
        for tool in &options.tools {
            let mut spec = Map::with_capacity(4);
            spec.insert(
                "description".to_string(),
                Value::String(tool.description.clone()),
            );
            spec.insert("name".to_string(), Value::String(tool.name.clone()));
            let params = if tool.parameters.is_null() {
                Value::Object(Map::new())
            } else {
                canonicalize_value(&tool.parameters)
            };
            spec.insert("parameters".to_string(), params);
            let tool_type = if tool.tool_type.is_empty() {
                "function".to_string()
            } else {
                tool.tool_type.clone()
            };
            spec.insert("type".to_string(), Value::String(tool_type));
            specs.push(Value::Object(spec));
        }
        out.push_str(TOK_MESSAGE_SYSTEM);
        out.push_str("tool_declare");
        out.push_str(TOK_CONTENT_XML);
        out.push_str(&compact_sorted_json(&Value::Array(specs)));
        out.push_str(TOK_END_MESSAGE);
    }

    let mut effort_emitted = false;
    for turn in turns {
        if !effort_emitted && turn.role != ChatRole::System {
            emit_thinking_effort(&mut out, &effort);
            effort_emitted = true;
        }

        let mut rtok = String::from(turn.role.role_token());
        match turn.role {
            ChatRole::Tool => {
                if let Some(name) = turn.name.as_deref().filter(|n| !n.is_empty()) {
                    rtok.push_str(name);
                } else if let Some(call_id) =
                    turn.tool_call_id.as_deref().filter(|id| !id.is_empty())
                {
                    let mut matched_name: Option<&str> = None;
                    for prev in turns {
                        if prev.role == ChatRole::Assistant {
                            for tc in &prev.tool_calls {
                                if tc.id.as_deref() == Some(call_id) {
                                    matched_name = Some(tc.name.as_str());
                                }
                            }
                        }
                    }
                    if let Some(name) = matched_name {
                        rtok.push_str(name);
                    }
                }
            }
            ChatRole::Assistant => {
                if let Some(name) = turn.name.as_deref().filter(|n| !n.is_empty()) {
                    rtok.push_str(name);
                }
            }
            ChatRole::System | ChatRole::User => {}
        }

        let has_reasoning = turn
            .reasoning_content
            .as_deref()
            .is_some_and(|r| !r.is_empty());
        if turn.role == ChatRole::Assistant {
            if let Some(reasoning) = turn.reasoning_content.as_deref().filter(|r| !r.is_empty()) {
                out.push_str(&rtok);
                out.push_str(TOK_CONTENT_THINKING);
                out.push_str(reasoning);
                out.push_str(TOK_END_MESSAGE);
            }
        }

        match &turn.content {
            ChatTurnContent::Text(text) => {
                let suppress_empty_assistant = turn.role == ChatRole::Assistant
                    && (!turn.tool_calls.is_empty() || has_reasoning);
                if !text.is_empty() || !suppress_empty_assistant {
                    out.push_str(&rtok);
                    out.push_str(TOK_CONTENT_TEXT);
                    out.push_str(text);
                    out.push_str(TOK_END_MESSAGE);
                }
            }
            ChatTurnContent::Parts(parts) => {
                for part in parts {
                    match part {
                        ChatContentPart::Text(text) => {
                            out.push_str(&rtok);
                            out.push_str(TOK_CONTENT_TEXT);
                            out.push_str(text);
                            out.push_str(TOK_END_MESSAGE);
                        }
                        ChatContentPart::Image => {
                            if !matches!(turn.role, ChatRole::User | ChatRole::Tool) {
                                return Err(ChatError::InvalidImageRole);
                            }
                            out.push_str(&rtok);
                            out.push_str(TOK_CONTENT_IMAGE);
                            out.push_str(TOK_IMAGE_PLACEHOLDER);
                            out.push_str(TOK_END_MESSAGE);
                        }
                        ChatContentPart::Audio => return Err(ChatError::AudioUnsupported),
                        ChatContentPart::Unsupported(kind) => {
                            return Err(ChatError::UnsupportedPart(kind.clone()));
                        }
                    }
                }
            }
        }

        if turn.role == ChatRole::Assistant && !turn.tool_calls.is_empty() {
            for tc in &turn.tool_calls {
                if let Some(assistant_name) = turn.name.as_deref().filter(|n| !n.is_empty()) {
                    if assistant_name != tc.name {
                        return Err(ChatError::MismatchedAssistantToolName {
                            assistant: assistant_name.to_string(),
                            tool: tc.name.clone(),
                        });
                    }
                }
                let name_json =
                    serde_json::to_string(&tc.name).unwrap_or_else(|_| "\"\"".to_string());
                let mut sorted_keys: Vec<&String> = tc.arguments.keys().collect();
                sorted_keys.sort();
                out.push_str(TOK_MESSAGE_MODEL);
                out.push_str(&tc.name);
                out.push_str(TOK_CONTENT_INVOKE_TOOL_JSON);
                out.push_str("{\"name\":");
                out.push_str(&name_json);
                out.push_str(",\"args\":{");
                for (idx, key) in sorted_keys.iter().enumerate() {
                    if idx > 0 {
                        out.push(',');
                    }
                    let key_json =
                        serde_json::to_string(*key).unwrap_or_else(|_| "\"\"".to_string());
                    let val_json = compact_sorted_json(&tc.arguments[*key]);
                    out.push_str(&key_json);
                    out.push(':');
                    out.push_str(&val_json);
                }
                out.push_str("}}");
                out.push_str(TOK_END_MESSAGE);
            }
        }

        if turn.role == ChatRole::Assistant {
            out.push_str(TOK_END_SAMPLING);
        }
    }

    if !effort_emitted {
        emit_thinking_effort(&mut out, &effort);
    }

    Ok(out)
}

/// Expanded token sequence paired with `(start_index, token_count)` image spans.
pub type ExpandedImageTokens = (Vec<u32>, Vec<(usize, usize)>);

/// Expand each single `image_placeholder_id` (`<|unused_200054|>`) in `tokens` into
/// `merged_token_counts[i]` consecutive copies, returning `(expanded_tokens, spans)` where
/// each span is `(start_index, token_count)`.
pub fn expand_image_placeholder_tokens(
    tokens: &[u32],
    image_placeholder_id: u32,
    merged_token_counts: &[usize],
) -> Result<ExpandedImageTokens, ChatError> {
    if merged_token_counts.is_empty() {
        let found = tokens
            .iter()
            .filter(|&&t| t == image_placeholder_id)
            .count();
        if found != 0 {
            return Err(ChatError::ImagePlaceholderMismatch { expected: 0, found });
        }
        return Ok((tokens.to_vec(), Vec::new()));
    }
    let extra: usize = merged_token_counts
        .iter()
        .map(|&n| n.saturating_sub(1))
        .sum();
    let mut expanded = Vec::with_capacity(tokens.len() + extra);
    let mut spans = Vec::with_capacity(merged_token_counts.len());
    let mut image_idx = 0usize;
    for &tok in tokens {
        if tok == image_placeholder_id {
            let Some(&count) = merged_token_counts.get(image_idx) else {
                let found = tokens
                    .iter()
                    .filter(|&&t| t == image_placeholder_id)
                    .count();
                return Err(ChatError::ImagePlaceholderMismatch {
                    expected: merged_token_counts.len(),
                    found,
                });
            };
            let start = expanded.len();
            expanded.extend(std::iter::repeat_n(image_placeholder_id, count));
            spans.push((start, count));
            image_idx += 1;
        } else {
            expanded.push(tok);
        }
    }
    if image_idx != merged_token_counts.len() {
        return Err(ChatError::ImagePlaceholderMismatch {
            expected: merged_token_counts.len(),
            found: image_idx,
        });
    }
    Ok((expanded, spans))
}

/// Resolved special token IDs used by [`InklingStreamAdapter`] and multimodal expansion.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InklingSpecialTokenIds {
    pub message_model: Option<u32>,
    pub content_thinking: Option<u32>,
    pub content_text: Option<u32>,
    pub content_image: Option<u32>,
    pub image_placeholder: Option<u32>,
    pub content_invoke_tool_json: Option<u32>,
    pub end_message: Option<u32>,
    pub end_sampling: Option<u32>,
}

impl InklingSpecialTokenIds {
    /// Resolve special token IDs from a lookup closure (`token_str -> Option<u32>`).
    pub fn from_lookup(mut lookup: impl FnMut(&str) -> Option<u32>) -> Self {
        Self {
            message_model: lookup(TOK_MESSAGE_MODEL),
            content_thinking: lookup(TOK_CONTENT_THINKING),
            content_text: lookup(TOK_CONTENT_TEXT),
            content_image: lookup(TOK_CONTENT_IMAGE),
            image_placeholder: lookup(TOK_IMAGE_PLACEHOLDER),
            content_invoke_tool_json: lookup(TOK_CONTENT_INVOKE_TOOL_JSON),
            end_message: lookup(TOK_END_MESSAGE),
            end_sampling: lookup(TOK_END_SAMPLING),
        }
    }
}

#[derive(Debug, Clone)]
enum StreamPhase {
    /// Waiting for first token (`<|message_model|>` on trained checkpoints, or
    /// ordinary token fallback on synthetic test models).
    Initial,
    /// Saw `<|message_model|>`; collecting optional function name header until
    /// `<|content_thinking|>`, `<|content_text|>`, or `<|content_invoke_tool_json|>`.
    AfterMessageModel { header_bytes: Vec<u8> },
    /// Streaming `<|content_thinking|>` body until `<|end_message|>`.
    Thinking,
    /// Streaming `<|content_text|>` body until `<|end_message|>`.
    Text,
    /// Buffering `<|content_invoke_tool_json|>` JSON payload until `<|end_message|>`.
    ToolJson {
        name_hint: String,
        json_bytes: Vec<u8>,
    },
    /// Completed a `<|end_message|>` block; awaiting another `<|message_model|>` or EOS.
    BetweenMessages,
    /// Fallback pass-through when generation did not begin with Inkling chat framing.
    RawFallback,
}

/// Token-level output stream adapter translating `Inkling2Loop` assistant framing
/// into `<think>`/`</think>` and `<tool_call>` wire markers.
#[derive(Debug, Clone)]
pub struct InklingStreamAdapter {
    specials: InklingSpecialTokenIds,
    phase: StreamPhase,
    parser_in_thinking: bool,
    emitted_text_block: bool,
}

impl InklingStreamAdapter {
    /// Create a new adapter initialized to match the wire parser's initial
    /// `starts_in_thinking` state (`request.enable_thinking != Some(false)`).
    pub fn new(specials: InklingSpecialTokenIds, starts_in_thinking: bool) -> Self {
        Self {
            specials,
            phase: StreamPhase::Initial,
            parser_in_thinking: starts_in_thinking,
            emitted_text_block: false,
        }
    }

    fn enter_thinking(&mut self, out: &mut Vec<u8>) {
        if !self.parser_in_thinking {
            out.extend_from_slice(b"<think>");
            self.parser_in_thinking = true;
        }
    }

    fn exit_thinking(&mut self, out: &mut Vec<u8>) {
        if self.parser_in_thinking {
            out.extend_from_slice(b"</think>");
            self.parser_in_thinking = false;
        }
    }

    /// Feed one generated `token` and its raw decoded `piece` bytes, appending
    /// wire-ready UTF-8/byte deltas into `out`.
    pub fn push_token(&mut self, token: u32, piece: &[u8], out: &mut Vec<u8>) {
        if self.specials.end_sampling == Some(token) {
            self.finish(out);
            return;
        }
        if self.specials.message_model == Some(token) {
            if matches!(self.phase, StreamPhase::Thinking) {
                self.exit_thinking(out);
            } else if let StreamPhase::ToolJson {
                name_hint,
                json_bytes,
            } = std::mem::replace(&mut self.phase, StreamPhase::BetweenMessages)
            {
                self.exit_thinking(out);
                format_tool_call_xml(&name_hint, &json_bytes, out);
            }
            self.phase = StreamPhase::AfterMessageModel {
                header_bytes: Vec::new(),
            };
            return;
        }
        if self.specials.content_thinking == Some(token) {
            self.enter_thinking(out);
            self.phase = StreamPhase::Thinking;
            return;
        }
        if self.specials.content_text == Some(token) {
            self.exit_thinking(out);
            if self.emitted_text_block {
                out.extend_from_slice(b"\n\n");
            }
            self.phase = StreamPhase::Text;
            return;
        }
        if self.specials.content_invoke_tool_json == Some(token) {
            let hint = match &self.phase {
                StreamPhase::AfterMessageModel { header_bytes } => {
                    String::from_utf8_lossy(header_bytes).trim().to_string()
                }
                _ => String::new(),
            };
            self.exit_thinking(out);
            self.phase = StreamPhase::ToolJson {
                name_hint: hint,
                json_bytes: Vec::new(),
            };
            return;
        }
        if self.specials.end_message == Some(token) {
            match std::mem::replace(&mut self.phase, StreamPhase::BetweenMessages) {
                StreamPhase::Thinking => {
                    self.exit_thinking(out);
                }
                StreamPhase::Text => {
                    self.emitted_text_block = true;
                }
                StreamPhase::ToolJson {
                    name_hint,
                    json_bytes,
                } => {
                    self.exit_thinking(out);
                    format_tool_call_xml(&name_hint, &json_bytes, out);
                }
                StreamPhase::AfterMessageModel { header_bytes } => {
                    if !header_bytes.is_empty() {
                        self.exit_thinking(out);
                        out.extend_from_slice(&header_bytes);
                    }
                }
                StreamPhase::Initial | StreamPhase::BetweenMessages | StreamPhase::RawFallback => {}
            }
            return;
        }

        match &mut self.phase {
            StreamPhase::Initial => {
                self.exit_thinking(out);
                self.phase = StreamPhase::RawFallback;
                out.extend_from_slice(piece);
            }
            StreamPhase::AfterMessageModel { header_bytes } => {
                header_bytes.extend_from_slice(piece);
                if header_bytes.len() > 256 {
                    let buffered = std::mem::take(header_bytes);
                    self.exit_thinking(out);
                    self.phase = StreamPhase::Text;
                    out.extend_from_slice(&buffered);
                }
            }
            StreamPhase::Thinking | StreamPhase::Text | StreamPhase::RawFallback => {
                out.extend_from_slice(piece);
            }
            StreamPhase::ToolJson { json_bytes, .. } => {
                json_bytes.extend_from_slice(piece);
            }
            StreamPhase::BetweenMessages => {
                self.exit_thinking(out);
                self.phase = StreamPhase::Text;
                out.extend_from_slice(piece);
            }
        }
    }

    /// Flush any buffered state at end-of-sequence or `max_tokens`.
    pub fn finish(&mut self, out: &mut Vec<u8>) {
        match std::mem::replace(&mut self.phase, StreamPhase::BetweenMessages) {
            StreamPhase::Thinking => {
                self.exit_thinking(out);
            }
            StreamPhase::ToolJson {
                name_hint,
                json_bytes,
            } => {
                self.exit_thinking(out);
                if !json_bytes.is_empty() {
                    format_tool_call_xml(&name_hint, &json_bytes, out);
                }
            }
            StreamPhase::AfterMessageModel { header_bytes } => {
                if !header_bytes.is_empty() {
                    self.exit_thinking(out);
                    out.extend_from_slice(&header_bytes);
                }
            }
            StreamPhase::Initial => {
                self.exit_thinking(out);
            }
            StreamPhase::Text | StreamPhase::BetweenMessages | StreamPhase::RawFallback => {}
        }
    }
}

fn format_tool_call_xml(name_hint: &str, json_bytes: &[u8], out: &mut Vec<u8>) {
    let parsed: Option<Value> = serde_json::from_slice(json_bytes).ok();
    let fn_name = parsed
        .as_ref()
        .and_then(|v| v.get("name"))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(name_hint);
    if fn_name.is_empty() {
        out.extend_from_slice(json_bytes);
        return;
    }
    out.extend_from_slice(b"<tool_call>\n<function=");
    out.extend_from_slice(fn_name.as_bytes());
    out.extend_from_slice(b">\n");
    if let Some(args) = parsed
        .as_ref()
        .and_then(|v| v.get("args"))
        .and_then(Value::as_object)
    {
        for (k, v) in args {
            out.extend_from_slice(b"<parameter=");
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(b">\n");
            match v {
                Value::String(s) => out.extend_from_slice(s.as_bytes()),
                other => {
                    let s = compact_sorted_json(other);
                    out.extend_from_slice(s.as_bytes());
                }
            }
            out.extend_from_slice(b"\n</parameter>\n");
        }
    }
    out.extend_from_slice(b"</function>\n</tool_call>\n");
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn renders_system_effort_and_user_turn_matching_jinja() {
        let turns = vec![
            ChatTurn {
                role: ChatRole::System,
                name: None,
                tool_call_id: None,
                content: ChatTurnContent::Text("You are concise.".to_string()),
                reasoning_content: None,
                tool_calls: Vec::new(),
            },
            ChatTurn {
                role: ChatRole::User,
                name: None,
                tool_call_id: None,
                content: ChatTurnContent::Text("What is 2+2?".to_string()),
                reasoning_content: None,
                tool_calls: Vec::new(),
            },
        ];
        let rendered =
            render_chat_prompt(&turns, &ChatRenderOptions::default()).expect("renders cleanly");
        assert_eq!(
            rendered,
            "<|message_system|><|content_text|>You are concise.<|end_message|>\
             <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>\
             <|message_user|><|content_text|>What is 2+2?<|end_message|>"
        );
    }

    #[test]
    fn disable_thinking_sets_zero_effort_without_decimal() {
        let turns = vec![ChatTurn {
            role: ChatRole::User,
            name: None,
            tool_call_id: None,
            content: ChatTurnContent::Text("Hi".to_string()),
            reasoning_content: None,
            tool_calls: Vec::new(),
        }];
        let opts = ChatRenderOptions {
            tools: Vec::new(),
            reasoning_effort: None,
            enable_thinking: Some(false),
        };
        let rendered = render_chat_prompt(&turns, &opts).expect("renders cleanly");
        assert_eq!(
            rendered,
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>\
             <|message_user|><|content_text|>Hi<|end_message|>"
        );
    }

    #[test]
    fn renders_tool_declare_assistant_tool_call_and_tool_reply() {
        let mut args = Map::new();
        args.insert("city".to_string(), Value::String("Paris".to_string()));
        args.insert("unit".to_string(), Value::String("c".to_string()));

        let turns = vec![
            ChatTurn {
                role: ChatRole::User,
                name: None,
                tool_call_id: None,
                content: ChatTurnContent::Text("Weather in Paris?".to_string()),
                reasoning_content: None,
                tool_calls: Vec::new(),
            },
            ChatTurn {
                role: ChatRole::Assistant,
                name: None,
                tool_call_id: None,
                content: ChatTurnContent::Text(String::new()),
                reasoning_content: Some("Need weather tool.".to_string()),
                tool_calls: vec![ChatToolCall {
                    id: Some("call_1".to_string()),
                    name: "get_weather".to_string(),
                    arguments: args,
                }],
            },
            ChatTurn {
                role: ChatRole::Tool,
                name: None,
                tool_call_id: Some("call_1".to_string()),
                content: ChatTurnContent::Text("{\"temp\":18}".to_string()),
                reasoning_content: None,
                tool_calls: Vec::new(),
            },
        ];
        let opts = ChatRenderOptions {
            tools: vec![ChatToolSpec {
                tool_type: "function".to_string(),
                name: "get_weather".to_string(),
                description: "Fetch weather".to_string(),
                parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
            }],
            reasoning_effort: Some("low".to_string()),
            enable_thinking: None,
        };
        let rendered = render_chat_prompt(&turns, &opts).expect("renders tool turn");
        assert_eq!(
            rendered,
            "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Fetch weather\",\"name\":\"get_weather\",\"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},\"type\":\"object\"},\"type\":\"function\"}]<|end_message|>\
             <|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>\
             <|message_user|><|content_text|>Weather in Paris?<|end_message|>\
             <|message_model|><|content_thinking|>Need weather tool.<|end_message|>\
             <|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"unit\":\"c\"}}<|end_message|>\
             <|content_model_end_sampling|>\
             <|message_tool|>get_weather<|content_text|>{\"temp\":18}<|end_message|>"
        );
    }

    #[test]
    fn stream_adapter_translates_thinking_text_and_tool_calls() {
        let specials = InklingSpecialTokenIds {
            message_model: Some(200001),
            content_text: Some(200004),
            end_sampling: Some(200006),
            content_thinking: Some(200008),
            end_message: Some(200010),
            content_invoke_tool_json: Some(200052),
            ..Default::default()
        };
        let mut adapter = InklingStreamAdapter::new(specials, true);
        let mut out = Vec::new();
        adapter.push_token(200001, b"<|message_model|>", &mut out);
        adapter.push_token(200008, b"<|content_thinking|>", &mut out);
        adapter.push_token(10, b"2+2 is 4.", &mut out);
        adapter.push_token(200010, b"<|end_message|>", &mut out);
        adapter.push_token(200001, b"<|message_model|>", &mut out);
        adapter.push_token(200004, b"<|content_text|>", &mut out);
        adapter.push_token(11, b"4", &mut out);
        adapter.push_token(200010, b"<|end_message|>", &mut out);
        adapter.push_token(200006, b"<|content_model_end_sampling|>", &mut out);
        assert_eq!(String::from_utf8(out).unwrap(), "2+2 is 4.</think>4");

        // Direct text without thinking block when starts_in_thinking is true:
        let mut adapter2 = InklingStreamAdapter::new(specials, true);
        let mut out2 = Vec::new();
        adapter2.push_token(200001, b"<|message_model|>", &mut out2);
        adapter2.push_token(200004, b"<|content_text|>", &mut out2);
        adapter2.push_token(11, b"Direct answer", &mut out2);
        adapter2.push_token(200010, b"<|end_message|>", &mut out2);
        adapter2.finish(&mut out2);
        assert_eq!(String::from_utf8(out2).unwrap(), "</think>Direct answer");

        // Tool invocation translation:
        let mut adapter3 = InklingStreamAdapter::new(specials, false);
        let mut out3 = Vec::new();
        adapter3.push_token(200001, b"<|message_model|>", &mut out3);
        adapter3.push_token(50, b"get_weather", &mut out3);
        adapter3.push_token(200052, b"<|content_invoke_tool_json|>", &mut out3);
        adapter3.push_token(
            51,
            br#"{"name":"get_weather","args":{"city":"Tokyo"}}"#,
            &mut out3,
        );
        adapter3.push_token(200010, b"<|end_message|>", &mut out3);
        adapter3.finish(&mut out3);
        assert_eq!(
            String::from_utf8(out3).unwrap(),
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>\n"
        );
    }

    #[test]
    fn expand_image_placeholder_tokens_expands_spans_and_rejects_mismatch() {
        let base = vec![10, 200005, 200054, 11, 200005, 200054, 12];
        let (expanded, spans) = expand_image_placeholder_tokens(&base, 200054, &[3, 2]).unwrap();
        assert_eq!(
            expanded,
            vec![10, 200005, 200054, 200054, 200054, 11, 200005, 200054, 200054, 12]
        );
        assert_eq!(spans, vec![(2, 3), (7, 2)]);

        let err = expand_image_placeholder_tokens(&base, 200054, &[3]).unwrap_err();
        assert!(matches!(
            err,
            ChatError::ImagePlaceholderMismatch {
                expected: 1,
                found: 2
            }
        ));
    }
}
