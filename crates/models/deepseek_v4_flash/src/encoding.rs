#![forbid(unsafe_code)]

//! DeepSeek-V4.1 prompt encoding, special tokens, parallel DSML tool-call
//! formatting, reasoning-strip rules, and typed `reasoning_effort` parsing
//! (`1..=100` numeric int/string + aliases + `none`/`off`/`0` disable).
//!
//! Designed so `crates/engine` (`T8`) and `crates/server` (`T9`) reuse
//! [`ReasoningEffort`], [`parse_reasoning_effort`], [`parse_reasoning_effort_json`],
//! [`resolve_reasoning_effort`], and [`encode_chat_prompt`] directly without
//! duplicating parsing or template rules.

use std::collections::HashMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Special BOS token (`<｜begin▁of▁sentence｜>`).
pub const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
/// Special EOS token (`<｜end▁of▁sentence｜>`).
pub const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
/// User turn delimiter (`<｜User｜>`).
pub const USER_TOKEN: &str = "<｜User｜>";
/// Assistant turn delimiter (`<｜Assistant｜>`).
pub const ASSISTANT_TOKEN: &str = "<｜Assistant｜>";
/// Thinking opening tag (`<think>`).
pub const THINK_START_TOKEN: &str = "<think>";
/// Thinking closing tag (`</think>`).
pub const THINK_END_TOKEN: &str = "</think>";
/// DSML marker (`｜DSML｜`).
pub const DSML_TOKEN: &str = "｜DSML｜";
/// V4.1 tool calls block open tag (`<｜DSML｜ calls>`).
pub const TOOL_CALLS_OPEN: &str = "<｜DSML｜ calls>";
/// V4.1 tool calls block close tag (`</｜DSML｜ calls>`).
pub const TOOL_CALLS_CLOSE: &str = "</｜DSML｜ calls>";
/// V4.1 invoke open prefix (`<｜DSML｜ invoke name="`).
pub const INVOKE_OPEN_PREFIX: &str = "<｜DSML｜ invoke name=\"";
/// V4.1 invoke close tag (`</｜DSML｜ invoke>`).
pub const INVOKE_CLOSE: &str = "</｜DSML｜ invoke>";
/// V4.1 parameter open prefix (`<｜DSML｜ parameter name="`).
pub const PARAM_OPEN_PREFIX: &str = "<｜DSML｜ parameter name=\"";
/// V4.1 parameter close tag (`</｜DSML｜ parameter>`).
pub const PARAM_CLOSE: &str = "</｜DSML｜ parameter>";
/// Tool result open tag (`<tool_result>`).
pub const TOOL_RESULT_OPEN: &str = "<tool_result>";
/// Tool result close tag (`</tool_result>`).
pub const TOOL_RESULT_CLOSE: &str = "</tool_result>";

/// Default numeric reasoning effort (`75`) when thinking is enabled and no
/// explicit effort is supplied.
pub const DEFAULT_REASONING_EFFORT: u8 = 75;
/// Minimum enabled numeric reasoning effort (`1`).
pub const MIN_REASONING_EFFORT: u8 = 1;
/// Maximum enabled numeric reasoning effort (`100`).
pub const MAX_REASONING_EFFORT: u8 = 100;

/// Canonical string aliases admitted by `reasoning_effort` validators.
pub const REASONING_EFFORT_ALIASES: &[&str] = &[
    "none", "off", "no_think", "0", "minimal", "low", "medium", "high", "xhigh", "max",
];

const TOOLS_HEADER: &str = "## Tools\n\n\
You have access to a set of tools to help answer the user's question. \
You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n\
<｜DSML｜ calls>\n\
<｜DSML｜ invoke name=\"$TOOL_NAME\">\n\
<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n\
...\n\
</｜DSML｜ invoke>\n\
<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n\
...\n\
</｜DSML｜ invoke>\n\
</｜DSML｜ calls>\n\n\
String parameters should be specified as is and set `string=\"true\"`. \
For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n\
If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n\
Otherwise, output directly after </think> with tool calls or final response.\n\n\
### Available Tool Schemas\n\n";

const TOOLS_FOOTER: &str =
    "\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

const RESPONSE_FORMAT_HEADER: &str =
    "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n";

/// Errors returned while parsing `reasoning_effort` or encoding a DeepSeek-V4.1 prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EncodingError {
    /// Wire `reasoning_effort` value was outside `1..=100`, a float, or an unrecognized alias.
    InvalidReasoningEffort(String),
    /// `enable_thinking` contradicted `reasoning_effort` (e.g. `enable_thinking=false` with `effort=75`).
    ConflictingThinkingAndEffort {
        enable_thinking: bool,
        effort: ReasoningEffort,
    },
    /// Tool-call `arguments` JSON string could not be parsed into an object.
    InvalidToolArguments { tool_name: String, reason: String },
}

impl fmt::Display for EncodingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidReasoningEffort(raw) => write!(
                f,
                "invalid DeepSeek-V4.1 reasoning_effort '{raw}': expected integer 1..=100, 0/none/off, or alias low/medium/high/xhigh/max"
            ),
            Self::ConflictingThinkingAndEffort {
                enable_thinking,
                effort,
            } => write!(
                f,
                "conflicting enable_thinking={enable_thinking} and reasoning_effort={effort}"
            ),
            Self::InvalidToolArguments { tool_name, reason } => write!(
                f,
                "invalid tool_calls arguments for '{tool_name}': {reason}"
            ),
        }
    }
}

impl std::error::Error for EncodingError {}

/// Validated DeepSeek-V4.1 reasoning effort setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReasoningEffort {
    /// Thinking explicitly disabled (`none`, `off`, `no_think`, or `0`).
    Disabled,
    /// Thinking enabled with numeric effort strictly in `1..=100` (default `75`).
    Numeric(u8),
}

impl Default for ReasoningEffort {
    fn default() -> Self {
        Self::Numeric(DEFAULT_REASONING_EFFORT)
    }
}

impl ReasoningEffort {
    /// Default enabled effort (`75`).
    pub const fn default_enabled() -> Self {
        Self::Numeric(DEFAULT_REASONING_EFFORT)
    }

    /// Construct a validated numeric effort (`0` => `Disabled`, `1..=100` => `Numeric(n)`).
    pub fn from_u8(value: u8) -> Result<Self, EncodingError> {
        if value == 0 {
            Ok(Self::Disabled)
        } else if value <= MAX_REASONING_EFFORT {
            Ok(Self::Numeric(value))
        } else {
            Err(EncodingError::InvalidReasoningEffort(value.to_string()))
        }
    }

    /// Whether thinking is enabled (`request_starts_in_thinking`).
    pub const fn is_thinking_enabled(self) -> bool {
        matches!(self, Self::Numeric(_))
    }

    /// Numeric level `1..=100`, or `None` when disabled.
    pub const fn numeric_level(self) -> Option<u8> {
        match self {
            Self::Disabled => None,
            Self::Numeric(v) => Some(v),
        }
    }

    /// Canonical wire/string representation (`"none"` or `"1"`..`"100"`).
    pub fn canonical_string(self) -> String {
        match self {
            Self::Disabled => "none".to_owned(),
            Self::Numeric(v) => v.to_string(),
        }
    }

    /// Prompt directive emitted before the generation prompt when thinking is enabled.
    pub fn effort_directive(self) -> Option<String> {
        match self {
            Self::Disabled => None,
            Self::Numeric(v) => Some(format!("<｜effort={v}｜>")),
        }
    }
}

impl fmt::Display for ReasoningEffort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Disabled => f.write_str("none"),
            Self::Numeric(v) => write!(f, "{v}"),
        }
    }
}

/// Parse a string `reasoning_effort` (`"1"`..`"100"`, `"0"`, `"none"`, `"off"`,
/// `"no_think"`, `"minimal"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`, `"max"`).
///
/// Rejects floats (`"50.0"`, `"75.5"`), negative integers (`"-1"`), `> 100` (`"101"`),
/// leading `'+'`, empty strings, and unknown aliases.
pub fn parse_reasoning_effort(raw: &str) -> Result<ReasoningEffort, EncodingError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(EncodingError::InvalidReasoningEffort(raw.to_owned()));
    }
    let lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "none" | "off" | "no_think" | "0" => return Ok(ReasoningEffort::Disabled),
        "minimal" | "low" => return Ok(ReasoningEffort::Numeric(25)),
        "medium" => return Ok(ReasoningEffort::Numeric(50)),
        "high" => return Ok(ReasoningEffort::Numeric(75)),
        "xhigh" => return Ok(ReasoningEffort::Numeric(90)),
        "max" => return Ok(ReasoningEffort::Numeric(100)),
        _ => {}
    }
    // Strict ASCII unsigned decimal digits only (rejects floats, signs, hex, etc.).
    if trimmed.bytes().all(|b| b.is_ascii_digit()) {
        let parsed = trimmed
            .parse::<u16>()
            .map_err(|_| EncodingError::InvalidReasoningEffort(raw.to_owned()))?;
        if parsed == 0 {
            return Ok(ReasoningEffort::Disabled);
        }
        if parsed <= u16::from(MAX_REASONING_EFFORT) {
            return Ok(ReasoningEffort::Numeric(parsed as u8));
        }
    }
    Err(EncodingError::InvalidReasoningEffort(raw.to_owned()))
}

/// Parse a JSON `reasoning_effort` value accepting integer numbers (`0..=100`)
/// and strings (`"1"`..`"100"` or aliases), while strictly rejecting floats
/// (`50.0`, `75.5`), negative numbers, numbers `> 100`, booleans, arrays, and objects.
pub fn parse_reasoning_effort_json(value: &Value) -> Result<ReasoningEffort, EncodingError> {
    match value {
        Value::Number(num) => {
            // `serde_json::Number::is_f64()` is true for JSON floats like `50.0` or `50.5`.
            if num.is_f64() {
                return Err(EncodingError::InvalidReasoningEffort(num.to_string()));
            }
            if let Some(u) = num.as_u64() {
                if u == 0 {
                    return Ok(ReasoningEffort::Disabled);
                }
                if u <= u64::from(MAX_REASONING_EFFORT) {
                    return Ok(ReasoningEffort::Numeric(u as u8));
                }
            }
            Err(EncodingError::InvalidReasoningEffort(num.to_string()))
        }
        Value::String(s) => parse_reasoning_effort(s),
        other => Err(EncodingError::InvalidReasoningEffort(other.to_string())),
    }
}

/// Resolve the effective [`ReasoningEffort`] from optional `enable_thinking` and
/// optional parsed `reasoning_effort`, rejecting contradictions.
pub fn resolve_reasoning_effort(
    enable_thinking: Option<bool>,
    effort: Option<ReasoningEffort>,
) -> Result<ReasoningEffort, EncodingError> {
    match (enable_thinking, effort) {
        (Some(false), None) | (Some(false), Some(ReasoningEffort::Disabled)) => {
            Ok(ReasoningEffort::Disabled)
        }
        (Some(false), Some(e @ ReasoningEffort::Numeric(_))) => {
            Err(EncodingError::ConflictingThinkingAndEffort {
                enable_thinking: false,
                effort: e,
            })
        }
        (Some(true), Some(ReasoningEffort::Disabled)) => {
            Err(EncodingError::ConflictingThinkingAndEffort {
                enable_thinking: true,
                effort: ReasoningEffort::Disabled,
            })
        }
        (Some(true), Some(e @ ReasoningEffort::Numeric(_))) => Ok(e),
        (Some(true), None) | (None, None) => Ok(ReasoningEffort::default_enabled()),
        (None, Some(e)) => Ok(e),
    }
}

/// Chat message role in OpenAI/DeepSeek format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

/// Function call payload inside an assistant tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatToolFunction {
    pub name: String,
    /// Either a JSON object string (OpenAI format) or already-structured JSON object.
    pub arguments: Value,
}

/// One tool call emitted by an assistant turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatToolCall {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub namespace: Option<String>,
    pub function: ChatToolFunction,
}

/// One conversation message passed to [`encode_chat_prompt`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Vec<ChatToolCall>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Tool,
            content: content.into(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
        }
    }
}

/// Function tool schema declared in the system header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type", default = "default_tool_type")]
    pub tool_type: String,
    pub function: Value,
}

fn default_tool_type() -> String {
    "function".to_owned()
}

/// Options controlling DeepSeek-V4.1 prompt encoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodePromptOptions {
    /// Resolved reasoning effort (`Disabled` or `Numeric(1..=100)`, default `75`).
    pub reasoning_effort: ReasoningEffort,
    /// Whether to append the assistant generation prompt (`<｜Assistant｜><think>` or `<｜Assistant｜></think>`).
    pub add_generation_prompt: bool,
    /// Whether to prepend `<｜begin▁of▁sentence｜>`.
    pub add_bos: bool,
    /// Drop reasoning from prior assistant turns before the latest `user` message (default `true`).
    pub drop_thinking: bool,
    /// Optional tool declarations injected into the system block.
    pub tools: Vec<ToolDefinition>,
    /// Optional JSON schema response format injected into the system block.
    pub response_format: Option<Value>,
}

impl Default for EncodePromptOptions {
    fn default() -> Self {
        Self {
            reasoning_effort: ReasoningEffort::default_enabled(),
            add_generation_prompt: true,
            add_bos: true,
            drop_thinking: true,
            tools: Vec::new(),
            response_format: None,
        }
    }
}

impl EncodePromptOptions {
    /// Whether the encoded prompt leaves the model immediately inside `<think>`
    /// at token 0 of generation (`add_generation_prompt && reasoning_effort.is_thinking_enabled()`).
    pub const fn request_starts_in_thinking(&self) -> bool {
        self.add_generation_prompt && self.reasoning_effort.is_thinking_enabled()
    }
}

/// Rendered DeepSeek-V4.1 prompt string and thinking-entry metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedPrompt {
    pub prompt: String,
    pub reasoning_effort: ReasoningEffort,
    pub request_starts_in_thinking: bool,
}

/// Reorder consecutive `tool` messages inside each `user`/`tool` run to match
/// the tool-call order of the preceding assistant turn (by `tool_call_id`),
/// matching `deepseek_v4_sort_tool_results` in `llama.cpp/common/parsers/deepseek.cpp`.
fn sort_tool_results_by_call_order(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut adjusted = messages.to_vec();
    let mut call_order: HashMap<String, usize> = HashMap::new();

    let mut i = 0usize;
    while i < adjusted.len() {
        let role = adjusted[i].role;
        if role == ChatRole::Assistant && !adjusted[i].tool_calls.is_empty() {
            call_order.clear();
            for (idx, tc) in adjusted[i].tool_calls.iter().enumerate() {
                if !tc.id.is_empty() {
                    call_order.insert(tc.id.clone(), idx);
                }
            }
            i += 1;
            continue;
        }
        if role != ChatRole::User && role != ChatRole::Tool && role != ChatRole::Developer {
            i += 1;
            continue;
        }

        let mut tool_positions = Vec::new();
        let mut run_end = i;
        while run_end < adjusted.len() {
            match adjusted[run_end].role {
                ChatRole::Tool => tool_positions.push(run_end),
                ChatRole::User | ChatRole::Developer => {}
                _ => break,
            }
            run_end += 1;
        }

        if tool_positions.len() > 1 && !call_order.is_empty() {
            let mut results: Vec<ChatMessage> = tool_positions
                .iter()
                .map(|&pos| adjusted[pos].clone())
                .collect();
            results.sort_by_key(|msg| {
                msg.tool_call_id
                    .as_deref()
                    .and_then(|id| call_order.get(id).copied())
                    .unwrap_or(0)
            });
            for (&pos, sorted_msg) in tool_positions.iter().zip(results) {
                adjusted[pos] = sorted_msg;
            }
        }

        i = run_end;
    }

    adjusted
}

/// Encode messages into the authoritative DeepSeek-V4.1 prompt wire format.
pub fn encode_chat_prompt(
    messages: &[ChatMessage],
    options: &EncodePromptOptions,
) -> Result<EncodedPrompt, EncodingError> {
    let adjusted = sort_tool_results_by_call_order(messages);

    let mut system_prompt = String::new();
    let mut first_sp = true;
    for msg in &adjusted {
        if msg.role == ChatRole::System {
            if !first_sp {
                system_prompt.push_str("\n\n");
            }
            system_prompt.push_str(&msg.content);
            first_sp = false;
        }
    }

    if !options.tools.is_empty() {
        let mut schemas = String::new();
        for tool in &options.tools {
            if tool.tool_type == "function" {
                let s = serde_json::to_string(&tool.function).unwrap_or_else(|_| "{}".to_owned());
                schemas.push_str(&s);
                schemas.push('\n');
            }
        }
        if !system_prompt.is_empty() {
            system_prompt.push_str("\n\n");
        }
        system_prompt.push_str(TOOLS_HEADER);
        system_prompt.push_str(&schemas);
        system_prompt.push_str(TOOLS_FOOTER);
    }

    if let Some(schema) = &options.response_format {
        if !system_prompt.is_empty() {
            system_prompt.push_str("\n\n");
        }
        system_prompt.push_str(RESPONSE_FORMAT_HEADER);
        system_prompt.push_str(&serde_json::to_string(schema).unwrap_or_else(|_| "{}".to_owned()));
    }

    // Reasoning-strip boundary: latest `user` or `developer` turn (NOT `tool`!),
    // so assistant tool-calling turns within the active user turn keep reasoning,
    // while prior tool-free assistant turns before the latest user message drop it.
    let last_user_idx: isize = adjusted
        .iter()
        .enumerate()
        .filter(|(_, m)| matches!(m.role, ChatRole::User | ChatRole::Developer))
        .map(|(idx, _)| idx as isize)
        .next_back()
        .unwrap_or(-1);

    let thinking = options.reasoning_effort.is_thinking_enabled();

    let mut out = String::new();
    if options.add_bos {
        out.push_str(BOS_TOKEN);
    }
    out.push_str(&system_prompt);

    let mut in_user = false;
    for (idx, msg) in adjusted.iter().enumerate() {
        match msg.role {
            ChatRole::System => {}
            ChatRole::User | ChatRole::Developer => {
                if in_user {
                    out.push_str("\n\n");
                } else {
                    out.push_str(USER_TOKEN);
                    in_user = true;
                }
                out.push_str(&msg.content);
            }
            ChatRole::Tool => {
                if in_user {
                    out.push_str("\n\n");
                } else {
                    out.push_str(USER_TOKEN);
                    in_user = true;
                }
                out.push_str(TOOL_RESULT_OPEN);
                out.push_str(&msg.content);
                out.push_str(TOOL_RESULT_CLOSE);
            }
            ChatRole::Assistant => {
                in_user = false;
                out.push_str(ASSISTANT_TOKEN);
                let after_last_user = (idx as isize) > last_user_idx;
                let keep_reasoning = thinking && (!options.drop_thinking || after_last_user);
                if keep_reasoning {
                    out.push_str(THINK_START_TOKEN);
                    if let Some(rc) = &msg.reasoning_content {
                        out.push_str(rc);
                    }
                    out.push_str(THINK_END_TOKEN);
                } else {
                    out.push_str(THINK_END_TOKEN);
                }
                out.push_str(&msg.content);
                if !msg.tool_calls.is_empty() {
                    out.push_str("\n\n");
                    out.push_str(TOOL_CALLS_OPEN);
                    out.push('\n');
                    for tc in &msg.tool_calls {
                        format_tool_call(&mut out, tc)?;
                    }
                    out.push_str(TOOL_CALLS_CLOSE);
                }
                out.push_str(EOS_TOKEN);
            }
        }
    }

    if options.add_generation_prompt {
        if let Some(directive) = options.reasoning_effort.effort_directive() {
            out.push_str(&directive);
        }
        out.push_str(ASSISTANT_TOKEN);
        if thinking {
            out.push_str(THINK_START_TOKEN);
        } else {
            out.push_str(THINK_END_TOKEN);
        }
    }

    Ok(EncodedPrompt {
        prompt: out,
        reasoning_effort: options.reasoning_effort,
        request_starts_in_thinking: options.request_starts_in_thinking(),
    })
}

fn format_tool_call(out: &mut String, tc: &ChatToolCall) -> Result<(), EncodingError> {
    out.push_str(INVOKE_OPEN_PREFIX);
    if let Some(ns) = &tc.namespace {
        if !ns.is_empty() {
            out.push_str(ns);
            out.push_str("::");
        }
    }
    out.push_str(&tc.function.name);
    out.push_str("\">\n");

    let args_val = match &tc.function.arguments {
        Value::String(s) if s.trim().is_empty() => Value::Object(serde_json::Map::new()),
        Value::String(s) => {
            serde_json::from_str::<Value>(s).map_err(|err| EncodingError::InvalidToolArguments {
                tool_name: tc.function.name.clone(),
                reason: err.to_string(),
            })?
        }
        Value::Null => Value::Object(serde_json::Map::new()),
        other => other.clone(),
    };

    let obj = args_val
        .as_object()
        .ok_or_else(|| EncodingError::InvalidToolArguments {
            tool_name: tc.function.name.clone(),
            reason: "tool call arguments must be a JSON object".to_owned(),
        })?;

    if obj.is_empty() {
        out.push('\n');
    } else {
        for (key, val) in obj {
            out.push_str(PARAM_OPEN_PREFIX);
            out.push_str(key);
            if let Some(s) = val.as_str() {
                out.push_str("\" string=\"true\">");
                out.push_str(s);
            } else {
                out.push_str("\" string=\"false\">");
                out.push_str(&serde_json::to_string(val).unwrap_or_else(|_| "null".to_owned()));
            }
            out.push_str(PARAM_CLOSE);
            out.push('\n');
        }
    }
    out.push_str(INVOKE_CLOSE);
    out.push('\n');
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn reasoning_effort_parses_numeric_aliases_and_rejects_invalid_inputs() {
        assert_eq!(ReasoningEffort::default(), ReasoningEffort::Numeric(75));
        assert_eq!(
            parse_reasoning_effort("1").unwrap(),
            ReasoningEffort::Numeric(1)
        );
        assert_eq!(
            parse_reasoning_effort("75").unwrap(),
            ReasoningEffort::Numeric(75)
        );
        assert_eq!(
            parse_reasoning_effort("100").unwrap(),
            ReasoningEffort::Numeric(100)
        );
        assert_eq!(
            parse_reasoning_effort("0").unwrap(),
            ReasoningEffort::Disabled
        );
        assert_eq!(
            parse_reasoning_effort("none").unwrap(),
            ReasoningEffort::Disabled
        );
        assert_eq!(
            parse_reasoning_effort("OFF").unwrap(),
            ReasoningEffort::Disabled
        );
        assert_eq!(
            parse_reasoning_effort("no_think").unwrap(),
            ReasoningEffort::Disabled
        );
        assert_eq!(
            parse_reasoning_effort("low").unwrap(),
            ReasoningEffort::Numeric(25)
        );
        assert_eq!(
            parse_reasoning_effort("minimal").unwrap(),
            ReasoningEffort::Numeric(25)
        );
        assert_eq!(
            parse_reasoning_effort("medium").unwrap(),
            ReasoningEffort::Numeric(50)
        );
        assert_eq!(
            parse_reasoning_effort("high").unwrap(),
            ReasoningEffort::Numeric(75)
        );
        assert_eq!(
            parse_reasoning_effort("xhigh").unwrap(),
            ReasoningEffort::Numeric(90)
        );
        assert_eq!(
            parse_reasoning_effort("max").unwrap(),
            ReasoningEffort::Numeric(100)
        );

        // JSON numeric & string parity
        assert_eq!(
            parse_reasoning_effort_json(&json!(0)).unwrap(),
            ReasoningEffort::Disabled
        );
        assert_eq!(
            parse_reasoning_effort_json(&json!(42)).unwrap(),
            ReasoningEffort::Numeric(42)
        );
        assert_eq!(
            parse_reasoning_effort_json(&json!("42")).unwrap(),
            ReasoningEffort::Numeric(42)
        );

        // Strict rejection of floats, out-of-range, negative, signs, and unknown strings
        for bad in [
            "", " ", "-1", "-10", "101", "999", "50.0", "75.5", "+50", "ultra", "auto",
        ] {
            assert!(
                parse_reasoning_effort(bad).is_err(),
                "expected rejection for '{bad}'"
            );
        }
        for bad_json in [
            json!(50.0),
            json!(75.5),
            json!(-1),
            json!(101),
            json!(true),
            json!([]),
        ] {
            assert!(
                parse_reasoning_effort_json(&bad_json).is_err(),
                "expected rejection for JSON {bad_json}"
            );
        }

        // Conflict resolution
        assert_eq!(
            resolve_reasoning_effort(None, None).unwrap(),
            ReasoningEffort::Numeric(75)
        );
        assert_eq!(
            resolve_reasoning_effort(Some(false), None).unwrap(),
            ReasoningEffort::Disabled
        );
        assert!(resolve_reasoning_effort(Some(false), Some(ReasoningEffort::Numeric(50))).is_err());
        assert!(resolve_reasoning_effort(Some(true), Some(ReasoningEffort::Disabled)).is_err());
    }

    #[test]
    fn encodes_multiturn_chat_and_strips_reasoning_from_prior_tool_free_turns() {
        let mut a1 = ChatMessage::assistant("The capital of France is Paris.");
        a1.reasoning_content = Some("Old turn thinking that must be stripped.".to_owned());

        let msgs = vec![
            ChatMessage::system("You are helpful."),
            ChatMessage::user("What is the capital of France?"),
            a1,
            ChatMessage::user("And Germany?"),
        ];

        let opts = EncodePromptOptions::default();
        let encoded = encode_chat_prompt(&msgs, &opts).unwrap();
        assert!(encoded.request_starts_in_thinking);
        assert!(encoded
            .prompt
            .starts_with("<｜begin▁of▁sentence｜>You are helpful."));
        assert!(
            encoded.prompt.contains(
                "<｜Assistant｜></think>The capital of France is Paris.<｜end▁of▁sentence｜>"
            ),
            "prior assistant reasoning must be stripped: {}",
            encoded.prompt
        );
        assert!(!encoded.prompt.contains("Old turn thinking"));
        assert!(encoded
            .prompt
            .ends_with("<｜User｜>And Germany?<｜effort=75｜><｜Assistant｜><think>"));

        // Thinking disabled ends with bare `</think>` and sets `request_starts_in_thinking = false`.
        let opts_off = EncodePromptOptions {
            reasoning_effort: ReasoningEffort::Disabled,
            ..Default::default()
        };
        let encoded_off = encode_chat_prompt(&msgs, &opts_off).unwrap();
        assert!(!encoded_off.request_starts_in_thinking);
        assert!(encoded_off
            .prompt
            .ends_with("<｜User｜>And Germany?<｜Assistant｜></think>"));
    }

    #[test]
    fn encodes_parallel_tool_calls_sorts_tool_results_and_preserves_in_turn_reasoning() {
        let mut a_call = ChatMessage::assistant("");
        a_call.reasoning_content = Some("Calling both tools in parallel.".to_owned());
        a_call.tool_calls = vec![
            ChatToolCall {
                id: "call_1".to_owned(),
                namespace: None,
                function: ChatToolFunction {
                    name: "get_time".to_owned(),
                    arguments: json!({"city": "Tokyo"}),
                },
            },
            ChatToolCall {
                id: "call_2".to_owned(),
                namespace: None,
                function: ChatToolFunction {
                    name: "get_weather".to_owned(),
                    arguments: json!("{\"city\": \"Tokyo\", \"days\": 3}"),
                },
            },
        ];

        // Deliberately deliver tool results out of order (`call_2` before `call_1`)
        let msgs = vec![
            ChatMessage::user("Time and weather in Tokyo?"),
            a_call,
            ChatMessage::tool("call_2", "Sunny 22C"),
            ChatMessage::tool("call_1", "16:00 JST"),
        ];

        let opts = EncodePromptOptions {
            reasoning_effort: ReasoningEffort::Numeric(80),
            tools: vec![ToolDefinition {
                tool_type: "function".to_owned(),
                function: json!({"name": "get_time", "parameters": {"type": "object"}}),
            }],
            ..Default::default()
        };
        let encoded = encode_chat_prompt(&msgs, &opts).unwrap();
        assert!(encoded.request_starts_in_thinking);

        // In-turn tool-calling assistant reasoning MUST be preserved (after last user message).
        assert!(encoded
            .prompt
            .contains("<｜Assistant｜><think>Calling both tools in parallel.</think>"));
        // V4.1 leading-space DSML parallel tool call tags.
        assert!(encoded.prompt.contains(
            "<｜DSML｜ calls>\n\
             <｜DSML｜ invoke name=\"get_time\">\n\
             <｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n\
             <｜DSML｜ invoke name=\"get_weather\">\n\
             <｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n\
             <｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n\
             </｜DSML｜ invoke>\n\
             </｜DSML｜ calls>"
        ));
        // Tool responses must be reordered to `call_1` before `call_2` inside one `<｜User｜>` block.
        assert!(encoded.prompt.contains(
            "<｜User｜><tool_result>16:00 JST</tool_result>\n\n<tool_result>Sunny 22C</tool_result>"
        ));
        assert!(encoded
            .prompt
            .ends_with("<｜effort=80｜><｜Assistant｜><think>"));
    }
}
