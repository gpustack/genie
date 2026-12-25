#![forbid(unsafe_code)]

//! DeepSeek-V4.1 prompt encoding, special tokens, parallel DSML tool-call
//! formatting, reasoning-strip rules, and typed `reasoning_effort` parsing
//! (`1..=100` numeric int/string + aliases + `none`/`off`/`0` disable).
//!
//! Aligns character-for-character with upstream
//! `deepseek-ai/DeepSeek-V4.1-Flash-1214/encoding/encoding.py` while keeping
//! [`ReasoningEffort`], [`parse_reasoning_effort`],
//! [`parse_reasoning_effort_json`], [`resolve_reasoning_effort`], and
//! [`encode_chat_prompt`] directly reusable by `crates/engine` and `crates/server`.

use std::collections::HashMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Special BOS token (`<｜begin▁of▁sentence｜>`).
pub const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
/// Special EOS token (`<｜end▁of▁sentence｜>`).
pub const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
/// System turn delimiter (`<｜System｜>`).
pub const SYSTEM_TOKEN: &str = "<｜System｜>";
/// User turn delimiter (`<｜User｜>`).
pub const USER_TOKEN: &str = "<｜User｜>";
/// Assistant turn delimiter (`<｜Assistant｜>`).
pub const ASSISTANT_TOKEN: &str = "<｜Assistant｜>";
/// Latest-reminder turn delimiter (`<｜latest_reminder｜>`).
pub const LATEST_REMINDER_TOKEN: &str = "<｜latest_reminder｜>";
/// Multimodal image placeholder token (`<｜deepseek_image｜>`).
pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";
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
    "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";

const RESPONSE_FORMAT_HEADER: &str =
    "## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n";

fn task_special_token(task: &str) -> Option<&'static str> {
    match task {
        "action" => Some("<｜action｜>"),
        "query" => Some("<｜query｜>"),
        "authority" => Some("<｜authority｜>"),
        "domain" => Some("<｜domain｜>"),
        "title" => Some("<｜title｜>"),
        "read_url" => Some("<｜read_url｜>"),
        _ => None,
    }
}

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
    /// Malformed conversation structure, role, task, or reserved image token in prose.
    InvalidInput(String),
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
            Self::InvalidInput(reason) => write!(f, "invalid DeepSeek-V4.1 prompt input: {reason}"),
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

    /// Upstream V4.1 reasoning-effort prefix emitted inside the leading
    /// `<｜System｜>` block when thinking mode is enabled.
    pub fn effort_directive(self) -> Option<String> {
        match self {
            Self::Disabled => None,
            Self::Numeric(v) => Some(format!(
                "Reasoning Effort: {v} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
            )),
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

// ---------------------------------------------------------------------------
// Python `json.dumps(..., ensure_ascii=False)` compatible serializer
// ---------------------------------------------------------------------------

fn to_python_json(value: &Value) -> String {
    let mut out = String::new();
    write_python_json(value, &mut out);
    out
}

fn write_python_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => {
            out.push_str(&serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_owned()));
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_python_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_owned()));
                out.push_str(": ");
                write_python_json(v, out);
            }
            out.push('}');
        }
    }
}

// ---------------------------------------------------------------------------
// Internal Upstream-Parity V4.1 Pipeline (`encoding.py`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WireRole {
    System,
    User,
    Assistant,
    Tool,
    LatestReminder,
}

#[derive(Debug, Clone)]
enum WireBlock {
    Text(String),
    Image,
    ToolResult {
        tool_use_id: String,
        content: WireToolResultContent,
    },
    Unsupported(String),
}

#[derive(Debug, Clone)]
enum WireToolResultContent {
    Text(String),
    Blocks(Vec<WireBlock>),
}

#[derive(Debug, Clone)]
struct WireToolCall {
    id: String,
    namespace: Option<String>,
    name: String,
    arguments: Value,
}

#[derive(Debug, Clone)]
struct WireMessage {
    role: WireRole,
    content: String,
    content_blocks: Option<Vec<WireBlock>>,
    reasoning_content: Option<String>,
    tools: Vec<Value>,
    response_format: Option<Value>,
    tool_calls: Vec<WireToolCall>,
    tool_call_id: Option<String>,
    task: Option<String>,
    wo_eos: bool,
}

fn validate_no_image_placeholder(text: &str, field: &str) -> Result<(), EncodingError> {
    if text.contains(IMAGE_PLACEHOLDER) {
        return Err(EncodingError::InvalidInput(format!(
            "{field} contains reserved image placeholder '{IMAGE_PLACEHOLDER}'"
        )));
    }
    Ok(())
}

fn split_tool_name(
    name: &str,
    explicit_ns: Option<&str>,
) -> Result<(Option<String>, String), EncodingError> {
    let (ns, bare) = if let Some((prefix, rest)) = name.split_once("::") {
        if let Some(ens) = explicit_ns {
            if ens != prefix {
                return Err(EncodingError::InvalidInput(format!(
                    "conflicting tool namespaces: '{ens}' != '{prefix}'"
                )));
            }
        }
        (Some(prefix.to_owned()), rest.to_owned())
    } else {
        (explicit_ns.map(str::to_owned), name.to_owned())
    };
    if bare.contains("::") {
        return Err(EncodingError::InvalidInput(format!(
            "tool name must not contain '::': '{bare}'"
        )));
    }
    if let Some(ref ns_str) = ns {
        if ns_str.contains("::") {
            return Err(EncodingError::InvalidInput(format!(
                "tool namespace must not contain '::': '{ns_str}'"
            )));
        }
    }
    Ok((ns, bare))
}

fn tool_name_for_encoding(name: &str, namespace: Option<&str>) -> Result<String, EncodingError> {
    let (ns, bare) = split_tool_name(name, namespace)?;
    Ok(match ns {
        Some(prefix) if !prefix.is_empty() => format!("{prefix}::{bare}"),
        _ => bare,
    })
}

fn normalize_tool_for_encoding(tool: &Value) -> Result<Option<Value>, EncodingError> {
    let Some(obj) = tool.as_object() else {
        return Err(EncodingError::InvalidInput(
            "tool schema entry must be a JSON object".to_owned(),
        ));
    };
    if let Some(t) = obj.get("type").and_then(Value::as_str) {
        if t != "function" {
            return Ok(None);
        }
    }
    let Some(func_val) = obj.get("function") else {
        return Err(EncodingError::InvalidInput(
            "tool schema entry missing 'function' object".to_owned(),
        ));
    };
    let Some(mut func) = func_val.as_object().cloned() else {
        return Err(EncodingError::InvalidInput(
            "tool 'function' field must be a JSON object".to_owned(),
        ));
    };
    if let Some(ns) = obj.get("namespace") {
        if !ns.is_null() {
            func.insert("namespace".to_owned(), ns.clone());
        }
    }
    let raw_name = func
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| EncodingError::InvalidInput("tool function missing string 'name'".into()))?
        .to_owned();
    let ns_val = func.shift_remove("namespace");
    let ns_name = match &ns_val {
        Some(Value::String(s)) => Some(s.as_str()),
        Some(Value::Object(m)) => m.get("name").and_then(Value::as_str),
        _ => None,
    };
    let encoded_name = tool_name_for_encoding(&raw_name, ns_name)?;
    func.insert("name".to_owned(), Value::String(encoded_name));

    if let Some(Value::Object(ns_obj)) = ns_val {
        if let Some(ns_desc) = ns_obj.get("description").and_then(Value::as_str) {
            if !ns_desc.is_empty() {
                let existing = func
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let combined = format!("{ns_desc}\n{existing}");
                func.insert("description".to_owned(), Value::String(combined));
            }
        }
    }

    Ok(Some(Value::Object(func)))
}

fn render_tools_block(tools: &[Value]) -> Result<String, EncodingError> {
    let mut schemas = Vec::new();
    for tool in tools {
        if let Some(norm) = normalize_tool_for_encoding(tool)? {
            schemas.push(to_python_json(&norm));
        }
    }
    let mut out = String::new();
    out.push_str(TOOLS_HEADER);
    out.push_str(&schemas.join("\n"));
    out.push_str(TOOLS_FOOTER);
    Ok(out)
}

fn parse_wire_blocks(items: &[Value]) -> Result<Vec<WireBlock>, EncodingError> {
    let mut blocks = Vec::with_capacity(items.len());
    for item in items {
        let Some(obj) = item.as_object() else {
            return Err(EncodingError::InvalidInput(
                "content block must be a JSON object".to_owned(),
            ));
        };
        let block_type = obj.get("type").and_then(Value::as_str).unwrap_or("");
        match block_type {
            "text" => {
                let text = obj.get("text").and_then(Value::as_str).unwrap_or("");
                validate_no_image_placeholder(text, "text block")?;
                blocks.push(WireBlock::Text(text.to_owned()));
            }
            "image" | "image_url" => {
                let has_source = if block_type == "image_url" {
                    match obj.get("image_url") {
                        Some(Value::String(s)) => !s.is_empty(),
                        Some(Value::Object(m)) => m
                            .get("url")
                            .and_then(Value::as_str)
                            .is_some_and(|u| !u.is_empty()),
                        _ => false,
                    }
                } else {
                    ["source", "url", "data"]
                        .iter()
                        .any(|k| obj.get(*k).is_some_and(|v| !v.is_null() && v != ""))
                };
                if !has_source {
                    return Err(EncodingError::InvalidInput(
                        "image block does not contain a valid source".to_owned(),
                    ));
                }
                blocks.push(WireBlock::Image);
            }
            "tool_result" => {
                let tool_use_id = obj
                    .get("tool_use_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let content = match obj.get("content") {
                    Some(Value::Array(arr)) => {
                        WireToolResultContent::Blocks(parse_wire_blocks(arr)?)
                    }
                    Some(Value::String(s)) => WireToolResultContent::Text(s.clone()),
                    _ => WireToolResultContent::Text(String::new()),
                };
                blocks.push(WireBlock::ToolResult {
                    tool_use_id,
                    content,
                });
            }
            other => blocks.push(WireBlock::Unsupported(other.to_owned())),
        }
    }
    Ok(blocks)
}

fn replace_image_blocks(blocks: Vec<WireBlock>) -> Vec<WireBlock> {
    blocks
        .into_iter()
        .map(|block| match block {
            WireBlock::Image => WireBlock::Text(IMAGE_PLACEHOLDER.to_owned()),
            WireBlock::ToolResult {
                tool_use_id,
                content: WireToolResultContent::Blocks(nested),
            } => WireBlock::ToolResult {
                tool_use_id,
                content: WireToolResultContent::Blocks(replace_image_blocks(nested)),
            },
            other => other,
        })
        .collect()
}

fn merge_tool_messages(messages: Vec<WireMessage>) -> Vec<WireMessage> {
    let mut merged: Vec<WireMessage> = Vec::with_capacity(messages.len());
    for mut msg in messages {
        match msg.role {
            WireRole::Tool => {
                let content = if let Some(blocks) = msg.content_blocks.take() {
                    if msg.content.is_empty() {
                        WireToolResultContent::Blocks(blocks)
                    } else {
                        WireToolResultContent::Text(msg.content)
                    }
                } else {
                    WireToolResultContent::Text(msg.content)
                };
                let tool_block = WireBlock::ToolResult {
                    tool_use_id: msg.tool_call_id.unwrap_or_default(),
                    content,
                };
                if let Some(prev) = merged.last_mut() {
                    if prev.role == WireRole::User {
                        if let Some(ref mut prev_blocks) = prev.content_blocks {
                            prev_blocks.push(tool_block);
                            continue;
                        }
                    }
                }
                merged.push(WireMessage {
                    role: WireRole::User,
                    content: String::new(),
                    content_blocks: Some(vec![tool_block]),
                    reasoning_content: None,
                    tools: Vec::new(),
                    response_format: None,
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    task: None,
                    wo_eos: false,
                });
            }
            WireRole::User => {
                let blocks = msg
                    .content_blocks
                    .take()
                    .unwrap_or_else(|| vec![WireBlock::Text(msg.content.clone())]);
                if let Some(prev) = merged.last_mut() {
                    if prev.role == WireRole::User && prev.task.is_none() {
                        if let Some(ref mut prev_blocks) = prev.content_blocks {
                            prev_blocks.extend(blocks);
                            continue;
                        }
                    }
                }
                msg.content_blocks = Some(blocks);
                merged.push(msg);
            }
            _ => merged.push(msg),
        }
    }
    merged
}

fn sort_wire_tool_results(messages: &mut [WireMessage]) {
    let mut last_tool_call_order: HashMap<String, usize> = HashMap::new();
    for msg in messages.iter_mut() {
        if msg.role == WireRole::Assistant && !msg.tool_calls.is_empty() {
            last_tool_call_order.clear();
            for (idx, tc) in msg.tool_calls.iter().enumerate() {
                if !tc.id.is_empty() {
                    last_tool_call_order.insert(tc.id.clone(), idx);
                }
            }
        } else if msg.role == WireRole::User {
            if let Some(ref mut blocks) = msg.content_blocks {
                let tool_indices: Vec<usize> = blocks
                    .iter()
                    .enumerate()
                    .filter_map(|(i, b)| matches!(b, WireBlock::ToolResult { .. }).then_some(i))
                    .collect();
                if tool_indices.len() > 1 && !last_tool_call_order.is_empty() {
                    let mut tool_blocks: Vec<WireBlock> =
                        tool_indices.iter().map(|&i| blocks[i].clone()).collect();
                    tool_blocks.sort_by_key(|b| match b {
                        WireBlock::ToolResult { tool_use_id, .. } => {
                            last_tool_call_order.get(tool_use_id).copied().unwrap_or(0)
                        }
                        _ => 0,
                    });
                    for (&pos, sorted) in tool_indices.iter().zip(tool_blocks) {
                        blocks[pos] = sorted;
                    }
                }
            }
        }
    }
}

fn find_last_user_index(messages: &[WireMessage]) -> isize {
    for idx in (0..messages.len()).rev() {
        let msg = &messages[idx];
        if msg.role == WireRole::User || (msg.role == WireRole::System && idx > 0) {
            if let Some(ref blocks) = msg.content_blocks {
                if !blocks.is_empty()
                    && !blocks
                        .iter()
                        .any(|b| matches!(b, WireBlock::Text(_) | WireBlock::Image))
                {
                    continue;
                }
            }
            return idx as isize;
        }
    }
    -1
}

fn format_wire_tool_call(
    out: &mut String,
    tc: &WireToolCall,
    strict_args: bool,
) -> Result<(), EncodingError> {
    let encoded_name = tool_name_for_encoding(&tc.name, tc.namespace.as_deref())?;
    out.push_str(INVOKE_OPEN_PREFIX);
    out.push_str(&encoded_name);
    out.push_str("\">\n");

    let mut args_val = match &tc.arguments {
        Value::String(s) if s.trim().is_empty() => Value::Object(serde_json::Map::new()),
        Value::Null => Value::Object(serde_json::Map::new()),
        other => other.clone(),
    };
    if !args_val.is_object() {
        for _ in 0..2 {
            if let Value::String(s) = &args_val {
                match serde_json::from_str::<Value>(s) {
                    Ok(parsed) => args_val = parsed,
                    Err(err) => {
                        if strict_args {
                            return Err(EncodingError::InvalidToolArguments {
                                tool_name: tc.name.clone(),
                                reason: err.to_string(),
                            });
                        }
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    let obj = if let Some(map) = args_val.as_object() {
        map.clone()
    } else if strict_args {
        return Err(EncodingError::InvalidToolArguments {
            tool_name: tc.name.clone(),
            reason: "tool call arguments must be a JSON object".to_owned(),
        });
    } else {
        let mut fallback = serde_json::Map::new();
        fallback.insert("arguments".to_owned(), tc.arguments.clone());
        fallback
    };

    let mut first = true;
    for (key, val) in &obj {
        if !first {
            out.push('\n');
        }
        first = false;
        out.push_str(PARAM_OPEN_PREFIX);
        out.push_str(key);
        if let Some(s) = val.as_str() {
            out.push_str("\" string=\"true\">");
            out.push_str(s);
        } else {
            out.push_str("\" string=\"false\">");
            out.push_str(&to_python_json(val));
        }
        out.push_str(PARAM_CLOSE);
    }
    out.push('\n');
    out.push_str(INVOKE_CLOSE);
    Ok(())
}

fn render_wire_messages(
    raw_messages: Vec<WireMessage>,
    reasoning_effort: ReasoningEffort,
    add_bos: bool,
    add_generation_prompt: bool,
    drop_thinking: bool,
    strict_tool_args: bool,
) -> Result<String, EncodingError> {
    let mut messages = merge_tool_messages(raw_messages);
    sort_wire_tool_results(&mut messages);
    for msg in &mut messages {
        if let Some(blocks) = msg.content_blocks.take() {
            msg.content_blocks = Some(replace_image_blocks(blocks));
        }
    }

    let thinking = reasoning_effort.is_thinking_enabled();
    let effective_drop_thinking = drop_thinking && !messages.iter().any(|m| !m.tools.is_empty());

    let last_user_idx = find_last_user_index(&messages);
    if thinking && effective_drop_thinking {
        for (idx, msg) in messages.iter_mut().enumerate() {
            if msg.role == WireRole::Assistant && (idx as isize) < last_user_idx {
                msg.reasoning_content = None;
            }
        }
    }

    let mut out = String::new();
    if add_bos {
        out.push_str(BOS_TOKEN);
    }

    for (idx, msg) in messages.iter().enumerate() {
        let reasoning_effort_prompt = if idx == 0 {
            reasoning_effort.effort_directive()
        } else {
            None
        };
        if idx == 0 && (reasoning_effort_prompt.is_some() || msg.role == WireRole::System) {
            out.push_str(SYSTEM_TOKEN);
        }
        if let Some(ref directive) = reasoning_effort_prompt {
            out.push_str(directive);
        }

        match msg.role {
            WireRole::System => {
                if idx > 0 {
                    out.push_str(SYSTEM_TOKEN);
                }
                out.push_str(&msg.content);
                if !msg.tools.is_empty() {
                    out.push_str("\n\n");
                    out.push_str(&render_tools_block(&msg.tools)?);
                }
                if let Some(ref schema) = msg.response_format {
                    out.push_str("\n\n");
                    out.push_str(RESPONSE_FORMAT_HEADER);
                    out.push_str(&to_python_json(schema));
                }
            }
            WireRole::User => {
                out.push_str(USER_TOKEN);
                if let Some(ref blocks) = msg.content_blocks {
                    for (b_idx, block) in blocks.iter().enumerate() {
                        if b_idx > 0 {
                            out.push_str("\n\n");
                        }
                        match block {
                            WireBlock::Text(text) => out.push_str(text),
                            WireBlock::Image => out.push_str(IMAGE_PLACEHOLDER),
                            WireBlock::ToolResult { content, .. } => {
                                out.push_str(TOOL_RESULT_OPEN);
                                match content {
                                    WireToolResultContent::Text(s) => out.push_str(s),
                                    WireToolResultContent::Blocks(nested) => {
                                        for (n_idx, nb) in nested.iter().enumerate() {
                                            if n_idx > 0 {
                                                out.push_str("\n\n");
                                            }
                                            match nb {
                                                WireBlock::Text(t) => out.push_str(t),
                                                WireBlock::Image => {
                                                    out.push_str(IMAGE_PLACEHOLDER);
                                                }
                                                WireBlock::Unsupported(kind) => {
                                                    out.push_str(&format!("[Unsupported {kind}]"));
                                                }
                                                WireBlock::ToolResult { .. } => {
                                                    out.push_str("[Unsupported tool_result]");
                                                }
                                            }
                                        }
                                    }
                                }
                                out.push_str(TOOL_RESULT_CLOSE);
                            }
                            WireBlock::Unsupported(kind) => {
                                out.push_str(&format!("[Unsupported {kind}]"));
                            }
                        }
                    }
                } else {
                    out.push_str(&msg.content);
                }
            }
            WireRole::LatestReminder => {
                out.push_str(LATEST_REMINDER_TOKEN);
                out.push_str(&msg.content);
            }
            WireRole::Assistant => {
                let prev_has_task = idx > 0 && messages[idx - 1].task.is_some();
                if thinking
                    && !prev_has_task
                    && (!effective_drop_thinking || (idx as isize) > last_user_idx)
                {
                    if let Some(ref rc) = msg.reasoning_content {
                        out.push_str(rc);
                    }
                    out.push_str(THINK_END_TOKEN);
                }
                out.push_str(&msg.content);
                if !msg.tool_calls.is_empty() {
                    out.push_str("\n\n");
                    out.push_str(TOOL_CALLS_OPEN);
                    out.push('\n');
                    for (tc_idx, tc) in msg.tool_calls.iter().enumerate() {
                        if tc_idx > 0 {
                            out.push('\n');
                        }
                        format_wire_tool_call(&mut out, tc, strict_tool_args)?;
                    }
                    out.push('\n');
                    out.push_str(TOOL_CALLS_CLOSE);
                }
                if !msg.wo_eos {
                    out.push_str(EOS_TOKEN);
                }
            }
            WireRole::Tool => {
                unreachable!("tool messages are merged before rendering");
            }
        }

        // Transition tokens appended after this message based on what follows.
        let is_last = idx + 1 == messages.len();
        if is_last && !add_generation_prompt {
            continue;
        }
        if !is_last
            && !matches!(
                messages[idx + 1].role,
                WireRole::Assistant | WireRole::LatestReminder
            )
        {
            continue;
        }

        if let Some(ref task) = msg.task {
            let task_sp = task_special_token(task).ok_or_else(|| {
                EncodingError::InvalidInput(format!("invalid DeepSeek-V4.1 task '{task}'"))
            })?;
            if task != "action" {
                out.push_str(task_sp);
            } else {
                out.push_str(ASSISTANT_TOKEN);
                if thinking {
                    out.push_str(THINK_START_TOKEN);
                } else {
                    out.push_str(THINK_END_TOKEN);
                }
                out.push_str(task_sp);
            }
        } else if msg.role == WireRole::User || (msg.role == WireRole::System && idx > 0) {
            out.push_str(ASSISTANT_TOKEN);
            if thinking && (!effective_drop_thinking || (idx as isize) >= last_user_idx) {
                out.push_str(THINK_START_TOKEN);
            } else {
                out.push_str(THINK_END_TOKEN);
            }
        }
    }

    Ok(out)
}

/// Encode messages into the authoritative DeepSeek-V4.1 prompt wire format.
pub fn encode_chat_prompt(
    messages: &[ChatMessage],
    options: &EncodePromptOptions,
) -> Result<EncodedPrompt, EncodingError> {
    let mut wire_messages = Vec::with_capacity(messages.len() + 1);
    for msg in messages {
        validate_no_image_placeholder(&msg.content, "message content")?;
        if let Some(ref rc) = msg.reasoning_content {
            validate_no_image_placeholder(rc, "reasoning_content")?;
        }
        let role = match msg.role {
            ChatRole::System => WireRole::System,
            ChatRole::User | ChatRole::Developer => WireRole::User,
            ChatRole::Assistant => WireRole::Assistant,
            ChatRole::Tool => WireRole::Tool,
        };
        let tool_calls = msg
            .tool_calls
            .iter()
            .map(|tc| WireToolCall {
                id: tc.id.clone(),
                namespace: tc.namespace.clone(),
                name: tc.function.name.clone(),
                arguments: tc.function.arguments.clone(),
            })
            .collect();
        wire_messages.push(WireMessage {
            role,
            content: msg.content.clone(),
            content_blocks: None,
            reasoning_content: msg.reasoning_content.clone(),
            tools: Vec::new(),
            response_format: None,
            tool_calls,
            tool_call_id: msg.tool_call_id.clone(),
            task: None,
            wo_eos: false,
        });
    }

    let tool_values: Vec<Value> = options
        .tools
        .iter()
        .map(|t| {
            let mut m = serde_json::Map::new();
            m.insert("type".to_owned(), Value::String(t.tool_type.clone()));
            m.insert("function".to_owned(), t.function.clone());
            Value::Object(m)
        })
        .collect();

    if !tool_values.is_empty() || options.response_format.is_some() {
        if wire_messages
            .first()
            .is_some_and(|m| m.role == WireRole::System)
        {
            wire_messages[0].tools = tool_values;
            wire_messages[0].response_format = options.response_format.clone();
        } else {
            wire_messages.insert(
                0,
                WireMessage {
                    role: WireRole::System,
                    content: String::new(),
                    content_blocks: None,
                    reasoning_content: None,
                    tools: tool_values,
                    response_format: options.response_format.clone(),
                    tool_calls: Vec::new(),
                    tool_call_id: None,
                    task: None,
                    wo_eos: false,
                },
            );
        }
    }

    let prompt = render_wire_messages(
        wire_messages,
        options.reasoning_effort,
        options.add_bos,
        options.add_generation_prompt,
        options.drop_thinking,
        true,
    )?;

    Ok(EncodedPrompt {
        prompt,
        reasoning_effort: options.reasoning_effort,
        request_starts_in_thinking: options.request_starts_in_thinking(),
    })
}

fn parse_wire_message_json(val: &Value) -> Result<WireMessage, EncodingError> {
    let Some(obj) = val.as_object() else {
        return Err(EncodingError::InvalidInput(
            "message entry must be a JSON object".to_owned(),
        ));
    };
    let role_str = obj
        .get("role")
        .and_then(Value::as_str)
        .ok_or_else(|| EncodingError::InvalidInput("message missing string 'role'".to_owned()))?;
    let role = match role_str {
        "system" => WireRole::System,
        "user" | "developer" => WireRole::User,
        "assistant" => WireRole::Assistant,
        "tool" => WireRole::Tool,
        "latest_reminder" => WireRole::LatestReminder,
        other => {
            return Err(EncodingError::InvalidInput(format!(
                "unsupported role '{other}'"
            )));
        }
    };

    let mut content = String::new();
    let mut content_blocks = None;
    match obj.get("content") {
        Some(Value::String(s)) => {
            validate_no_image_placeholder(s, "message content")?;
            content = s.clone();
        }
        Some(Value::Array(arr)) => {
            content_blocks = Some(parse_wire_blocks(arr)?);
        }
        Some(Value::Null) | None => {}
        Some(other) => {
            return Err(EncodingError::InvalidInput(format!(
                "unsupported message content type: {other}"
            )));
        }
    }
    if let Some(Value::Array(arr)) = obj.get("content_blocks") {
        content_blocks = Some(parse_wire_blocks(arr)?);
    }

    let reasoning_content = obj
        .get("reasoning_content")
        .and_then(Value::as_str)
        .map(str::to_owned);
    if let Some(ref rc) = reasoning_content {
        validate_no_image_placeholder(rc, "reasoning_content")?;
    }

    let tools = obj
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let response_format = obj.get("response_format").filter(|v| !v.is_null()).cloned();

    let mut tool_calls = Vec::new();
    if let Some(tcs) = obj.get("tool_calls").and_then(Value::as_array) {
        for tc in tcs {
            let Some(tc_obj) = tc.as_object() else {
                return Err(EncodingError::InvalidInput(
                    "tool_calls entry must be a JSON object".to_owned(),
                ));
            };
            let Some(func_obj) = tc_obj.get("function").and_then(Value::as_object) else {
                return Err(EncodingError::InvalidInput(
                    "tool_calls entry missing 'function' object".to_owned(),
                ));
            };
            let name = func_obj
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    EncodingError::InvalidInput("tool_call function missing string 'name'".into())
                })?
                .to_owned();
            let id = tc_obj
                .get("id")
                .and_then(Value::as_str)
                .or_else(|| func_obj.get("id").and_then(Value::as_str))
                .unwrap_or("")
                .to_owned();
            let namespace = tc_obj
                .get("namespace")
                .and_then(Value::as_str)
                .or_else(|| func_obj.get("namespace").and_then(Value::as_str))
                .map(str::to_owned);
            let arguments = func_obj.get("arguments").cloned().unwrap_or(Value::Null);
            tool_calls.push(WireToolCall {
                id,
                namespace,
                name,
                arguments,
            });
        }
    }

    let tool_call_id = obj
        .get("tool_call_id")
        .and_then(Value::as_str)
        .map(str::to_owned);
    let task = obj.get("task").and_then(Value::as_str).map(str::to_owned);
    let wo_eos = obj.get("wo_eos").and_then(Value::as_bool).unwrap_or(false);

    Ok(WireMessage {
        role,
        content,
        content_blocks,
        reasoning_content,
        tools,
        response_format,
        tool_calls,
        tool_call_id,
        task,
        wo_eos,
    })
}

/// Encode an upstream `encoding/tests/test_input_*.json` case value
/// (either a bare JSON array of messages or a `{thinking_mode, reasoning_effort,
/// tools, messages}` object) using the exact `encoding.py` `load_cases` +
/// `encode_case` contract.
pub fn encode_case_json(
    case_json: &Value,
    default_thinking: bool,
) -> Result<EncodedPrompt, EncodingError> {
    let (messages_arr, top_tools, thinking_mode_str, effort_val) = match case_json {
        Value::Array(arr) => (arr.as_slice(), None, None, None),
        Value::Object(obj) => {
            let msgs = obj
                .get("messages")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    EncodingError::InvalidInput("case object missing 'messages' array".to_owned())
                })?;
            let tools = obj.get("tools").and_then(Value::as_array).cloned();
            let mode = obj.get("thinking_mode").and_then(Value::as_str);
            let effort = obj.get("reasoning_effort").filter(|v| !v.is_null());
            (msgs.as_slice(), tools, mode, effort)
        }
        _ => {
            return Err(EncodingError::InvalidInput(
                "case JSON must be a message array or case object".to_owned(),
            ));
        }
    };

    let thinking = match thinking_mode_str {
        Some("thinking") => true,
        Some("chat") => false,
        Some(other) => {
            return Err(EncodingError::InvalidInput(format!(
                "invalid thinking_mode '{other}'"
            )));
        }
        None => default_thinking,
    };

    let reasoning_effort = if thinking {
        match effort_val {
            Some(v) => parse_reasoning_effort_json(v)?,
            None => ReasoningEffort::default_enabled(),
        }
    } else {
        ReasoningEffort::Disabled
    };

    let mut wire_messages = Vec::with_capacity(messages_arr.len());
    for msg_val in messages_arr {
        wire_messages.push(parse_wire_message_json(msg_val)?);
    }
    if let Some(tools) = top_tools {
        if wire_messages.is_empty() {
            return Err(EncodingError::InvalidInput(
                "a case with tools must contain at least one message".to_owned(),
            ));
        }
        wire_messages[0].tools = tools;
    }

    let prompt = render_wire_messages(wire_messages, reasoning_effort, true, true, true, false)?;
    let request_starts_in_thinking = prompt.ends_with(THINK_START_TOKEN);

    Ok(EncodedPrompt {
        prompt,
        reasoning_effort,
        request_starts_in_thinking,
    })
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
        assert!(encoded.prompt.starts_with(
            "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 75 \
             (range 1-100, the higher the value, the more thorough the reasoning)\n\n\
             You are helpful."
        ));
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
            .ends_with("<｜User｜>And Germany?<｜Assistant｜><think>"));

        // Thinking disabled ends with bare `</think>`, emits no Reasoning Effort header,
        // and sets `request_starts_in_thinking = false`.
        let opts_off = EncodePromptOptions {
            reasoning_effort: ReasoningEffort::Disabled,
            ..Default::default()
        };
        let encoded_off = encode_chat_prompt(&msgs, &opts_off).unwrap();
        assert!(!encoded_off.request_starts_in_thinking);
        assert!(!encoded_off.prompt.contains("Reasoning Effort:"));
        assert!(encoded_off
            .prompt
            .starts_with("<｜begin▁of▁sentence｜><｜System｜>You are helpful."));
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

        assert!(encoded.prompt.starts_with(
            "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 80 \
             (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
        ));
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
        assert!(encoded.prompt.ends_with("<｜Assistant｜><think>"));
    }

    #[test]
    fn matches_all_five_upstream_encoding_vectors_character_for_character() {
        let cases: [(&str, &str, &str, bool); 5] = [
            (
                "test_input_1",
                include_str!("../tests/data/encoding/test_input_1.json"),
                include_str!("../tests/data/encoding/test_output_1.txt"),
                false,
            ),
            (
                "test_input_2",
                include_str!("../tests/data/encoding/test_input_2.json"),
                include_str!("../tests/data/encoding/test_output_2.txt"),
                false,
            ),
            (
                "test_input_3",
                include_str!("../tests/data/encoding/test_input_3.json"),
                include_str!("../tests/data/encoding/test_output_3.txt"),
                false,
            ),
            (
                "test_input_4",
                include_str!("../tests/data/encoding/test_input_4.json"),
                include_str!("../tests/data/encoding/test_output_4.txt"),
                false,
            ),
            (
                "test_input_5",
                include_str!("../tests/data/encoding/test_input_5.json"),
                include_str!("../tests/data/encoding/test_output_5.txt"),
                true,
            ),
        ];

        for (name, input_raw, expected_output, expect_thinking_entry) in cases {
            let parsed: Value = serde_json::from_str(input_raw)
                .unwrap_or_else(|e| panic!("{name}: invalid JSON: {e}"));
            let encoded = encode_case_json(&parsed, false)
                .unwrap_or_else(|e| panic!("{name}: encode_case_json failed: {e}"));
            assert_eq!(
                encoded.prompt, expected_output,
                "{name}: encoded prompt diverged from upstream test_output"
            );
            assert_eq!(
                encoded.request_starts_in_thinking, expect_thinking_entry,
                "{name}: unexpected request_starts_in_thinking"
            );
        }
    }
}
