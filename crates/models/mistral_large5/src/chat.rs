#![forbid(unsafe_code)]

//! Mistral 5 (`mistral_large5`) chat template rendering and `reasoning_effort`
//! normalization (`[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]`,
//! `[INST]`, `[IMG]`/`[IMG_BREAK]`/`[IMG_END]`, `[THINK]...[/THINK]`,
//! `[TOOL_CALLS]<name>[ARGS]<json>`, `[TOOL_RESULTS]`).

use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use blocks::gguf::{GgufFile, GgufShardSet};
use minijinja::{
    Environment, Error as JinjaError, ErrorKind as JinjaErrorKind, Value as JinjaValue,
};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

/// Canonical pure-Jinja2 Mistral 5 chat template fallback (matching
/// `tools/convert/convert/models/mistral_large5.py`).
pub const DEFAULT_MISTRAL_LARGE5_CHAT_TEMPLATE: &str = r#"{{- bos_token -}}
{%- set effort = reasoning_effort | default('high') -%}
{%- if effort in ('none', 'minimal') -%}
    {%- set effort = 'low' -%}
{%- endif -%}
{%- set sys = namespace(parts=[]) -%}
{%- for msg in messages -%}
    {%- if msg.get('role') == 'system' -%}
        {%- if msg.get('content') is string -%}
            {%- set sys.parts = sys.parts + [msg['content']] -%}
        {%- elif msg.get('content') is iterable -%}
            {%- for part in msg['content'] -%}
                {%- if part is mapping and part.get('type') == 'text' -%}
                    {%- set sys.parts = sys.parts + [part.get('text', '')] -%}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
    {%- endif -%}
{%- endfor -%}
{%- if sys.parts -%}
    {{- '[SYSTEM_PROMPT]' ~ (sys.parts | join('\n\n')) ~ '[/SYSTEM_PROMPT]' -}}
{%- endif -%}
{%- if tools -%}
    {{- '[AVAILABLE_TOOLS]' ~ (tools | tojson) ~ '[/AVAILABLE_TOOLS]' -}}
{%- endif -%}
{{- '[MODEL_SETTINGS]' ~ ({'reasoning_effort': effort} | tojson) ~ '[/MODEL_SETTINGS]' -}}
{%- for msg in messages -%}
    {%- set role = msg.get('role') -%}
    {%- if role == 'system' -%}
    {%- elif role == 'user' -%}
        {{- '[INST]' -}}
        {%- set content = msg.get('content') -%}
        {%- if content is string -%}
            {{- content -}}
        {%- elif content is iterable -%}
            {%- for part in content -%}
                {%- if part is string -%}
                    {{- part -}}
                {%- elif part.get('type') == 'text' -%}
                    {{- part.get('text', '') -}}
                {%- elif part.get('type') in ('image', 'image_url') -%}
                    {{- '[IMG]' -}}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {{- '[/INST]' -}}
    {%- elif role == 'assistant' -%}
        {%- set reasoning = msg.get('reasoning_content') or msg.get('reasoning') -%}
        {%- if reasoning -%}
            {{- '[THINK]' ~ reasoning ~ '[/THINK]' -}}
        {%- endif -%}
        {%- if msg.get('content') -%}
            {{- msg['content'] -}}
        {%- endif -%}
        {%- if msg.get('tool_calls') -%}
            {%- for call in msg['tool_calls'] -%}
                {%- set fn = call.get('function', call) -%}
                {%- set fn_name = fn.get('name', '') -%}
                {%- set fn_args = fn.get('arguments', {}) -%}
                {%- set args_json = fn_args if fn_args is string else (fn_args | tojson) -%}
                {{- '[TOOL_CALLS]' ~ fn_name ~ '[ARGS]' ~ args_json -}}
            {%- endfor -%}
        {%- endif -%}
        {{- eos_token -}}
    {%- elif role == 'tool' -%}
        {%- set content = msg.get('content', '') -%}
        {%- set body = content if content is string else (content | tojson) -%}
        {{- '[TOOL_RESULTS]' ~ body ~ '[/TOOL_RESULTS]' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {%- if effort != 'low' -%}
        {{- '[THINK]' -}}
    {%- endif -%}
{%- endif -%}"#;

/// Mistral 5 reasoning effort levels (`low`, `high`, `max`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Low,
    #[default]
    High,
    Max,
}

impl ReasoningEffort {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::High => "high",
            Self::Max => "max",
        }
    }

    /// Whether the generation prompt opens an assistant `[THINK]` block.
    pub const fn starts_with_think(self) -> bool {
        !matches!(self, Self::Low)
    }
}

/// Normalize caller-supplied `reasoning_effort` (`"none"`/`"minimal"`/`"low"` -> `Low`,
/// `"high"` -> `High`, `"max"` -> `Max`, `None` -> `High`).
pub fn normalize_reasoning_effort(raw: Option<&str>) -> Result<ReasoningEffort, ChatError> {
    match raw.map(str::trim) {
        None | Some("") => Ok(ReasoningEffort::High),
        Some(s) if s.eq_ignore_ascii_case("low") => Ok(ReasoningEffort::Low),
        Some(s) if s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("minimal") => {
            Ok(ReasoningEffort::Low)
        }
        Some(s) if s.eq_ignore_ascii_case("high") => Ok(ReasoningEffort::High),
        Some(s) if s.eq_ignore_ascii_case("max") => Ok(ReasoningEffort::Max),
        Some(other) => Err(ChatError::InvalidReasoningEffort(other.to_string())),
    }
}

/// Errors produced during chat template loading or rendering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatError {
    Io(String),
    Template(String),
    InvalidReasoningEffort(String),
}

impl fmt::Display for ChatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "chat template I/O error: {msg}"),
            Self::Template(msg) => write!(f, "chat template render error: {msg}"),
            Self::InvalidReasoningEffort(val) => write!(
                f,
                "invalid Mistral 5 reasoning_effort {val:?} (expected low, high, max, none, or minimal)"
            ),
        }
    }
}

impl std::error::Error for ChatError {}

/// Role of one conversation message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

/// One multimodal content part inside a user or system message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    Image,
    ImageUrl { url: String },
}

/// Message body (plain string or multimodal parts).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ChatContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

/// Assistant tool call entry for multi-turn prompt rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatToolCall {
    pub name: String,
    pub arguments: JsonValue,
}

/// One chat message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: ChatContent,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatToolCall>>,
}

impl ChatMessage {
    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: ChatRole::System,
            content: ChatContent::Text(text.into()),
            reasoning_content: None,
            tool_calls: None,
        }
    }

    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            content: ChatContent::Text(text.into()),
            reasoning_content: None,
            tool_calls: None,
        }
    }

    pub fn user_parts(parts: Vec<ContentPart>) -> Self {
        Self {
            role: ChatRole::User,
            content: ChatContent::Parts(parts),
            reasoning_content: None,
            tool_calls: None,
        }
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: ChatContent::Text(text.into()),
            reasoning_content: None,
            tool_calls: None,
        }
    }

    pub fn tool(body: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Tool,
            content: ChatContent::Text(body.into()),
            reasoning_content: None,
            tool_calls: None,
        }
    }
}

/// Rendering options for [`MistralLarge5ChatTemplate::render`].
///
/// Note that [`Default`] sets `add_generation_prompt: true` (the inference-serving
/// default for opening the assistant turn); callers formatting history without a
/// generation prompt should set `add_generation_prompt: false` explicitly.
#[derive(Debug, Clone)]
pub struct RenderOptions<'a> {
    pub tools: &'a [JsonValue],
    pub reasoning_effort: ReasoningEffort,
    /// Whether to append the assistant generation prompt (and `[THINK]` under
    /// high/max effort). Defaults to `true` in [`Default`].
    pub add_generation_prompt: bool,
    pub bos_token: &'a str,
    pub eos_token: &'a str,
}

impl Default for RenderOptions<'_> {
    fn default() -> Self {
        Self {
            tools: &[],
            reasoning_effort: ReasoningEffort::High,
            add_generation_prompt: true,
            bos_token: "<s>",
            eos_token: "</s>",
        }
    }
}

/// Loaded Mistral 5 Jinja2 chat template with a pre-compiled minijinja
/// environment reused across renders.
#[derive(Debug, Clone)]
pub struct MistralLarge5ChatTemplate {
    source: String,
    env: Arc<Environment<'static>>,
}

impl MistralLarge5ChatTemplate {
    /// Load `chat_template.jinja` or `tokenizer_config.json["chat_template"]` from `dir`,
    /// falling back to [`DEFAULT_MISTRAL_LARGE5_CHAT_TEMPLATE`] when absent.
    pub fn from_dir_or_default(dir: &Path) -> Result<Self, ChatError> {
        let jinja_path = dir.join("chat_template.jinja");
        if jinja_path.is_file() {
            let src = fs::read_to_string(&jinja_path)
                .map_err(|e| ChatError::Io(format!("{}: {e}", jinja_path.display())))?;
            if !src.trim().is_empty() {
                return Self::from_source(src);
            }
        }
        let tok_cfg_path = dir.join("tokenizer_config.json");
        if tok_cfg_path.is_file() {
            let raw = fs::read_to_string(&tok_cfg_path)
                .map_err(|e| ChatError::Io(format!("{}: {e}", tok_cfg_path.display())))?;
            match serde_json::from_str::<JsonValue>(&raw) {
                Ok(doc) => {
                    if let Some(tmpl) = doc.get("chat_template").and_then(JsonValue::as_str) {
                        if !tmpl.trim().is_empty() {
                            return Self::from_source(tmpl.to_string());
                        }
                    }
                }
                Err(err) => {
                    eprintln!(
                        "genie: warning: mistral_large5: invalid JSON in {}: {err}; falling back to built-in chat template",
                        tok_cfg_path.display()
                    );
                }
            }
        }
        Self::from_source(DEFAULT_MISTRAL_LARGE5_CHAT_TEMPLATE.to_string())
    }

    pub fn from_source(source: String) -> Result<Self, ChatError> {
        let env = Arc::new(build_jinja_env(&source)?);
        Ok(Self { source, env })
    }

    /// Load `tokenizer.chat_template` from a parsed [`GgufFile`], falling back to
    /// [`DEFAULT_MISTRAL_LARGE5_CHAT_TEMPLATE`] when absent or empty.
    pub fn from_gguf_file(file: &GgufFile) -> Result<Self, ChatError> {
        if let Some(tmpl) = file.metadata_str("tokenizer.chat_template") {
            if !tmpl.trim().is_empty() {
                return Self::from_source(tmpl.to_string());
            }
        }
        Self::from_source(DEFAULT_MISTRAL_LARGE5_CHAT_TEMPLATE.to_string())
    }

    /// Load `tokenizer.chat_template` from the primary shard of a [`GgufShardSet`],
    /// falling back to [`DEFAULT_MISTRAL_LARGE5_CHAT_TEMPLATE`] when absent or empty.
    pub fn from_gguf_shard_set(shards: &GgufShardSet) -> Result<Self, ChatError> {
        Self::from_gguf_file(shards.primary())
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    /// Render a conversation into the Mistral 5 prompt string.
    ///
    /// Assistant `tool_calls` are lowered with both flat (`name`, `arguments`) and
    /// OpenAI/Mistral nested (`id`, `type`, `function: { name, arguments }`) fields
    /// so both [`DEFAULT_MISTRAL_LARGE5_CHAT_TEMPLATE`] and the embedded NemoChonk
    /// GGUF Jinja template render tool calls cleanly without `UndefinedError`.
    pub fn render(
        &self,
        messages: &[ChatMessage],
        options: &RenderOptions<'_>,
    ) -> Result<String, ChatError> {
        let tmpl = self
            .env
            .get_template("chat")
            .map_err(|e| ChatError::Template(e.to_string()))?;

        let lowered_messages = lower_messages_for_jinja(messages);
        let ctx = minijinja::context! {
            messages => JinjaValue::from_serialize(&lowered_messages),
            tools => JinjaValue::from_serialize(options.tools),
            reasoning_effort => options.reasoning_effort.as_str(),
            add_generation_prompt => options.add_generation_prompt,
            bos_token => options.bos_token,
            eos_token => options.eos_token,
        };
        tmpl.render(ctx)
            .map_err(|e| ChatError::Template(e.to_string()))
    }
}

fn lower_messages_for_jinja(messages: &[ChatMessage]) -> Vec<JsonValue> {
    let mut call_counter = 0usize;
    let mut out = Vec::with_capacity(messages.len());
    for msg in messages {
        let mut obj = serde_json::Map::new();
        obj.insert(
            "role".to_string(),
            serde_json::to_value(msg.role).unwrap_or(JsonValue::Null),
        );
        obj.insert(
            "content".to_string(),
            serde_json::to_value(&msg.content).unwrap_or(JsonValue::Null),
        );
        if let Some(reasoning) = &msg.reasoning_content {
            obj.insert(
                "reasoning_content".to_string(),
                JsonValue::String(reasoning.clone()),
            );
        }
        if let Some(calls) = &msg.tool_calls {
            let mut lowered_calls = Vec::with_capacity(calls.len());
            for call in calls {
                let id = format!("call{call_counter:05}");
                call_counter += 1;
                lowered_calls.push(serde_json::json!({
                    "id": id,
                    "type": "function",
                    "name": call.name,
                    "arguments": call.arguments,
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments,
                    },
                }));
            }
            obj.insert("tool_calls".to_string(), JsonValue::Array(lowered_calls));
        }
        out.push(JsonValue::Object(obj));
    }
    out
}

fn build_jinja_env(source: &str) -> Result<Environment<'static>, ChatError> {
    let mut env = Environment::new();
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_filter(
        "tojson",
        |value: JinjaValue| -> Result<String, JinjaError> {
            serde_json::to_string(&value).map_err(|err| {
                JinjaError::new(
                    JinjaErrorKind::InvalidOperation,
                    format!("tojson serialization failed: {err}"),
                )
            })
        },
    );
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<String, JinjaError> {
            Err(JinjaError::new(JinjaErrorKind::InvalidOperation, msg))
        },
    );
    env.add_template_owned("chat".to_string(), source.to_string())
        .map_err(|e| ChatError::Template(e.to_string()))?;
    Ok(env)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_reasoning_effort() {
        assert_eq!(
            normalize_reasoning_effort(None).unwrap(),
            ReasoningEffort::High
        );
        assert_eq!(
            normalize_reasoning_effort(Some("none")).unwrap(),
            ReasoningEffort::Low
        );
        assert_eq!(
            normalize_reasoning_effort(Some("minimal")).unwrap(),
            ReasoningEffort::Low
        );
        assert_eq!(
            normalize_reasoning_effort(Some("LOW")).unwrap(),
            ReasoningEffort::Low
        );
        assert_eq!(
            normalize_reasoning_effort(Some("high")).unwrap(),
            ReasoningEffort::High
        );
        assert_eq!(
            normalize_reasoning_effort(Some("max")).unwrap(),
            ReasoningEffort::Max
        );
        assert!(normalize_reasoning_effort(Some("ultra")).is_err());
    }

    #[test]
    fn renders_system_tools_image_thinking_and_tool_calls() {
        let tmpl = MistralLarge5ChatTemplate::from_source(
            DEFAULT_MISTRAL_LARGE5_CHAT_TEMPLATE.to_string(),
        )
        .expect("compile default template");
        let tools =
            vec![serde_json::json!({"type": "function", "function": {"name": "get_weather"}})];
        let messages = vec![
            ChatMessage::system("Be concise."),
            ChatMessage::user_parts(vec![
                ContentPart::Image,
                ContentPart::Text {
                    text: "Describe this.".to_string(),
                },
            ]),
            ChatMessage {
                role: ChatRole::Assistant,
                content: ChatContent::Text("Calling tool.".to_string()),
                reasoning_content: Some("need weather".to_string()),
                tool_calls: Some(vec![ChatToolCall {
                    name: "get_weather".to_string(),
                    arguments: serde_json::json!({"city": "Paris"}),
                }]),
            },
            ChatMessage::tool(r#"{"temp":20}"#),
        ];

        let high = tmpl
            .render(
                &messages,
                &RenderOptions {
                    tools: &tools,
                    reasoning_effort: ReasoningEffort::High,
                    add_generation_prompt: true,
                    ..RenderOptions::default()
                },
            )
            .expect("render high");
        assert!(high.starts_with("<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"));
        assert!(
            high.contains(r#"[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]"#)
                || high.contains(r#"[MODEL_SETTINGS]{"reasoning_effort":"high"}[/MODEL_SETTINGS]"#)
        );
        assert!(high.contains("[INST][IMG]Describe this.[/INST]"));
        assert!(
            high.contains("[THINK]need weather[/THINK]Calling tool.[TOOL_CALLS]get_weather[ARGS]")
        );
        assert!(high.contains(r#"[TOOL_RESULTS]{"temp":20}[/TOOL_RESULTS]"#));
        assert!(high.ends_with("[THINK]"));

        // `low` does NOT open `[THINK]` at generation prompt.
        let low = tmpl
            .render(
                &[ChatMessage::user("Hi")],
                &RenderOptions {
                    reasoning_effort: ReasoningEffort::Low,
                    add_generation_prompt: true,
                    ..RenderOptions::default()
                },
            )
            .expect("render low");
        assert!(!low.ends_with("[THINK]"));
        assert!(low.ends_with("[/INST]"));
    }
}
