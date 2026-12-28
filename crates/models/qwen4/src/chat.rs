#![forbid(unsafe_code)]

//! Tokenizer (`tokenizer.json`, `tokenizer-compat/tokenizer.json`,
//! `tiktoken.model`, and GGUF `tokenizer.ggml.*`), Qwen4 chat template
//! rendering (`reasoning_effort` `off`/`low`/`medium`/`high`/`xhigh`), and
//! streaming `<think>` + XML `<tool_call>` parsing for `qwen4_moe` and
//! `qwen4exp`.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs;
use std::path::Path;

use blocks::gguf::{GgufFile, GgufShardSet};
use blocks::gguf_tokenizer::{EncodeOptions as GgufEncodeOptions, GgufTokenizer};
use fancy_regex::Regex;
use minijinja::{
    value::Kwargs, Environment, Error as JinjaError, ErrorKind as JinjaErrorKind,
    Value as JinjaValue,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};
use unicode_normalization::UnicodeNormalization;

/// Standard Qwen byte-level BPE pre-tokenization pattern used when loading
/// `tiktoken.model` checkpoints (includes Unicode combining marks `\p{M}`).
pub const DEFAULT_QWEN_SPLIT_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Built-in Qwen4 Jinja chat template supporting `reasoning_effort`
/// (`off`, `low`, `high`, `xhigh`), `enable_thinking`, `preserve_thinking`,
/// developer/system/user/assistant/tool roles, XML tool calls, tool-result
/// reordering by `tool_call_id`, and multimodal placeholder tags.
pub const DEFAULT_QWEN4_CHAT_TEMPLATE: &str = r#"{%- macro render_content(content) -%}
    {%- if content is string -%}
        {{- content -}}
    {%- elif content is iterable and content is not mapping -%}
        {%- for item in content -%}
            {%- if item is string -%}
                {{- item -}}
            {%- elif item.get('type') == 'text' -%}
                {{- item.get('text', '') | default('', true) -}}
            {%- elif item.get('type') in ('image', 'image_url') -%}
                {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
            {%- elif item.get('type') in ('video', 'video_url') -%}
                {{- '<|vision_start|><|video_pad|><|vision_end|>' -}}
            {%- elif item.get('type') in ('audio', 'audio_url') -%}
                {{- '<|audio_start|><|audio_pad|><|audio_end|>' -}}
            {%- else -%}
                {{- raise_exception('Unexpected content part type ' ~ item.get('type') ~ '. Supported types are text, image, image_url, video, video_url, audio and audio_url.') -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif content is not none -%}
        {{- content | tojson -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_reasoning(reasoning) -%}
    {%- if reasoning is string -%}
        {{- reasoning -}}
    {%- elif reasoning is iterable and reasoning is not mapping -%}
        {%- for item in reasoning -%}
            {%- if item is string -%}
                {{- item -}}
            {%- elif item.get('type') in (none, 'text') -%}
                {{- item.get('text', '') | default('', true) -}}
            {%- else -%}
                {{- item | tojson -}}
            {%- endif -%}
        {%- endfor -%}
    {%- elif reasoning is not none -%}
        {{- reasoning | tojson -}}
    {%- endif -%}
{%- endmacro -%}
{%- macro render_tools(tools) -%}
    {{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n' -}}
    {%- for tool in tools -%}
        {%- if tool is not mapping -%}
            {{- raise_exception('Unexpected tool spec ' ~ tool ~ '. Expected a function schema dict.') -}}
        {%- elif tool.get('type') == 'function' and 'function' in tool -%}
            {{- tool | tojson -}}
        {%- elif 'function' in tool -%}
            {{- ({'type': 'function', 'function': tool['function']}) | tojson -}}
        {%- else -%}
            {{- ({'type': 'function', 'function': tool}) | tojson -}}
        {%- endif -%}
        {{- '\n' -}}
    {%- endfor -%}
    {{- '</tools>\n\nIf you choose to call a function, use exactly this format:\n' -}}
    {{- '<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>' -}}
{%- endmacro -%}
{%- macro render_tool_calls(tool_calls) -%}
    {%- for tool_call in tool_calls -%}
        {%- if tool_call.function is mapping -%}
            {%- set name = tool_call.function.get('name', '') -%}
            {%- set arguments = tool_call.function.get('arguments') -%}
        {%- else -%}
            {%- set name = tool_call.get('name', '') -%}
            {%- set arguments = tool_call.get('arguments') -%}
        {%- endif -%}
        {{- '<tool_call>\n<function=' ~ name ~ '>\n' -}}
        {%- if arguments is mapping -%}
            {%- for arg_name, arg_value in arguments | items -%}
                {{- '<parameter=' ~ (arg_name if arg_name is string else arg_name | tojson) ~ '>\n' -}}
                {{- arg_value if arg_value is string else arg_value | tojson -}}
                {{- '\n</parameter>\n' -}}
            {%- endfor -%}
        {%- elif arguments is not none and (arguments is not string or (arguments | trim) != '') -%}
            {{- raise_exception('Unexpected argument types. Expected dict.') -}}
        {%- endif -%}
        {{- '</function>\n</tool_call>' -}}
    {%- endfor -%}
{%- endmacro -%}
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- if enable_thinking is not none and enable_thinking is not boolean -%}
    {{- raise_exception('Unexpected enable_thinking ' ~ enable_thinking ~ '. Expected true, false or none.') -}}
{%- endif -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'medium', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, medium, low and off.') -}}
{%- endif -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
    {%- if reasoning_effort == 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}
    {%- endif -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{%- set preserve_thinking = preserve_thinking | default(true) -%}
{%- if preserve_thinking is not none and preserve_thinking is not boolean -%}
    {{- raise_exception('Unexpected preserve_thinking ' ~ preserve_thinking ~ '. Expected true, false or none.') -}}
{%- endif -%}
{%- set preserve_thinking = true if preserve_thinking is none else preserve_thinking -%}
{{- '<|im_start|>system\n' + 'Reasoning effort is set to ' + effort + '.' -}}
{%- if tools -%}
    {{- '\n\n' -}}
    {{- render_tools(tools) -}}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- set order = namespace(messages=[], call_ids=[], pending=[], unresolved=false) -%}
{%- for message in messages + [none] -%}
    {%- if message is none or message.get('role') != 'tool' -%}
        {%- if not order.unresolved -%}
            {%- set order.pending = order.pending | sort(attribute='position') -%}
        {%- endif -%}
        {%- for item in order.pending -%}
            {%- set order.messages = order.messages + [item.message] -%}
        {%- endfor -%}
        {%- set order.pending = [] -%}
        {%- set order.unresolved = false -%}
        {%- if message is not none -%}
            {%- if message.get('role') == 'assistant' -%}
                {%- set order.call_ids = [] -%}
                {%- for call in message.get('tool_calls') or [] -%}
                    {%- if call is mapping and call.get('id') is not none -%}
                        {%- set order.call_ids = order.call_ids + [call.id | string] -%}
                    {%- endif -%}
                {%- endfor -%}
            {%- endif -%}
            {%- set order.messages = order.messages + [message] -%}
        {%- endif -%}
    {%- else -%}
        {%- set content = message.get('content') -%}
        {%- if content is iterable and content is not string and content is not mapping -%}
            {%- for part in content -%}
                {%- if part is not string and (part is not mapping or part.get('type') != 'text') -%}
                    {%- set order.unresolved = true -%}
                {%- endif -%}
            {%- endfor -%}
        {%- elif content is not none and content is not string -%}
            {%- set order.unresolved = true -%}
        {%- endif -%}
        {%- set cid = message.get('tool_call_id') -%}
        {%- set match = namespace(position=none) -%}
        {%- for call_id in order.call_ids -%}
            {%- if cid is not none and call_id == (cid | string) and match.position is none -%}
                {%- set match.position = loop.index0 -%}
            {%- endif -%}
        {%- endfor -%}
        {%- if match.position is none -%}
            {%- set order.unresolved = true -%}
        {%- endif -%}
        {%- set order.pending = order.pending + [{'position': match.position, 'message': message}] -%}
    {%- endif -%}
{%- endfor -%}
{%- set messages = order.messages -%}
{%- set ns = namespace(last_user=-1) -%}
{%- if not preserve_thinking -%}
    {%- for message in messages -%}
        {%- if message.get('role') == 'user' -%}
            {%- set ns.last_user = loop.index0 -%}
        {%- endif -%}
    {%- endfor -%}
{%- endif -%}
{%- for message in messages -%}
    {%- set role = 'system' if message.get('role') == 'developer' else message.get('role') -%}
    {%- if role in ('system', 'user') -%}
        {{- '<|im_start|>' + role + '\n' + render_content(message.get('content')) + '<|im_end|>\n' -}}
    {%- elif role == 'assistant' -%}
        {%- if not preserve_thinking and loop.index0 < ns.last_user -%}
            {%- set reasoning = '' -%}
        {%- elif 'reasoning_content' in message -%}
            {%- set reasoning = render_reasoning(message['reasoning_content']) | trim -%}
        {%- elif 'reasoning' in message -%}
            {%- set reasoning = render_reasoning(message['reasoning']) | trim -%}
        {%- else -%}
            {%- set reasoning = '' -%}
        {%- endif -%}
        {%- set content = render_content(message.get('content')) | trim -%}
        {{- '<|im_start|>assistant\n' -}}
        {{- '<think>' + reasoning + '</think>' + content -}}
        {%- if message.get('tool_calls') -%}
            {{- render_tool_calls(message['tool_calls']) -}}
        {%- endif -%}
        {{- '<|im_end|>\n' -}}
    {%- elif role == 'tool' -%}
        {{- '<|im_start|>tool\n' + render_content(message.get('content')) + '\n<|im_end|>\n' -}}
    {%- else -%}
        {{- raise_exception('Unexpected message role ' ~ message.get('role') ~ '. Supported roles are system, developer, user, assistant and tool.') -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {{- '<think>' -}}
    {%- if effort == 'off' -%}
        {{- '</think>' -}}
    {%- endif -%}
{%- endif -%}"#;

/// Errors returned by tokenizer loading/encoding, chat template rendering, or
/// reasoning/tool configuration.
#[derive(Debug)]
pub enum ChatError {
    Io {
        path: String,
        source: std::io::Error,
    },
    TokenizerFormat(String),
    UnknownToken(String),
    UnknownTokenId(u32),
    Regex(String),
    Template(String),
    InvalidOption(String),
}

impl fmt::Display for ChatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "failed to read {path}: {source}"),
            Self::TokenizerFormat(msg) => write!(f, "tokenizer format error: {msg}"),
            Self::UnknownToken(tok) => write!(f, "token not found in vocabulary: {tok:?}"),
            Self::UnknownTokenId(id) => write!(f, "unknown token id: {id}"),
            Self::Regex(msg) => write!(f, "tokenizer regex error: {msg}"),
            Self::Template(msg) => write!(f, "chat template error: {msg}"),
            Self::InvalidOption(msg) => write!(f, "invalid chat option: {msg}"),
        }
    }
}

impl std::error::Error for ChatError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Reasoning effort (`off`, `low`, `medium`, `high`, `xhigh`)
// ---------------------------------------------------------------------------

/// Qwen4 reasoning effort tiers supported by the chat template.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Off,
    Low,
    Medium,
    High,
    Xhigh,
}

impl ReasoningEffort {
    /// Wire string written into the system prompt (`"off"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
        }
    }

    /// Parse a wire string (case-insensitive) into [`ReasoningEffort`].
    pub fn parse(raw: &str) -> Result<Self, ChatError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Ok(Self::Off),
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::Xhigh),
            other => Err(ChatError::InvalidOption(format!(
                "unsupported reasoning_effort '{other}' (expected off, low, medium, high, or xhigh)"
            ))),
        }
    }

    /// Whether generation opens with an active `<think>` block (`effort != off`).
    pub const fn opens_thinking(self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// Resolve `(enable_thinking, reasoning_effort)` using the exact Qwen4 template
/// conflict rules.
pub fn resolve_reasoning_effort(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<ReasoningEffort>,
) -> Result<ReasoningEffort, ChatError> {
    match (enable_thinking, reasoning_effort) {
        (None, None) => Ok(ReasoningEffort::High),
        (None, Some(effort)) => Ok(effort),
        (Some(true), Some(ReasoningEffort::Off)) => Err(ChatError::InvalidOption(
            "conflicting thinking settings: enable_thinking=true with reasoning_effort=off"
                .to_owned(),
        )),
        (Some(true), Some(effort)) => Ok(effort),
        (Some(true), None) => Ok(ReasoningEffort::High),
        (
            Some(false),
            Some(
                effort @ (ReasoningEffort::Low
                | ReasoningEffort::Medium
                | ReasoningEffort::High
                | ReasoningEffort::Xhigh),
            ),
        ) => Err(ChatError::InvalidOption(format!(
            "conflicting thinking settings: enable_thinking=false with reasoning_effort={}",
            effort.as_str()
        ))),
        (Some(false), None | Some(ReasoningEffort::Off)) => Ok(ReasoningEffort::Off),
    }
}

// ---------------------------------------------------------------------------
// Tokenizer supporting `tokenizer.json`, `tokenizer-compat/tokenizer.json`,
// and `tiktoken.model`
// ---------------------------------------------------------------------------

/// Backing tokenizer encoding format discovered in a checkpoint directory or GGUF header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    /// Byte-level BPE loaded from `tokenizer.json` or `tokenizer-compat/tokenizer.json`.
    TokenizerJson,
    /// Raw byte-piece rank table loaded from `tiktoken.model`.
    Tiktoken,
    /// Native GGUF `tokenizer.ggml.*` byte-level BPE (`qwen4` / `qwen35`).
    Gguf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NormalizerKind {
    Nfc,
    None,
}

enum TokenizerBackend {
    ByteLevelBpe {
        vocab: HashMap<String, u32>,
        pieces: Vec<Option<Box<str>>>,
        ranks: HashMap<(String, String), u32>,
        byte_to_char: Box<[char; 256]>,
        char_to_byte: HashMap<char, u8>,
        normalizer: NormalizerKind,
        ignore_merges: bool,
    },
    Tiktoken {
        encoder: HashMap<Vec<u8>, u32>,
        decoder: Vec<Option<Vec<u8>>>,
    },
    Gguf(Box<GgufTokenizer>),
}

/// Qwen4 tokenizer supporting Hugging Face `tokenizer.json` (root or
/// `tokenizer-compat/tokenizer.json`), raw `tiktoken.model` checkpoints, and
/// embedded GGUF `tokenizer.ggml.*` vocabularies (`qwen4` / `qwen35`).
pub struct Qwen4Tokenizer {
    kind: TokenizerKind,
    backend: TokenizerBackend,
    split: Option<Regex>,
    special_to_id: HashMap<String, u32>,
    id_to_special: HashMap<u32, String>,
    special_scan: Vec<(String, u32)>,
    special_starts: [bool; 256],
}

impl fmt::Debug for Qwen4Tokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen4Tokenizer")
            .field("kind", &self.kind)
            .field("vocab_size", &self.vocab_size())
            .field("special_tokens", &self.special_to_id.len())
            .finish()
    }
}

impl Qwen4Tokenizer {
    /// Open a Qwen4 tokenizer from a checkpoint directory.
    ///
    /// Resolution order:
    /// 1. `<dir>/tokenizer.json`
    /// 2. `<dir>/tokenizer-compat/tokenizer.json`
    /// 3. `<dir>/tiktoken.model` (augmenting special tokens from
    ///    `tokenizer_config.json` and `added_tokens.json` when present)
    pub fn open_dir(dir: &Path) -> Result<Self, ChatError> {
        let root_json = dir.join("tokenizer.json");
        if root_json.is_file() {
            let raw = fs::read_to_string(&root_json).map_err(|source| ChatError::Io {
                path: root_json.display().to_string(),
                source,
            })?;
            return Self::from_tokenizer_json(&raw);
        }

        let compat_json = dir.join("tokenizer-compat").join("tokenizer.json");
        if compat_json.is_file() {
            let raw = fs::read_to_string(&compat_json).map_err(|source| ChatError::Io {
                path: compat_json.display().to_string(),
                source,
            })?;
            return Self::from_tokenizer_json(&raw);
        }

        let tiktoken_path = dir.join("tiktoken.model");
        if tiktoken_path.is_file() {
            let raw = fs::read_to_string(&tiktoken_path).map_err(|source| ChatError::Io {
                path: tiktoken_path.display().to_string(),
                source,
            })?;
            let meta = load_tiktoken_metadata_from_dir(dir)?;
            return Self::from_tiktoken_str_with_pattern(
                &raw,
                &meta.special_tokens,
                meta.split_pattern
                    .as_deref()
                    .unwrap_or(DEFAULT_QWEN_SPLIT_PATTERN),
            );
        }

        Err(ChatError::TokenizerFormat(format!(
            "no tokenizer.json, tokenizer-compat/tokenizer.json, or tiktoken.model found in {}",
            dir.display()
        )))
    }

    /// Parse a Hugging Face byte-level BPE `tokenizer.json` document.
    pub fn from_tokenizer_json(document: &str) -> Result<Self, ChatError> {
        #[derive(Deserialize)]
        struct Doc {
            model: ModelSection,
            #[serde(default)]
            added_tokens: Vec<AddedTokenEntry>,
            #[serde(default)]
            normalizer: Option<NormalizerSection>,
            #[serde(default)]
            pre_tokenizer: Option<JsonValue>,
        }
        #[derive(Deserialize)]
        struct ModelSection {
            #[serde(rename = "type")]
            kind: String,
            vocab: HashMap<String, u32>,
            merges: Vec<JsonValue>,
            #[serde(default)]
            ignore_merges: bool,
        }
        #[derive(Deserialize)]
        struct AddedTokenEntry {
            id: u32,
            content: String,
        }
        #[derive(Deserialize)]
        struct NormalizerSection {
            #[serde(rename = "type")]
            kind: String,
        }

        let parsed: Doc = serde_json::from_str(document)
            .map_err(|err| ChatError::TokenizerFormat(format!("invalid tokenizer.json: {err}")))?;
        if parsed.model.kind != "BPE" {
            return Err(ChatError::TokenizerFormat(format!(
                "unsupported tokenizer model type '{}', expected 'BPE'",
                parsed.model.kind
            )));
        }

        let normalizer = match parsed.normalizer.as_ref().map(|n| n.kind.as_str()) {
            Some("NFC") => NormalizerKind::Nfc,
            Some("None") | None => NormalizerKind::None,
            Some(other) => {
                return Err(ChatError::TokenizerFormat(format!(
                    "unsupported normalizer '{other}'"
                )));
            }
        };

        let pattern = extract_split_pattern(parsed.pre_tokenizer.as_ref())
            .unwrap_or_else(|| DEFAULT_QWEN_SPLIT_PATTERN.to_owned());
        let split = Regex::new(&pattern).map_err(|err| {
            ChatError::Regex(format!("failed to compile pre-tokenizer regex: {err}"))
        })?;

        let mut ranks = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, entry) in parsed.model.merges.into_iter().enumerate() {
            let (left, right) = match entry {
                JsonValue::String(s) => {
                    let Some((a, b)) = s.split_once(' ') else {
                        return Err(ChatError::TokenizerFormat(format!(
                            "malformed BPE merge string {s:?}"
                        )));
                    };
                    (a.to_owned(), b.to_owned())
                }
                JsonValue::Array(arr) if arr.len() == 2 => {
                    let a = arr[0].as_str().ok_or_else(|| {
                        ChatError::TokenizerFormat("non-string merge entry".to_owned())
                    })?;
                    let b = arr[1].as_str().ok_or_else(|| {
                        ChatError::TokenizerFormat("non-string merge entry".to_owned())
                    })?;
                    (a.to_owned(), b.to_owned())
                }
                _ => {
                    return Err(ChatError::TokenizerFormat(
                        "unexpected BPE merge entry shape".to_owned(),
                    ));
                }
            };
            ranks.insert((left, right), rank as u32);
        }

        let mut special_to_id = HashMap::with_capacity(parsed.added_tokens.len());
        let mut id_to_special = HashMap::with_capacity(parsed.added_tokens.len());
        for tok in parsed.added_tokens {
            special_to_id.insert(tok.content.clone(), tok.id);
            id_to_special.insert(tok.id, tok.content);
        }

        let pieces = build_pieces_table(&parsed.model.vocab, &special_to_id);
        let (byte_to_char, char_to_byte) = build_byte_level_tables();
        let (special_scan, special_starts) = build_special_scan(&special_to_id);

        Ok(Self {
            kind: TokenizerKind::TokenizerJson,
            backend: TokenizerBackend::ByteLevelBpe {
                vocab: parsed.model.vocab,
                pieces,
                ranks,
                byte_to_char,
                char_to_byte,
                normalizer,
                ignore_merges: parsed.model.ignore_merges,
            },
            split: Some(split),
            special_to_id,
            id_to_special,
            special_scan,
            special_starts,
        })
    }

    /// Construct a Qwen4 tokenizer directly from a primary [`GgufFile`] (`tokenizer.ggml.*`).
    pub fn from_gguf_file(file: &GgufFile) -> Result<Self, ChatError> {
        let inner = GgufTokenizer::from_gguf(file)
            .map_err(|err| ChatError::TokenizerFormat(err.to_string()))?;
        Ok(Self {
            kind: TokenizerKind::Gguf,
            backend: TokenizerBackend::Gguf(Box::new(inner)),
            split: None,
            special_to_id: HashMap::new(),
            id_to_special: HashMap::new(),
            special_scan: Vec::new(),
            special_starts: [false; 256],
        })
    }

    /// Construct a Qwen4 tokenizer from the primary shard of a [`GgufShardSet`].
    pub fn from_gguf_shard_set(shards: &GgufShardSet) -> Result<Self, ChatError> {
        Self::from_gguf_file(shards.primary())
    }

    /// Parse a `tiktoken.model` rank file (`<base64_bytes> <rank>` per line)
    /// together with explicit special tokens `(literal, id)`.
    pub fn from_tiktoken_str(
        document: &str,
        special_tokens: &[(String, u32)],
    ) -> Result<Self, ChatError> {
        Self::from_tiktoken_str_with_pattern(document, special_tokens, DEFAULT_QWEN_SPLIT_PATTERN)
    }

    fn from_tiktoken_str_with_pattern(
        document: &str,
        special_tokens: &[(String, u32)],
        split_pattern: &str,
    ) -> Result<Self, ChatError> {
        let mut encoder = HashMap::new();
        let mut max_id = 0usize;

        for (line_no, raw_line) in document.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let b64 = parts.next().ok_or_else(|| {
                ChatError::TokenizerFormat(format!("tiktoken line {} missing token", line_no + 1))
            })?;
            let rank_str = parts.next().ok_or_else(|| {
                ChatError::TokenizerFormat(format!("tiktoken line {} missing rank", line_no + 1))
            })?;
            if parts.next().is_some() {
                return Err(ChatError::TokenizerFormat(format!(
                    "tiktoken line {} has trailing fields",
                    line_no + 1
                )));
            }
            let bytes = decode_base64(b64).map_err(|msg| {
                ChatError::TokenizerFormat(format!(
                    "tiktoken line {} invalid base64: {msg}",
                    line_no + 1
                ))
            })?;
            let rank: u32 = rank_str.parse().map_err(|err| {
                ChatError::TokenizerFormat(format!(
                    "tiktoken line {} invalid rank '{rank_str}': {err}",
                    line_no + 1
                ))
            })?;
            max_id = max_id.max(rank as usize);
            encoder.insert(bytes, rank);
        }

        if encoder.is_empty() {
            return Err(ChatError::TokenizerFormat(
                "tiktoken.model contains no BPE ranks".to_owned(),
            ));
        }

        let bound = encoder.len().saturating_mul(4).saturating_add(4096);
        let table_len = (max_id + 1).min(bound);
        let mut decoder = vec![None; table_len];
        for (bytes, &id) in &encoder {
            let slot = id as usize;
            if slot < decoder.len() {
                decoder[slot] = Some(bytes.clone());
            }
        }

        let mut special_to_id = HashMap::with_capacity(special_tokens.len());
        let mut id_to_special = HashMap::with_capacity(special_tokens.len());
        for (lit, id) in special_tokens {
            special_to_id.insert(lit.clone(), *id);
            id_to_special.insert(*id, lit.clone());
        }

        let split = Regex::new(split_pattern).map_err(|err| {
            ChatError::Regex(format!("failed to compile tiktoken split regex: {err}"))
        })?;
        let (special_scan, special_starts) = build_special_scan(&special_to_id);

        Ok(Self {
            kind: TokenizerKind::Tiktoken,
            backend: TokenizerBackend::Tiktoken { encoder, decoder },
            split: Some(split),
            special_to_id,
            id_to_special,
            special_scan,
            special_starts,
        })
    }

    /// Backing tokenizer kind (`TokenizerJson`, `Tiktoken`, or `Gguf`).
    pub const fn kind(&self) -> TokenizerKind {
        self.kind
    }

    /// Total number of base + special entries.
    pub fn vocab_size(&self) -> usize {
        match &self.backend {
            TokenizerBackend::ByteLevelBpe { vocab, .. } => vocab.len() + self.special_to_id.len(),
            TokenizerBackend::Tiktoken { encoder, .. } => encoder.len() + self.special_to_id.len(),
            TokenizerBackend::Gguf(tok) => tok.vocab_size(),
        }
    }

    /// Look up the token ID for a special token or exact byte/vocab piece.
    pub fn id_of(&self, token: &str) -> Option<u32> {
        if let Some(&id) = self.special_to_id.get(token) {
            return Some(id);
        }
        match &self.backend {
            TokenizerBackend::ByteLevelBpe { vocab, .. } => vocab.get(token).copied(),
            TokenizerBackend::Tiktoken { encoder, .. } => encoder.get(token.as_bytes()).copied(),
            TokenizerBackend::Gguf(tok) => tok.token_id(token),
        }
    }

    /// Encode text recognizing special/added tokens (longest match first).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, ChatError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        if let TokenizerBackend::Gguf(tok) = &self.backend {
            return tok
                .encode_with_options(
                    text,
                    GgufEncodeOptions {
                        add_bos: false,
                        add_eos: false,
                        parse_special: true,
                    },
                )
                .map_err(|err| ChatError::TokenizerFormat(err.to_string()));
        }
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut cursor = 0usize;
        let mut plain_start = 0usize;

        while cursor < bytes.len() {
            if self.special_starts[usize::from(bytes[cursor])] {
                let tail = &text[cursor..];
                if let Some((lit, id)) = self
                    .special_scan
                    .iter()
                    .find(|(lit, _)| tail.starts_with(lit.as_str()))
                {
                    if cursor > plain_start {
                        self.encode_ordinary_into(&text[plain_start..cursor], &mut out)?;
                    }
                    out.push(*id);
                    cursor += lit.len();
                    plain_start = cursor;
                    continue;
                }
            }
            let ch_len = text[cursor..].chars().next().map_or(1, char::len_utf8);
            cursor += ch_len;
        }
        if plain_start < bytes.len() {
            self.encode_ordinary_into(&text[plain_start..], &mut out)?;
        }
        Ok(out)
    }

    /// Encode ordinary text WITHOUT matching special tokens (anti-injection mode
    /// for untrusted user/tool message text).
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>, ChatError> {
        if let TokenizerBackend::Gguf(tok) = &self.backend {
            return tok
                .encode_with_options(
                    text,
                    GgufEncodeOptions {
                        add_bos: false,
                        add_eos: false,
                        parse_special: false,
                    },
                )
                .map_err(|err| ChatError::TokenizerFormat(err.to_string()));
        }
        let mut out = Vec::new();
        self.encode_ordinary_into(text, &mut out)?;
        Ok(out)
    }

    fn encode_ordinary_into(&self, text: &str, out: &mut Vec<u32>) -> Result<(), ChatError> {
        if text.is_empty() {
            return Ok(());
        }
        if let TokenizerBackend::Gguf(tok) = &self.backend {
            let ids = tok
                .encode_with_options(
                    text,
                    GgufEncodeOptions {
                        add_bos: false,
                        add_eos: false,
                        parse_special: false,
                    },
                )
                .map_err(|err| ChatError::TokenizerFormat(err.to_string()))?;
            out.extend_from_slice(&ids);
            return Ok(());
        }
        let Some(split) = self.split.as_ref() else {
            return Err(ChatError::TokenizerFormat(
                "internal error: missing split regex for non-GGUF tokenizer".to_owned(),
            ));
        };
        match &self.backend {
            TokenizerBackend::ByteLevelBpe {
                vocab,
                ranks,
                byte_to_char,
                normalizer,
                ignore_merges,
                ..
            } => {
                let normalized: std::borrow::Cow<'_, str> = match normalizer {
                    NormalizerKind::Nfc => std::borrow::Cow::Owned(text.nfc().collect()),
                    NormalizerKind::None => std::borrow::Cow::Borrowed(text),
                };
                let mut piece_buf = String::new();
                for piece in split.find_iter(normalized.as_ref()) {
                    let piece = piece
                        .map_err(|err| ChatError::Regex(format!("regex split failed: {err}")))?;
                    let raw = piece.as_str().as_bytes();
                    if *ignore_merges {
                        piece_buf.clear();
                        piece_buf.extend(raw.iter().map(|&b| byte_to_char[usize::from(b)]));
                        if let Some(&id) = vocab.get(&piece_buf) {
                            out.push(id);
                            continue;
                        }
                    }
                    let mut word: Vec<String> = raw
                        .iter()
                        .map(|&b| byte_to_char[usize::from(b)].to_string())
                        .collect();
                    bpe_merge_strings(&mut word, ranks);
                    for sym in word {
                        let id = vocab
                            .get(&sym)
                            .copied()
                            .ok_or(ChatError::UnknownToken(sym))?;
                        out.push(id);
                    }
                }
            }
            TokenizerBackend::Tiktoken { encoder, .. } => {
                for piece in split.find_iter(text) {
                    let piece = piece
                        .map_err(|err| ChatError::Regex(format!("regex split failed: {err}")))?;
                    let raw = piece.as_str().as_bytes();
                    if let Some(&id) = encoder.get(raw) {
                        out.push(id);
                        continue;
                    }
                    bpe_encode_tiktoken_bytes(raw, encoder, out)?;
                }
            }
            TokenizerBackend::Gguf(_) => unreachable!("handled above"),
        }
        Ok(())
    }

    /// Decode token IDs back to raw bytes.
    pub fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, ChatError> {
        let mut out = Vec::new();
        match &self.backend {
            TokenizerBackend::ByteLevelBpe {
                pieces,
                char_to_byte,
                ..
            } => {
                for &id in tokens {
                    if let Some(special) = self.id_to_special.get(&id) {
                        out.extend_from_slice(special.as_bytes());
                        continue;
                    }
                    let piece = pieces
                        .get(id as usize)
                        .and_then(|p| p.as_deref())
                        .ok_or(ChatError::UnknownTokenId(id))?;
                    for ch in piece.chars() {
                        if let Some(&b) = char_to_byte.get(&ch) {
                            out.push(b);
                        } else {
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
            }
            TokenizerBackend::Tiktoken { encoder, decoder } => {
                for &id in tokens {
                    if let Some(special) = self.id_to_special.get(&id) {
                        out.extend_from_slice(special.as_bytes());
                        continue;
                    }
                    if let Some(Some(bytes)) = decoder.get(id as usize) {
                        out.extend_from_slice(bytes);
                        continue;
                    }
                    if let Some((bytes, _)) = encoder.iter().find(|(_, &rank)| rank == id) {
                        out.extend_from_slice(bytes);
                        continue;
                    }
                    return Err(ChatError::UnknownTokenId(id));
                }
            }
            TokenizerBackend::Gguf(tok) => {
                return tok.decode_bytes(tokens, true).map_err(|err| match err {
                    blocks::gguf_tokenizer::GgufTokenizerError::UnknownTokenId(id) => {
                        ChatError::UnknownTokenId(id)
                    }
                    other => ChatError::TokenizerFormat(other.to_string()),
                });
            }
        }
        Ok(out)
    }

    /// Decode token IDs to a UTF-8 string (replacing invalid incomplete UTF-8
    /// byte sequences lossily).
    pub fn decode(&self, tokens: &[u32]) -> Result<String, ChatError> {
        let bytes = self.decode_bytes(tokens)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

struct TiktokenMetadata {
    special_tokens: Vec<(String, u32)>,
    split_pattern: Option<String>,
}

fn load_tiktoken_metadata_from_dir(dir: &Path) -> Result<TiktokenMetadata, ChatError> {
    let mut map: BTreeMap<u32, String> = BTreeMap::new();
    let mut split_pattern: Option<String> = None;

    let added_path = dir.join("added_tokens.json");
    if added_path.is_file() {
        let raw = fs::read_to_string(&added_path).map_err(|source| ChatError::Io {
            path: added_path.display().to_string(),
            source,
        })?;
        let parsed: HashMap<String, u32> = serde_json::from_str(&raw).map_err(|err| {
            ChatError::TokenizerFormat(format!("invalid added_tokens.json: {err}"))
        })?;
        for (tok, id) in parsed {
            map.insert(id, tok);
        }
    }

    let cfg_path = dir.join("tokenizer_config.json");
    if cfg_path.is_file() {
        let raw = fs::read_to_string(&cfg_path).map_err(|source| ChatError::Io {
            path: cfg_path.display().to_string(),
            source,
        })?;
        let value: JsonValue = serde_json::from_str(&raw).map_err(|err| {
            ChatError::TokenizerFormat(format!("invalid tokenizer_config.json: {err}"))
        })?;
        if let Some(decoder) = value
            .get("added_tokens_decoder")
            .and_then(JsonValue::as_object)
        {
            for (id_str, entry) in decoder {
                if let (Ok(id), Some(content)) = (
                    id_str.parse::<u32>(),
                    entry.get("content").and_then(JsonValue::as_str),
                ) {
                    map.insert(id, content.to_owned());
                }
            }
        }
        if let Some(raw_pattern) = value.get("pretokenize_regex") {
            match raw_pattern {
                JsonValue::Null => {}
                JsonValue::String(pat) => {
                    if pat.is_empty() {
                        return Err(ChatError::TokenizerFormat(
                            "tokenizer_config.json pretokenize_regex must not be empty".to_owned(),
                        ));
                    }
                    split_pattern = Some(pat.clone());
                }
                _ => {
                    return Err(ChatError::TokenizerFormat(
                        "tokenizer_config.json pretokenize_regex must be a string".to_owned(),
                    ));
                }
            }
        }
    }

    Ok(TiktokenMetadata {
        special_tokens: map.into_iter().map(|(id, tok)| (tok, id)).collect(),
        split_pattern,
    })
}

fn extract_split_pattern(pre_tokenizer: Option<&JsonValue>) -> Option<String> {
    let node = pre_tokenizer?;
    match node.get("type").and_then(JsonValue::as_str) {
        Some("Split") => node
            .get("pattern")
            .and_then(|p| p.get("Regex"))
            .and_then(JsonValue::as_str)
            .map(str::to_owned),
        Some("Sequence") => node
            .get("pretokenizers")
            .and_then(JsonValue::as_array)?
            .iter()
            .find_map(|item| extract_split_pattern(Some(item))),
        _ => None,
    }
}

fn build_pieces_table(
    vocab: &HashMap<String, u32>,
    specials: &HashMap<String, u32>,
) -> Vec<Option<Box<str>>> {
    let bound = vocab
        .len()
        .saturating_add(specials.len())
        .saturating_mul(4)
        .saturating_add(1024);
    let mut pieces: Vec<Option<Box<str>>> = Vec::new();
    for (piece, &id) in vocab {
        let slot = id as usize;
        if slot >= bound {
            continue;
        }
        if slot >= pieces.len() {
            pieces.resize(slot + 1, None);
        }
        pieces[slot] = Some(piece.as_str().into());
    }
    for (piece, &id) in specials {
        let slot = id as usize;
        if slot >= bound {
            continue;
        }
        if slot >= pieces.len() {
            pieces.resize(slot + 1, None);
        }
        if pieces[slot].is_none() {
            pieces[slot] = Some(piece.as_str().into());
        }
    }
    pieces
}

fn build_byte_level_tables() -> (Box<[char; 256]>, HashMap<char, u8>) {
    let mut is_direct = [false; 256];
    for slot in &mut is_direct[33..=126] {
        *slot = true;
    }
    for slot in &mut is_direct[161..=172] {
        *slot = true;
    }
    for slot in &mut is_direct[174..=255] {
        *slot = true;
    }
    let mut byte_to_char = Box::new(['\0'; 256]);
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for b in 0usize..256 {
        let ch = if is_direct[b] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        byte_to_char[b] = ch;
        char_to_byte.insert(ch, b as u8);
    }
    (byte_to_char, char_to_byte)
}

fn build_special_scan(specials: &HashMap<String, u32>) -> (Vec<(String, u32)>, [bool; 256]) {
    let mut scan: Vec<(String, u32)> = specials
        .iter()
        .filter(|(k, _)| !k.is_empty())
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    scan.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
    let mut starts = [false; 256];
    for (lit, _) in &scan {
        if let Some(&b) = lit.as_bytes().first() {
            starts[usize::from(b)] = true;
        }
    }
    (scan, starts)
}

fn bpe_merge_strings(word: &mut Vec<String>, ranks: &HashMap<(String, String), u32>) {
    while word.len() >= 2 {
        let mut best_rank = u32::MAX;
        let mut best_pair: Option<(String, String)> = None;
        for i in 0..word.len() - 1 {
            let key = (word[i].clone(), word[i + 1].clone());
            if let Some(&rank) = ranks.get(&key) {
                if rank < best_rank {
                    best_rank = rank;
                    best_pair = Some(key);
                }
            }
        }
        let Some((first, second)) = best_pair else {
            break;
        };
        let mut next = Vec::with_capacity(word.len());
        let mut i = 0;
        while i < word.len() {
            if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                let mut merged = String::with_capacity(first.len() + second.len());
                merged.push_str(&first);
                merged.push_str(&second);
                next.push(merged);
                i += 2;
            } else {
                next.push(word[i].clone());
                i += 1;
            }
        }
        *word = next;
    }
}

fn bpe_encode_tiktoken_bytes(
    piece: &[u8],
    encoder: &HashMap<Vec<u8>, u32>,
    out: &mut Vec<u32>,
) -> Result<(), ChatError> {
    if piece.is_empty() {
        return Ok(());
    }
    // `parts[i]` stores the starting byte offset in `piece` of the i-th sub-piece;
    // the final sentinel entry is `piece.len()`.
    let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
    for i in 0..piece.len() {
        let rank = if i + 1 < piece.len() {
            encoder.get(&piece[i..i + 2]).copied().unwrap_or(u32::MAX)
        } else {
            u32::MAX
        };
        parts.push((i, rank));
    }
    parts.push((piece.len(), u32::MAX));

    loop {
        let mut min_rank = u32::MAX;
        let mut min_idx = usize::MAX;
        for (i, &(_, rank)) in parts.iter().enumerate().take(parts.len().saturating_sub(2)) {
            if rank < min_rank {
                min_rank = rank;
                min_idx = i;
            }
        }
        if min_rank == u32::MAX {
            break;
        }
        // Merge `min_idx` with `min_idx + 1` by removing boundary `min_idx + 1`.
        parts.remove(min_idx + 1);
        let recompute_rank = |idx: usize, parts: &[(usize, u32)]| -> u32 {
            if idx + 2 < parts.len() {
                let start = parts[idx].0;
                let end = parts[idx + 2].0;
                encoder.get(&piece[start..end]).copied().unwrap_or(u32::MAX)
            } else {
                u32::MAX
            }
        };
        parts[min_idx].1 = recompute_rank(min_idx, &parts);
        if min_idx > 0 {
            parts[min_idx - 1].1 = recompute_rank(min_idx - 1, &parts);
        }
    }

    for i in 0..parts.len() - 1 {
        let slice = &piece[parts[i].0..parts[i + 1].0];
        let id = encoder
            .get(slice)
            .copied()
            .ok_or_else(|| ChatError::UnknownToken(String::from_utf8_lossy(slice).into_owned()))?;
        out.push(id);
    }
    Ok(())
}

/// Minimal strict RFC-4648 base64 decoder for `tiktoken.model` files.
fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("length {} is not a multiple of 4", bytes.len()));
    }
    let decode_val = |b: u8| -> Result<u8, String> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("unexpected byte 0x{b:02X}")),
        }
    };

    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for (chunk_idx, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let is_last = (chunk_idx + 1) * 4 == bytes.len();
        let a = decode_val(chunk[0])?;
        let b = decode_val(chunk[1])?;
        if chunk[2] == b'=' {
            if !is_last || chunk[3] != b'=' {
                return Err("misplaced '=' padding".to_owned());
            }
            out.push((a << 2) | (b >> 4));
        } else if chunk[3] == b'=' {
            if !is_last {
                return Err("misplaced '=' padding".to_owned());
            }
            let c = decode_val(chunk[2])?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
        } else {
            let c = decode_val(chunk[2])?;
            let d = decode_val(chunk[3])?;
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
            out.push((c << 6) | d);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Chat template (`Qwen4ChatTemplate`)
// ---------------------------------------------------------------------------

/// Message role in a Qwen4 conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChatRole {
    System,
    Developer,
    User,
    Assistant,
    Tool,
}

impl ChatRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Developer => "developer",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

/// One multimodal or text part in a structured message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ContentPart {
    Text { text: String },
    Image,
    Video,
    Audio,
}

/// Message content: either plain text or a list of multimodal parts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ChatContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

/// One structured tool call attached to an assistant turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatToolCall {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub name: String,
    pub arguments: JsonValue,
}

/// One message in a Qwen4 chat history.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub content: ChatContent,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ChatToolCall>,
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn text(role: ChatRole, text: impl Into<String>) -> Self {
        Self {
            role,
            content: ChatContent::Text(text.into()),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn with_parts(role: ChatRole, parts: Vec<ContentPart>) -> Self {
        Self {
            role,
            content: ChatContent::Parts(parts),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn assistant_with_reasoning(
        content: impl Into<String>,
        reasoning: impl Into<String>,
    ) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: ChatContent::Text(content.into()),
            reasoning_content: Some(reasoning.into()),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn assistant_tool_calls(
        content: impl Into<String>,
        reasoning: Option<String>,
        tool_calls: Vec<ChatToolCall>,
    ) -> Self {
        Self {
            role: ChatRole::Assistant,
            content: ChatContent::Text(content.into()),
            reasoning_content: reasoning,
            tool_calls,
            tool_call_id: None,
        }
    }

    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::Tool,
            content: ChatContent::Text(content.into()),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
        }
    }

    fn to_template_json(&self) -> JsonValue {
        let mut obj = JsonMap::new();
        obj.insert(
            "role".to_owned(),
            JsonValue::String(self.role.as_str().to_owned()),
        );
        obj.insert(
            "content".to_owned(),
            serde_json::to_value(&self.content).unwrap_or(JsonValue::Null),
        );
        if let Some(reasoning) = &self.reasoning_content {
            obj.insert(
                "reasoning_content".to_owned(),
                JsonValue::String(reasoning.clone()),
            );
        }
        if !self.tool_calls.is_empty() {
            let calls: Vec<JsonValue> = self
                .tool_calls
                .iter()
                .map(|c| {
                    let mut m = JsonMap::new();
                    if let Some(id) = &c.id {
                        m.insert("id".to_owned(), JsonValue::String(id.clone()));
                    }
                    let mut func = JsonMap::new();
                    func.insert("name".to_owned(), JsonValue::String(c.name.clone()));
                    func.insert("arguments".to_owned(), c.arguments.clone());
                    m.insert("function".to_owned(), JsonValue::Object(func));
                    JsonValue::Object(m)
                })
                .collect();
            obj.insert("tool_calls".to_owned(), JsonValue::Array(calls));
        }
        if let Some(cid) = &self.tool_call_id {
            obj.insert("tool_call_id".to_owned(), JsonValue::String(cid.clone()));
        }
        JsonValue::Object(obj)
    }
}

/// Options controlling [`Qwen4ChatTemplate::render`].
#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub preserve_thinking: bool,
    pub tools: Vec<JsonValue>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
            tools: Vec::new(),
        }
    }
}

/// Compiled Qwen4 Jinja chat template renderer.
pub struct Qwen4ChatTemplate {
    source: String,
    supports_medium_effort: bool,
}

impl fmt::Debug for Qwen4ChatTemplate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Qwen4ChatTemplate")
            .field("source_bytes", &self.source.len())
            .field("supports_medium_effort", &self.supports_medium_effort)
            .finish()
    }
}

impl Qwen4ChatTemplate {
    /// Construct the built-in Qwen4 chat template.
    pub fn default_template() -> Self {
        Self {
            source: DEFAULT_QWEN4_CHAT_TEMPLATE.to_owned(),
            supports_medium_effort: true,
        }
    }

    /// Returns `true` when this template accepts `reasoning_effort = "medium"`
    /// (5-tier Qwen3.8-Flash-Next templates); `false` for legacy 4-tier
    /// `Qwen4-35B-A3B` templates (`xhigh`/`high`/`low`/`off`).
    pub const fn supports_medium_effort(&self) -> bool {
        self.supports_medium_effort
    }

    /// Parse a custom Jinja chat template source, stripping non-standard
    /// training-only `{% generation %}` / `{% endgeneration %}` block markers.
    pub fn from_source(source: &str) -> Result<Self, ChatError> {
        let cleaned = strip_generation_tags(source);
        let env = build_jinja_env(&cleaned)?;
        let tmpl = env
            .get_template("chat")
            .map_err(|err| ChatError::Template(err.to_string()))?;

        // Probe `'medium'` support once so 4-tier SafeTensors `Qwen4-35B-A3B`
        // templates fall back cleanly to `'high'` instead of raising at render time.
        let probe_msg = ChatMessage::text(ChatRole::User, "hi").to_template_json();
        let mut probe_ctx = JsonMap::new();
        probe_ctx.insert("messages".to_owned(), JsonValue::Array(vec![probe_msg]));
        probe_ctx.insert("add_generation_prompt".to_owned(), JsonValue::Bool(true));
        probe_ctx.insert("enable_thinking".to_owned(), JsonValue::Bool(true));
        probe_ctx.insert(
            "reasoning_effort".to_owned(),
            JsonValue::String(ReasoningEffort::Medium.as_str().to_owned()),
        );
        probe_ctx.insert("preserve_thinking".to_owned(), JsonValue::Bool(true));
        let mut high_ctx = probe_ctx.clone();
        high_ctx.insert(
            "reasoning_effort".to_owned(),
            JsonValue::String(ReasoningEffort::High.as_str().to_owned()),
        );
        let medium_ok = tmpl
            .render(JinjaValue::from_serialize(JsonValue::Object(probe_ctx)))
            .is_ok();
        let high_ok = tmpl
            .render(JinjaValue::from_serialize(JsonValue::Object(high_ctx)))
            .is_ok();
        // Only classify as 4-tier (falling back `medium -> high`) when `'high'`
        // renders cleanly in the same probe context while `'medium'` fails.
        let supports_medium_effort = medium_ok || !high_ok;

        Ok(Self {
            source: cleaned,
            supports_medium_effort,
        })
    }

    /// Load `chat_template.jinja` or `tokenizer_config.json` (`chat_template`)
    /// from `dir`, falling back to [`Self::default_template`].
    pub fn open_dir(dir: &Path) -> Result<Self, ChatError> {
        let jinja_path = dir.join("chat_template.jinja");
        if jinja_path.is_file() {
            let raw = fs::read_to_string(&jinja_path).map_err(|source| ChatError::Io {
                path: jinja_path.display().to_string(),
                source,
            })?;
            return Self::from_source(&raw);
        }

        let cfg_path = dir.join("tokenizer_config.json");
        if cfg_path.is_file() {
            let raw = fs::read_to_string(&cfg_path).map_err(|source| ChatError::Io {
                path: cfg_path.display().to_string(),
                source,
            })?;
            let value: JsonValue = serde_json::from_str(&raw).map_err(|err| {
                ChatError::Template(format!("invalid tokenizer_config.json: {err}"))
            })?;
            if let Some(tpl) = value.get("chat_template").and_then(JsonValue::as_str) {
                return Self::from_source(tpl);
            }
        }

        Ok(Self::default_template())
    }

    /// Load `tokenizer.chat_template` from a GGUF file, falling back to
    /// [`Self::default_template`] when absent or empty.
    pub fn from_gguf_file(file: &GgufFile) -> Result<Self, ChatError> {
        if let Some(tpl) = file.metadata_str("tokenizer.chat_template") {
            if !tpl.trim().is_empty() {
                return Self::from_source(tpl);
            }
        }
        Ok(Self::default_template())
    }

    /// Load `tokenizer.chat_template` from the primary shard of a [`GgufShardSet`],
    /// falling back to [`Self::default_template`] when absent or empty.
    pub fn from_gguf_shard_set(shards: &GgufShardSet) -> Result<Self, ChatError> {
        Self::from_gguf_file(shards.primary())
    }

    /// Render `messages` into a Qwen4 prompt string using `options`.
    pub fn render(
        &self,
        messages: &[ChatMessage],
        options: &RenderOptions,
    ) -> Result<String, ChatError> {
        // Validate thinking / reasoning_effort combination upfront for clear errors.
        let resolved = resolve_reasoning_effort(options.enable_thinking, options.reasoning_effort)?;

        let env = build_jinja_env(&self.source)?;
        let tmpl = env
            .get_template("chat")
            .map_err(|err| ChatError::Template(err.to_string()))?;

        let msg_values: Vec<JsonValue> =
            messages.iter().map(ChatMessage::to_template_json).collect();
        let mut ctx = JsonMap::new();
        ctx.insert("messages".to_owned(), JsonValue::Array(msg_values));
        ctx.insert(
            "add_generation_prompt".to_owned(),
            JsonValue::Bool(options.add_generation_prompt),
        );
        if resolved == ReasoningEffort::Off {
            // Templates using `enable_thinking` (such as Qwen3.8-Flash-Next GGUF)
            // reject `reasoning_effort="off"` and disable thinking via
            // `enable_thinking=false` with `reasoning_effort` omitted, while
            // 4-tier Qwen4-35B-A3B templates resolve `enable_thinking=false`
            // with omitted `reasoning_effort` identically to `effort='off'`.
            ctx.insert("enable_thinking".to_owned(), JsonValue::Bool(false));
        } else {
            if let Some(enable) = options.enable_thinking {
                ctx.insert("enable_thinking".to_owned(), JsonValue::Bool(enable));
            }
            if let Some(effort) = options.reasoning_effort {
                let effective_effort =
                    if effort == ReasoningEffort::Medium && !self.supports_medium_effort {
                        ReasoningEffort::High
                    } else {
                        effort
                    };
                ctx.insert(
                    "reasoning_effort".to_owned(),
                    JsonValue::String(effective_effort.as_str().to_owned()),
                );
            }
        }
        ctx.insert(
            "preserve_thinking".to_owned(),
            JsonValue::Bool(options.preserve_thinking),
        );
        if !options.tools.is_empty() {
            ctx.insert("tools".to_owned(), JsonValue::Array(options.tools.clone()));
        }

        tmpl.render(JinjaValue::from_serialize(JsonValue::Object(ctx)))
            .map_err(|err| ChatError::Template(err.to_string()))
    }
}

fn strip_generation_tags(source: &str) -> String {
    source
        .replace("{%- generation -%}", "")
        .replace("{%- generation %}", "")
        .replace("{% generation -%}", "")
        .replace("{% generation %}", "")
        .replace("{%- endgeneration -%}", "")
        .replace("{%- endgeneration %}", "")
        .replace("{% endgeneration -%}", "")
        .replace("{% endgeneration %}", "")
}

fn build_jinja_env(source: &str) -> Result<Environment<'static>, ChatError> {
    let mut env = Environment::new();
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_filter(
        "tojson",
        |value: JinjaValue, _kwargs: Kwargs| -> Result<String, JinjaError> {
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
    env.add_template_owned("chat".to_owned(), source.to_owned())
        .map_err(|err| ChatError::Template(err.to_string()))?;
    Ok(env)
}

// ---------------------------------------------------------------------------
// Streaming `<think>` + XML `<tool_call>` parser
// ---------------------------------------------------------------------------

/// One parsed Qwen4 XML tool call (`<tool_call><function=NAME>...</function></tool_call>`).
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: JsonValue,
}

/// Incremental output event emitted by [`Qwen4StreamParser`].
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    /// Reasoning text delta inside `<think>...</think>`.
    Reasoning(String),
    /// Visible assistant answer delta outside reasoning and tool tags.
    Content(String),
    /// Complete parsed XML tool call.
    ToolCall(ParsedToolCall),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserMode {
    Thinking,
    Content,
    InToolCall,
}

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

/// Streaming parser for Qwen4 `<think>...</think>` reasoning blocks and
/// `<tool_call><function=...>...</function></tool_call>` XML tool calls.
///
/// Handles arbitrary UTF-8 chunk boundaries (including 1-character chunks).
#[derive(Debug, Clone)]
pub struct Qwen4StreamParser {
    mode: ParserMode,
    pending: String,
    tool_buffer: String,
}

impl Qwen4StreamParser {
    /// Create a new streaming parser.
    ///
    /// Pass `starts_in_thinking = true` when the prompt ended with an open
    /// `<think>` tag (`ReasoningEffort::{Low, Medium, High, Xhigh}`), or `false` when
    /// thinking was disabled (`ReasoningEffort::Off`).
    pub fn new(starts_in_thinking: bool) -> Self {
        Self {
            mode: if starts_in_thinking {
                ParserMode::Thinking
            } else {
                ParserMode::Content
            },
            pending: String::new(),
            tool_buffer: String::new(),
        }
    }

    /// Push a newly decoded text chunk and return all ready [`StreamEvent`]s.
    pub fn push(&mut self, chunk: &str) -> Vec<StreamEvent> {
        if chunk.is_empty() {
            return Vec::new();
        }
        self.pending.push_str(chunk);
        let mut events = Vec::new();
        self.drain(&mut events, false);
        events
    }

    /// Flush any buffered tail at end-of-stream (`<|im_end|>` / EOS).
    pub fn finish(&mut self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        self.drain(&mut events, true);
        events
    }

    fn drain(&mut self, events: &mut Vec<StreamEvent>, eof: bool) {
        loop {
            match self.mode {
                ParserMode::Thinking => {
                    if let Some(idx) = self.pending.find(THINK_CLOSE) {
                        if idx > 0 {
                            push_reasoning(events, &self.pending[..idx]);
                        }
                        self.pending.drain(..idx + THINK_CLOSE.len());
                        self.mode = ParserMode::Content;
                        continue;
                    }
                    if eof {
                        if !self.pending.is_empty() {
                            let rest = std::mem::take(&mut self.pending);
                            push_reasoning(events, &rest);
                        }
                        break;
                    }
                    let keep = longest_tag_suffix(&self.pending, &[THINK_CLOSE]);
                    let emit_len = self.pending.len() - keep;
                    if emit_len > 0 {
                        let emit = self.pending[..emit_len].to_owned();
                        self.pending.drain(..emit_len);
                        push_reasoning(events, &emit);
                    }
                    break;
                }
                ParserMode::Content => {
                    let think_pos = self.pending.find(THINK_OPEN);
                    let tool_pos = self.pending.find(TOOL_OPEN);
                    match (think_pos, tool_pos) {
                        (Some(ti), Some(ci)) if ti < ci => {
                            if ti > 0 {
                                push_content(events, &self.pending[..ti]);
                            }
                            self.pending.drain(..ti + THINK_OPEN.len());
                            self.mode = ParserMode::Thinking;
                            continue;
                        }
                        (_, Some(ci)) => {
                            if ci > 0 {
                                push_content(events, &self.pending[..ci]);
                            }
                            self.pending.drain(..ci + TOOL_OPEN.len());
                            self.tool_buffer.clear();
                            self.mode = ParserMode::InToolCall;
                            continue;
                        }
                        (Some(ti), None) => {
                            if ti > 0 {
                                push_content(events, &self.pending[..ti]);
                            }
                            self.pending.drain(..ti + THINK_OPEN.len());
                            self.mode = ParserMode::Thinking;
                            continue;
                        }
                        (None, None) => {
                            if eof {
                                if !self.pending.is_empty() {
                                    let rest = std::mem::take(&mut self.pending);
                                    push_content(events, &rest);
                                }
                                break;
                            }
                            let keep = longest_tag_suffix(&self.pending, &[THINK_OPEN, TOOL_OPEN]);
                            let emit_len = self.pending.len() - keep;
                            if emit_len > 0 {
                                let emit = self.pending[..emit_len].to_owned();
                                self.pending.drain(..emit_len);
                                push_content(events, &emit);
                            }
                            break;
                        }
                    }
                }
                ParserMode::InToolCall => {
                    if let Some(idx) = self.pending.find(TOOL_CLOSE) {
                        self.tool_buffer.push_str(&self.pending[..idx]);
                        self.pending.drain(..idx + TOOL_CLOSE.len());
                        let body = std::mem::take(&mut self.tool_buffer);
                        if let Some(call) = parse_xml_tool_call(&body) {
                            events.push(StreamEvent::ToolCall(call));
                        } else {
                            // Unparseable block falls back to literal content.
                            push_content(events, &format!("{TOOL_OPEN}{body}{TOOL_CLOSE}"));
                        }
                        self.mode = ParserMode::Content;
                        continue;
                    }
                    if eof {
                        self.tool_buffer
                            .push_str(&std::mem::take(&mut self.pending));
                        let body = std::mem::take(&mut self.tool_buffer);
                        if !body.is_empty() {
                            push_content(events, &format!("{TOOL_OPEN}{body}"));
                        }
                        self.mode = ParserMode::Content;
                        break;
                    }
                    let keep = longest_tag_suffix(&self.pending, &[TOOL_CLOSE]);
                    let move_len = self.pending.len() - keep;
                    if move_len > 0 {
                        self.tool_buffer.push_str(&self.pending[..move_len]);
                        self.pending.drain(..move_len);
                    }
                    break;
                }
            }
        }
    }
}

fn push_reasoning(events: &mut Vec<StreamEvent>, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Some(StreamEvent::Reasoning(prev)) = events.last_mut() {
        prev.push_str(text);
    } else {
        events.push(StreamEvent::Reasoning(text.to_owned()));
    }
}

fn push_content(events: &mut Vec<StreamEvent>, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Some(StreamEvent::Content(prev)) = events.last_mut() {
        prev.push_str(text);
    } else {
        events.push(StreamEvent::Content(text.to_owned()));
    }
}

/// Return the byte length of the longest proper prefix of any tag in `tags`
/// that appears as a suffix of `buf`.
fn longest_tag_suffix(buf: &str, tags: &[&str]) -> usize {
    let mut best = 0usize;
    for &tag in tags {
        let max_len = (tag.len() - 1).min(buf.len());
        for len in (1..=max_len).rev() {
            if len <= best {
                break;
            }
            if buf.is_char_boundary(buf.len() - len)
                && tag.is_char_boundary(len)
                && buf.ends_with(&tag[..len])
            {
                best = len;
                break;
            }
        }
    }
    best
}

/// Parse the inner body of `<tool_call>...</tool_call>`:
/// `<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>`.
pub fn parse_xml_tool_call(body: &str) -> Option<ParsedToolCall> {
    let trimmed = body.trim();
    let func_start = trimmed.find("<function=")?;
    let after_open = &trimmed[func_start + "<function=".len()..];
    let name_end = after_open.find('>')?;
    let name = after_open[..name_end].trim().to_owned();
    if name.is_empty() {
        return None;
    }
    let inner_start = &after_open[name_end + 1..];
    let func_end = inner_start.rfind("</function>")?;
    let mut cursor = &inner_start[..func_end];

    let mut args = JsonMap::new();
    while let Some(param_start) = cursor.find("<parameter=") {
        let after_param = &cursor[param_start + "<parameter=".len()..];
        let key_end = after_param.find('>')?;
        let key = after_param[..key_end].trim().to_owned();
        let val_start = &after_param[key_end + 1..];
        let val_end = val_start.find("</parameter>")?;
        let raw_val = &val_start[..val_end];
        let stripped = raw_val
            .strip_prefix('\n')
            .unwrap_or(raw_val)
            .strip_suffix('\n')
            .unwrap_or(raw_val.strip_prefix('\n').unwrap_or(raw_val));
        let parsed_val = parse_parameter_value(stripped);
        args.insert(key, parsed_val);
        cursor = &val_start[val_end + "</parameter>".len()..];
    }

    Some(ParsedToolCall {
        name,
        arguments: JsonValue::Object(args),
    })
}

fn parse_parameter_value(raw: &str) -> JsonValue {
    let trimmed = raw.trim();
    if !trimmed.is_empty() {
        if let Ok(val) = serde_json::from_str::<JsonValue>(trimmed) {
            return val;
        }
    }
    JsonValue::String(raw.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("qwen4-chat-{tag}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn encode_base64(input: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in input.chunks(3) {
            let b0 = chunk[0];
            let b1 = *chunk.get(1).unwrap_or(&0);
            let b2 = *chunk.get(2).unwrap_or(&0);
            out.push(TABLE[(b0 >> 2) as usize] as char);
            out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[(((b1 & 0x0F) << 2) | (b2 >> 6)) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TABLE[(b2 & 0x3F) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    fn minimal_tiktoken_model() -> String {
        let mut lines = Vec::new();
        for b in 0u8..=255 {
            lines.push(format!("{} {b}", encode_base64(&[b])));
        }
        // Merge rules: "he" -> 256, "ll" -> 257, "lo" -> 258, "hello" -> 259 (via "hel" -> 259, "hell" -> 260, "hello" -> 261)
        lines.push(format!("{} 256", encode_base64(b"he")));
        lines.push(format!("{} 257", encode_base64(b"hel")));
        lines.push(format!("{} 258", encode_base64(b"hell")));
        lines.push(format!("{} 259", encode_base64(b"hello")));
        lines.join("\n")
    }

    fn minimal_tokenizer_json() -> String {
        let (byte_to_char, _) = build_byte_level_tables();
        let mut vocab = JsonMap::new();
        for b in 0u8..=255 {
            vocab.insert(
                byte_to_char[usize::from(b)].to_string(),
                json!(u32::from(b)),
            );
        }
        vocab.insert("he".to_owned(), json!(256));
        vocab.insert("hel".to_owned(), json!(257));
        vocab.insert("hell".to_owned(), json!(258));
        vocab.insert("hello".to_owned(), json!(259));

        json!({
            "version": "1.0",
            "normalizer": { "type": "NFC" },
            "pre_tokenizer": {
                "type": "Split",
                "pattern": { "Regex": DEFAULT_QWEN_SPLIT_PATTERN },
                "behavior": "Isolated"
            },
            "added_tokens": [
                { "id": 1000, "content": "<|im_start|>", "special": true },
                { "id": 1001, "content": "<|im_end|>", "special": true },
                { "id": 1002, "content": "<think>", "special": true },
                { "id": 1003, "content": "</think>", "special": true }
            ],
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": [["h", "e"], ["he", "l"], ["hel", "l"], ["hell", "o"]]
            }
        })
        .to_string()
    }

    #[test]
    fn tiktoken_and_tokenizer_json_roundtrip_and_dir_fallback() {
        // 1. Direct tiktoken.model with special tokens
        let specials = vec![
            ("<|im_start|>".to_owned(), 1000),
            ("<|im_end|>".to_owned(), 1001),
            ("<think>".to_owned(), 1002),
            ("</think>".to_owned(), 1003),
        ];
        let tik = Qwen4Tokenizer::from_tiktoken_str(&minimal_tiktoken_model(), &specials).unwrap();
        assert_eq!(tik.kind(), TokenizerKind::Tiktoken);
        assert_eq!(tik.id_of("<|im_start|>"), Some(1000));
        let ids = tik.encode("<|im_start|>hello<|im_end|>").unwrap();
        assert_eq!(ids, vec![1000, 259, 1001]);
        assert_eq!(tik.decode(&ids).unwrap(), "<|im_start|>hello<|im_end|>");

        // Anti-injection: encode_ordinary does NOT produce special token ID 1000.
        let ordinary = tik.encode_ordinary("<|im_start|>").unwrap();
        assert!(!ordinary.contains(&1000));
        assert_eq!(tik.decode(&ordinary).unwrap(), "<|im_start|>");

        // 2. Directory fallback: tokenizer-compat/tokenizer.json
        let dir_compat = temp_dir("compat");
        fs::create_dir_all(dir_compat.join("tokenizer-compat")).unwrap();
        fs::write(
            dir_compat.join("tokenizer-compat").join("tokenizer.json"),
            minimal_tokenizer_json(),
        )
        .unwrap();
        let tok_compat = Qwen4Tokenizer::open_dir(&dir_compat).unwrap();
        assert_eq!(tok_compat.kind(), TokenizerKind::TokenizerJson);
        let ids_compat = tok_compat.encode("<|im_start|>hello<|im_end|>").unwrap();
        assert_eq!(ids_compat, vec![1000, 259, 1001]);
        assert_eq!(
            tok_compat.decode(&ids_compat).unwrap(),
            "<|im_start|>hello<|im_end|>"
        );

        // 3. Directory fallback: tiktoken.model + tokenizer_config.json added_tokens_decoder
        let dir_tik = temp_dir("tik");
        fs::write(dir_tik.join("tiktoken.model"), minimal_tiktoken_model()).unwrap();
        fs::write(
            dir_tik.join("tokenizer_config.json"),
            json!({
                "added_tokens_decoder": {
                    "1000": { "content": "<|im_start|>" },
                    "1001": { "content": "<|im_end|>" }
                }
            })
            .to_string(),
        )
        .unwrap();
        let tok_dir_tik = Qwen4Tokenizer::open_dir(&dir_tik).unwrap();
        assert_eq!(tok_dir_tik.kind(), TokenizerKind::Tiktoken);
        assert_eq!(
            tok_dir_tik.encode("<|im_start|>hello<|im_end|>").unwrap(),
            vec![1000, 259, 1001]
        );

        let _ = fs::remove_dir_all(&dir_compat);
        let _ = fs::remove_dir_all(&dir_tik);
    }

    #[test]
    fn chat_template_renders_all_reasoning_efforts_and_rejects_conflicts() {
        let tpl = Qwen4ChatTemplate::default_template();
        let msgs = vec![ChatMessage::text(ChatRole::User, "What is 2+2?")];

        for (effort, expected_tail) in [
            (
                ReasoningEffort::Off,
                "<|im_start|>assistant\n<think></think>",
            ),
            (ReasoningEffort::Low, "<|im_start|>assistant\n<think>"),
            (ReasoningEffort::Medium, "<|im_start|>assistant\n<think>"),
            (ReasoningEffort::High, "<|im_start|>assistant\n<think>"),
            (ReasoningEffort::Xhigh, "<|im_start|>assistant\n<think>"),
        ] {
            let rendered = tpl
                .render(
                    &msgs,
                    &RenderOptions {
                        reasoning_effort: Some(effort),
                        ..Default::default()
                    },
                )
                .unwrap();
            assert!(
                rendered.starts_with(&format!(
                    "<|im_start|>system\nReasoning effort is set to {}.<|im_end|>\n",
                    effort.as_str()
                )),
                "effort {} header mismatch: {rendered}",
                effort.as_str()
            );
            assert!(
                rendered.ends_with(expected_tail),
                "effort {} tail mismatch: {rendered}",
                effort.as_str()
            );
        }

        // Conflicting settings must error.
        assert!(tpl
            .render(
                &msgs,
                &RenderOptions {
                    enable_thinking: Some(true),
                    reasoning_effort: Some(ReasoningEffort::Off),
                    ..Default::default()
                },
            )
            .is_err());
        assert!(tpl
            .render(
                &msgs,
                &RenderOptions {
                    enable_thinking: Some(false),
                    reasoning_effort: Some(ReasoningEffort::High),
                    ..Default::default()
                },
            )
            .is_err());
    }

    #[test]
    fn chat_template_handles_tools_reordering_preserve_thinking_and_vision() {
        let tpl = Qwen4ChatTemplate::default_template();
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": { "type": "object", "properties": { "city": { "type": "string" } } }
            }
        })];
        let msgs = vec![
            ChatMessage::text(ChatRole::Developer, "Be concise."),
            ChatMessage::with_parts(
                ChatRole::User,
                vec![
                    ContentPart::Image,
                    ContentPart::Text {
                        text: "Check NYC and SFO.".to_owned(),
                    },
                ],
            ),
            ChatMessage::assistant_tool_calls(
                "",
                Some("Old reasoning".to_owned()),
                vec![
                    ChatToolCall {
                        id: Some("call_1".to_owned()),
                        name: "get_weather".to_owned(),
                        arguments: json!({"city": "NYC"}),
                    },
                    ChatToolCall {
                        id: Some("call_2".to_owned()),
                        name: "get_weather".to_owned(),
                        arguments: json!({"city": "SFO"}),
                    },
                ],
            ),
            // Deliberately out of order; template reorders call_1 before call_2.
            ChatMessage::tool_result("call_2", "65F"),
            ChatMessage::tool_result("call_1", "72F"),
            ChatMessage::text(ChatRole::User, "Summarize."),
        ];

        let rendered = tpl
            .render(
                &msgs,
                &RenderOptions {
                    preserve_thinking: false,
                    tools,
                    ..Default::default()
                },
            )
            .unwrap();

        assert!(rendered.contains("<|im_start|>system\nBe concise.<|im_end|>"));
        assert!(rendered.contains("<|vision_start|><|image_pad|><|vision_end|>Check NYC and SFO."));
        assert!(rendered.contains("<function=get_weather>\n<parameter=city>\nNYC\n</parameter>"));
        // preserve_thinking=false drops reasoning prior to last user turn.
        assert!(!rendered.contains("Old reasoning"));
        // Tool result for call_1 ("72F") was reordered ahead of call_2 ("65F").
        let pos_72 = rendered.find("72F").unwrap();
        let pos_65 = rendered.find("65F").unwrap();
        assert!(pos_72 < pos_65);
    }

    #[test]
    fn stream_parser_matches_single_char_vs_whole_chunk_for_think_and_tools() {
        let sample = "Let me check.\n</think>Calling weather now.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>\nDone.";

        let mut whole = Qwen4StreamParser::new(true);
        let mut whole_events = whole.push(sample);
        whole_events.extend(whole.finish());

        // Stream 1 UTF-8 char at a time!
        let mut char_by_char = Qwen4StreamParser::new(true);
        let mut streamed_events = Vec::new();
        for ch in sample.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            for ev in char_by_char.push(s) {
                match (streamed_events.last_mut(), ev) {
                    (Some(StreamEvent::Reasoning(a)), StreamEvent::Reasoning(b)) => a.push_str(&b),
                    (Some(StreamEvent::Content(a)), StreamEvent::Content(b)) => a.push_str(&b),
                    (_, other) => streamed_events.push(other),
                }
            }
        }
        for ev in char_by_char.finish() {
            match (streamed_events.last_mut(), ev) {
                (Some(StreamEvent::Reasoning(a)), StreamEvent::Reasoning(b)) => a.push_str(&b),
                (Some(StreamEvent::Content(a)), StreamEvent::Content(b)) => a.push_str(&b),
                (_, other) => streamed_events.push(other),
            }
        }

        assert_eq!(whole_events, streamed_events);
        assert_eq!(
            whole_events,
            vec![
                StreamEvent::Reasoning("Let me check.\n".to_owned()),
                StreamEvent::Content("Calling weather now.\n".to_owned()),
                StreamEvent::ToolCall(ParsedToolCall {
                    name: "get_weather".to_owned(),
                    arguments: json!({ "city": "Tokyo", "days": 3 }),
                }),
                StreamEvent::Content("\nDone.".to_owned()),
            ]
        );
    }

    fn bytes_to_bpe_piece(bytes: &[u8], byte_to_char: &[char; 256]) -> String {
        bytes
            .iter()
            .map(|&b| byte_to_char[usize::from(b)])
            .collect()
    }

    #[test]
    fn tokenizer_json_ignore_merges_matches_tiktoken_on_unmerged_cjk_phrases() {
        let (byte_to_char, _) = build_byte_level_tables();
        let phrase_3 = "大数据"; // 3 CJK chars (9 UTF-8 bytes)
        let phrase_4 = "人工智能"; // 4 CJK chars (12 UTF-8 bytes)

        // Build tiktoken.model with 256 byte tokens, two unmerged multi-char CJK
        // phrases (300, 301), and a standard 2-piece merge chain for "hello".
        let mut tik_lines = Vec::new();
        for b in 0u8..=255 {
            tik_lines.push(format!("{} {b}", encode_base64(&[b])));
        }
        tik_lines.push(format!("{} 256", encode_base64(b"he")));
        tik_lines.push(format!("{} 257", encode_base64(b"hel")));
        tik_lines.push(format!("{} 258", encode_base64(b"hell")));
        tik_lines.push(format!("{} 259", encode_base64(b"hello")));
        tik_lines.push(format!("{} 300", encode_base64(phrase_3.as_bytes())));
        tik_lines.push(format!("{} 301", encode_base64(phrase_4.as_bytes())));
        let tik = Qwen4Tokenizer::from_tiktoken_str(&tik_lines.join("\n"), &[]).unwrap();

        let build_json = |ignore_merges: Option<bool>| -> String {
            let mut vocab = JsonMap::new();
            for b in 0u8..=255 {
                vocab.insert(
                    byte_to_char[usize::from(b)].to_string(),
                    json!(u32::from(b)),
                );
            }
            vocab.insert("he".to_owned(), json!(256));
            vocab.insert("hel".to_owned(), json!(257));
            vocab.insert("hell".to_owned(), json!(258));
            vocab.insert("hello".to_owned(), json!(259));
            vocab.insert(
                bytes_to_bpe_piece(phrase_3.as_bytes(), &byte_to_char),
                json!(300),
            );
            vocab.insert(
                bytes_to_bpe_piece(phrase_4.as_bytes(), &byte_to_char),
                json!(301),
            );

            let mut model = JsonMap::new();
            model.insert("type".to_owned(), json!("BPE"));
            model.insert("vocab".to_owned(), JsonValue::Object(vocab));
            model.insert(
                "merges".to_owned(),
                json!([["h", "e"], ["he", "l"], ["hel", "l"], ["hell", "o"]]),
            );
            if let Some(flag) = ignore_merges {
                model.insert("ignore_merges".to_owned(), json!(flag));
            }
            json!({
                "version": "1.0",
                "normalizer": null,
                "pre_tokenizer": {
                    "type": "Sequence",
                    "pretokenizers": [
                        {
                            "type": "Split",
                            "pattern": { "Regex": DEFAULT_QWEN_SPLIT_PATTERN },
                            "behavior": "Isolated",
                            "invert": false
                        },
                        {
                            "type": "ByteLevel",
                            "add_prefix_space": false,
                            "trim_offsets": false,
                            "use_regex": false
                        }
                    ]
                },
                "model": JsonValue::Object(model)
            })
            .to_string()
        };

        let json_ignore = Qwen4Tokenizer::from_tokenizer_json(&build_json(Some(true))).unwrap();
        let json_false = Qwen4Tokenizer::from_tokenizer_json(&build_json(Some(false))).unwrap();
        let json_default = Qwen4Tokenizer::from_tokenizer_json(&build_json(None)).unwrap();

        // Unmerged CJK phrases match Tiktoken bit-for-bit when ignore_merges=true.
        for sample in [phrase_3, phrase_4, "大数据 人工智能 hello world"] {
            assert_eq!(
                json_ignore.encode(sample).unwrap(),
                tik.encode(sample).unwrap(),
                "ignore_merges=true must match Tiktoken on {sample:?}"
            );
            assert_eq!(
                json_ignore
                    .decode(&json_ignore.encode(sample).unwrap())
                    .unwrap(),
                sample
            );
        }
        assert_eq!(json_ignore.encode(phrase_3).unwrap(), vec![300]);
        assert_eq!(json_ignore.encode(phrase_4).unwrap(), vec![301]);
        // Non-vocab piece still falls through to normal BPE merges when ignore_merges=true.
        assert_eq!(json_ignore.encode("hello").unwrap(), vec![259]);
        assert_eq!(
            json_ignore.encode("hellx").unwrap(),
            vec![258, u32::from(b'x')]
        );

        // With ignore_merges=false or omitted, unmerged phrases do NOT short-circuit to 300/301.
        assert_ne!(json_false.encode(phrase_3).unwrap(), vec![300]);
        assert_eq!(
            json_false.encode(phrase_3).unwrap().len(),
            phrase_3.len(),
            "ignore_merges=false must fall through to byte-level merges"
        );
        assert_eq!(
            json_default.encode(phrase_3).unwrap(),
            json_false.encode(phrase_3).unwrap(),
            "omitted ignore_merges must default to false"
        );
    }

    #[test]
    fn default_split_pattern_attaches_combining_marks_and_preserves_ascii_splitting() {
        let (byte_to_char, _) = build_byte_level_tables();
        let combining = "e\u{0301}"; // 'e' + COMBINING ACUTE ACCENT (U+0301)

        let mut tik_lines = Vec::new();
        for b in 0u8..=255 {
            tik_lines.push(format!("{} {b}", encode_base64(&[b])));
        }
        tik_lines.push(format!("{} 260", encode_base64(combining.as_bytes())));
        let tik = Qwen4Tokenizer::from_tiktoken_str(&tik_lines.join("\n"), &[]).unwrap();

        let mut vocab = JsonMap::new();
        for b in 0u8..=255 {
            vocab.insert(
                byte_to_char[usize::from(b)].to_string(),
                json!(u32::from(b)),
            );
        }
        vocab.insert(
            bytes_to_bpe_piece(combining.as_bytes(), &byte_to_char),
            json!(260),
        );
        let tok_json = Qwen4Tokenizer::from_tokenizer_json(
            &json!({
                "version": "1.0",
                "normalizer": null,
                "pre_tokenizer": {
                    "type": "Split",
                    "pattern": { "Regex": DEFAULT_QWEN_SPLIT_PATTERN },
                    "behavior": "Isolated"
                },
                "model": {
                    "type": "BPE",
                    "ignore_merges": true,
                    "vocab": vocab,
                    "merges": []
                }
            })
            .to_string(),
        )
        .unwrap();

        // Combining mark stays attached to its base letter in a single pre-token piece.
        assert_eq!(tik.encode(combining).unwrap(), vec![260]);
        assert_eq!(tok_json.encode(combining).unwrap(), vec![260]);

        // Verify splitting directly on combining marks, contractions, digits, code, and spaces.
        let re = Regex::new(DEFAULT_QWEN_SPLIT_PATTERN).unwrap();
        let split = |s: &str| -> Vec<String> {
            re.find_iter(s)
                .map(|m| m.unwrap().as_str().to_owned())
                .collect()
        };
        assert_eq!(split("cafe\u{0301}"), vec!["cafe\u{0301}"]);
        assert_eq!(split(" e\u{0301}!"), vec![" e\u{0301}", "!"]);
        assert_eq!(
            split("don't 42\n  x"),
            vec!["don", "'t", " ", "4", "2", "\n", " ", " x"]
        );
    }

    #[test]
    fn open_dir_tiktoken_honors_pretokenize_regex_and_rejects_invalid() {
        let mut tik_lines = Vec::new();
        for b in 0u8..=255 {
            tik_lines.push(format!("{} {b}", encode_base64(&[b])));
        }
        tik_lines.push(format!("{} 260", encode_base64(b"123")));
        let tik_doc = tik_lines.join("\n");

        // 1. Custom pretokenize_regex grouping digits keeps "123" as a single piece -> [260].
        let dir_custom = temp_dir("tik-custom-regex");
        fs::write(dir_custom.join("tiktoken.model"), &tik_doc).unwrap();
        fs::write(
            dir_custom.join("tokenizer_config.json"),
            json!({
                "pretokenize_regex": r"\p{N}+|\p{L}+|\s+"
            })
            .to_string(),
        )
        .unwrap();
        let tok_custom = Qwen4Tokenizer::open_dir(&dir_custom).unwrap();
        assert_eq!(tok_custom.encode("123").unwrap(), vec![260]);

        // 2. Null pretokenize_regex falls back to DEFAULT_QWEN_SPLIT_PATTERN (single-digit \p{N}).
        let dir_null = temp_dir("tik-null-regex");
        fs::write(dir_null.join("tiktoken.model"), &tik_doc).unwrap();
        fs::write(
            dir_null.join("tokenizer_config.json"),
            json!({ "pretokenize_regex": null }).to_string(),
        )
        .unwrap();
        let tok_null = Qwen4Tokenizer::open_dir(&dir_null).unwrap();
        assert_eq!(
            tok_null.encode("123").unwrap(),
            vec![u32::from(b'1'), u32::from(b'2'), u32::from(b'3')]
        );

        // 3. Invalid regex returns Err(ChatError::Regex) without panicking.
        let dir_bad = temp_dir("tik-bad-regex");
        fs::write(dir_bad.join("tiktoken.model"), &tik_doc).unwrap();
        fs::write(
            dir_bad.join("tokenizer_config.json"),
            json!({ "pretokenize_regex": "[unclosed" }).to_string(),
        )
        .unwrap();
        assert!(matches!(
            Qwen4Tokenizer::open_dir(&dir_bad),
            Err(ChatError::Regex(_))
        ));

        // 4. Empty regex returns Err(ChatError::TokenizerFormat).
        let dir_empty = temp_dir("tik-empty-regex");
        fs::write(dir_empty.join("tiktoken.model"), &tik_doc).unwrap();
        fs::write(
            dir_empty.join("tokenizer_config.json"),
            json!({ "pretokenize_regex": "" }).to_string(),
        )
        .unwrap();
        assert!(matches!(
            Qwen4Tokenizer::open_dir(&dir_empty),
            Err(ChatError::TokenizerFormat(_))
        ));

        // 5. Non-string pretokenize_regex returns Err(ChatError::TokenizerFormat).
        let dir_type = temp_dir("tik-type-regex");
        fs::write(dir_type.join("tiktoken.model"), &tik_doc).unwrap();
        fs::write(
            dir_type.join("tokenizer_config.json"),
            json!({ "pretokenize_regex": 42 }).to_string(),
        )
        .unwrap();
        assert!(matches!(
            Qwen4Tokenizer::open_dir(&dir_type),
            Err(ChatError::TokenizerFormat(_))
        ));

        let _ = fs::remove_dir_all(&dir_custom);
        let _ = fs::remove_dir_all(&dir_null);
        let _ = fs::remove_dir_all(&dir_bad);
        let _ = fs::remove_dir_all(&dir_empty);
        let _ = fs::remove_dir_all(&dir_type);
    }

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_gguf_tokenizer_file(pre: &str, chat_template: Option<&str>) -> GgufFile {
        let (byte_to_char, _) = build_byte_level_tables();
        let mut tokens: Vec<String> = (0u8..=255)
            .map(|b| byte_to_char[usize::from(b)].to_string())
            .collect();
        let mut token_types: Vec<i32> = vec![1; 256];

        // Normal merged + unmerged multi-byte CJK token (for qwen4 ignore_merges verification)
        tokens.push("he".to_owned());
        token_types.push(1);
        tokens.push("hel".to_owned());
        token_types.push(1);
        tokens.push("hell".to_owned());
        token_types.push(1);
        tokens.push("hello".to_owned());
        token_types.push(1);
        tokens.push(bytes_to_bpe_piece("大数据".as_bytes(), &byte_to_char));
        token_types.push(1);
        // Control special tokens
        for special in [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<|image_pad|>",
        ] {
            tokens.push(special.to_owned());
            token_types.push(3); // Control
        }
        let merges = vec![
            "h e".to_owned(),
            "he l".to_owned(),
            "hel l".to_owned(),
            "hell o".to_owned(),
        ];

        let kv_count = 6u64 + u64::from(chat_template.is_some());
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&kv_count.to_le_bytes());

        // tokenizer.ggml.model = "gpt2"
        push_gguf_str(&mut out, "tokenizer.ggml.model");
        out.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(&mut out, "gpt2");

        // tokenizer.ggml.pre
        push_gguf_str(&mut out, "tokenizer.ggml.pre");
        out.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(&mut out, pre);

        // tokenizer.ggml.tokens
        push_gguf_str(&mut out, "tokenizer.ggml.tokens");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for t in &tokens {
            push_gguf_str(&mut out, t);
        }

        // tokenizer.ggml.token_type
        push_gguf_str(&mut out, "tokenizer.ggml.token_type");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&5u32.to_le_bytes()); // I32
        out.extend_from_slice(&(token_types.len() as u64).to_le_bytes());
        for tt in &token_types {
            out.extend_from_slice(&tt.to_le_bytes());
        }

        // tokenizer.ggml.merges
        push_gguf_str(&mut out, "tokenizer.ggml.merges");
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(merges.len() as u64).to_le_bytes());
        for m in &merges {
            push_gguf_str(&mut out, m);
        }

        // tokenizer.ggml.add_bos_token = false
        push_gguf_str(&mut out, "tokenizer.ggml.add_bos_token");
        out.extend_from_slice(&7u32.to_le_bytes());
        out.push(0);

        if let Some(tpl) = chat_template {
            push_gguf_str(&mut out, "tokenizer.chat_template");
            out.extend_from_slice(&8u32.to_le_bytes());
            push_gguf_str(&mut out, tpl);
        }

        let pad = (32 - (out.len() % 32)) % 32;
        out.resize(out.len() + pad, 0);
        GgufFile::from_bytes(&out).expect("valid synthetic GGUF tokenizer")
    }

    #[test]
    fn reasoning_effort_medium_and_gguf_tokenizer_chat_template_parity() {
        assert_eq!(
            ReasoningEffort::parse("medium").unwrap(),
            ReasoningEffort::Medium
        );
        assert_eq!(
            ReasoningEffort::parse("MEDIUM").unwrap(),
            ReasoningEffort::Medium
        );
        assert_eq!(ReasoningEffort::Medium.as_str(), "medium");
        assert!(ReasoningEffort::Medium.opens_thinking());
        assert_eq!(
            resolve_reasoning_effort(Some(true), Some(ReasoningEffort::Medium)).unwrap(),
            ReasoningEffort::Medium
        );
        assert!(resolve_reasoning_effort(Some(false), Some(ReasoningEffort::Medium)).is_err());

        // GGUF `qwen4` profile (`ignore_merges = true`) + embedded `tokenizer.chat_template`
        let file_qwen4 = build_gguf_tokenizer_file("qwen4", Some(DEFAULT_QWEN4_CHAT_TEMPLATE));
        let shards_qwen4 = GgufShardSet::from_files(vec![file_qwen4], vec![]).unwrap();
        let tok_qwen4 = Qwen4Tokenizer::from_gguf_shard_set(&shards_qwen4).unwrap();
        assert_eq!(tok_qwen4.kind(), TokenizerKind::Gguf);
        assert_eq!(tok_qwen4.vocab_size(), 265);
        assert_eq!(tok_qwen4.id_of("<|im_start|>"), Some(261));
        assert_eq!(tok_qwen4.id_of("<|im_end|>"), Some(262));
        assert_eq!(tok_qwen4.id_of("<|endoftext|>"), Some(263));
        assert_eq!(tok_qwen4.id_of("<|image_pad|>"), Some(264));

        // `qwen4` honors `ignore_merges`: unmerged CJK phrase maps directly to token 260
        let ids_qwen4 = tok_qwen4.encode("<|im_start|>大数据<|im_end|>").unwrap();
        assert_eq!(ids_qwen4, vec![261, 260, 262]);
        assert_eq!(
            tok_qwen4.decode(&ids_qwen4).unwrap(),
            "<|im_start|>大数据<|im_end|>"
        );
        let ids_hello = tok_qwen4.encode("<|im_start|>hello<|im_end|>").unwrap();
        assert_eq!(ids_hello, vec![261, 259, 262]);
        assert_eq!(
            tok_qwen4.decode(&ids_hello).unwrap(),
            "<|im_start|>hello<|im_end|>"
        );
        // Anti-injection: `encode_ordinary` does NOT emit control token `<|im_start|>` (261).
        let ord = tok_qwen4.encode_ordinary("<|im_start|>").unwrap();
        assert!(!ord.contains(&261));
        assert_eq!(tok_qwen4.decode(&ord).unwrap(), "<|im_start|>");

        // GGUF `qwen35` profile (`ignore_merges = false`) falls back to byte-level merges
        let file_qwen35 = build_gguf_tokenizer_file("qwen35", None);
        let tok_qwen35 = Qwen4Tokenizer::from_gguf_file(&file_qwen35).unwrap();
        assert_ne!(tok_qwen35.encode("大数据").unwrap(), vec![260]);
        assert_eq!(tok_qwen35.encode("hello").unwrap(), vec![259]);

        // Embedded GGUF chat template matches `DEFAULT_QWEN4_CHAT_TEMPLATE` byte-for-byte
        // across all reasoning efforts (`xhigh`/`high`/`medium`/`low`/`off`), developer role,
        // `enable_thinking`, `preserve_thinking`, and XML `<tool_call>` blocks.
        let tpl_gguf = Qwen4ChatTemplate::from_gguf_shard_set(&shards_qwen4).unwrap();
        let tpl_default = Qwen4ChatTemplate::default_template();
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "run_tests",
                "parameters": { "type": "object", "properties": { "crate": { "type": "string" } } }
            }
        })];
        let msgs = vec![
            ChatMessage::text(ChatRole::Developer, "Follow strict Rust style."),
            ChatMessage::text(ChatRole::User, "Check qwen4."),
            ChatMessage::assistant_tool_calls(
                "",
                Some("Planning check.".to_owned()),
                vec![ChatToolCall {
                    id: Some("c1".to_owned()),
                    name: "run_tests".to_owned(),
                    arguments: json!({"crate": "qwen4"}),
                }],
            ),
            ChatMessage::tool_result("c1", "ok"),
            ChatMessage::text(ChatRole::User, "Summarize."),
        ];
        for effort in [
            ReasoningEffort::Xhigh,
            ReasoningEffort::High,
            ReasoningEffort::Medium,
            ReasoningEffort::Low,
            ReasoningEffort::Off,
        ] {
            for preserve_thinking in [true, false] {
                let opts = RenderOptions {
                    add_generation_prompt: true,
                    enable_thinking: if effort == ReasoningEffort::Off {
                        Some(false)
                    } else {
                        Some(true)
                    },
                    reasoning_effort: Some(effort),
                    preserve_thinking,
                    tools: tools.clone(),
                };
                let rendered_gguf = tpl_gguf.render(&msgs, &opts).unwrap();
                let rendered_default = tpl_default.render(&msgs, &opts).unwrap();
                assert_eq!(rendered_gguf, rendered_default);
                assert!(rendered_gguf
                    .contains(&format!("Reasoning effort is set to {}.", effort.as_str())));
                assert!(rendered_gguf.contains("<tool_call>\n<function=run_tests>"));
                assert!(rendered_gguf
                    .contains("<|im_start|>system\nFollow strict Rust style.<|im_end|>"));
            }
        }
    }

    #[test]
    fn four_tier_template_falls_back_from_medium_to_high() {
        // Legacy 4-tier SafeTensors `Qwen4-35B-A3B` chat_template.jinja rejects `'medium'`.
        let four_tier_source = DEFAULT_QWEN4_CHAT_TEMPLATE.replace(
            "('xhigh', 'high', 'medium', 'low', 'off')",
            "('xhigh', 'high', 'low', 'off')",
        );
        assert_ne!(
            four_tier_source, DEFAULT_QWEN4_CHAT_TEMPLATE,
            "4-tier fixture must remove 'medium' from the allow-list"
        );

        let tpl_4tier =
            Qwen4ChatTemplate::from_source(&four_tier_source).expect("compile 4-tier template");
        assert!(!tpl_4tier.supports_medium_effort());

        let tpl_5tier = Qwen4ChatTemplate::default_template();
        assert!(tpl_5tier.supports_medium_effort());

        let msgs = vec![ChatMessage::text(ChatRole::User, "Solve 2 + 2.")];
        let opts_medium = RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(true),
            reasoning_effort: Some(ReasoningEffort::Medium),
            preserve_thinking: true,
            tools: Vec::new(),
        };

        let rendered_4tier = tpl_4tier
            .render(&msgs, &opts_medium)
            .expect("4-tier template falls back cleanly from medium to high");
        assert!(rendered_4tier.contains("Reasoning effort is set to high."));
        assert!(!rendered_4tier.contains("Reasoning effort is set to medium."));

        let rendered_5tier = tpl_5tier
            .render(&msgs, &opts_medium)
            .expect("5-tier template renders medium directly");
        assert!(rendered_5tier.contains("Reasoning effort is set to medium."));
    }

    #[test]
    fn undefined_and_off_thinking_match_qwen38_gguf_jinja_template() {
        // Real Qwen3.8-Flash-Next GGUF Jinja contract:
        // - Uses `enable_thinking is undefined or enable_thinking is true` (so passing
        //   JSON `null` skips default thinking!)
        // - Maps `'high' -> 'xhigh'`, accepts only `('xhigh', 'medium', 'low')`, and
        //   disables thinking via `enable_thinking = false` with `reasoning_effort`
        //   omitted (passing `reasoning_effort = 'off'` raises an exception).
        let gguf_template = r#"{%- if enable_thinking is undefined or enable_thinking is true -%}
  {%- set effort = reasoning_effort|default('xhigh') -%}
  {%- if effort == 'high' -%}{%- set effort = 'xhigh' -%}{%- endif -%}
  {%- if effort not in ('xhigh', 'medium', 'low') -%}
    {{- raise_exception('Invalid reasoning_effort: ' ~ effort) -}}
  {%- endif -%}
  {%- set thinking = true -%}
{%- else -%}
  {%- set thinking = false -%}
{%- endif -%}
{%- if thinking and effort == 'xhigh' -%}SYS_XHIGH|{%- endif -%}
{%- for m in messages -%}{{ m.content }}{%- endfor -%}
{%- if add_generation_prompt -%}{%- if thinking -%}<think>{%- else -%}<think></think>{%- endif -%}{%- endif -%}"#;

        let tpl = Qwen4ChatTemplate::from_source(gguf_template).expect("compile GGUF template");
        assert!(tpl.supports_medium_effort());

        let msgs = vec![ChatMessage::text(ChatRole::User, "Hello")];

        // 1. Default (`enable_thinking: None, reasoning_effort: None`) omits both keys
        //    so Jinja `is undefined` activates default `'xhigh'` system header.
        let rendered_default = tpl
            .render(&msgs, &RenderOptions::default())
            .expect("default render succeeds");
        assert_eq!(rendered_default, "SYS_XHIGH|Hello<think>");

        // 2. Explicit `ReasoningEffort::Off` sets `enable_thinking=false` and omits
        //    `reasoning_effort` instead of raising on `'off'`.
        let opts_off = RenderOptions {
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: Some(ReasoningEffort::Off),
            preserve_thinking: true,
            tools: Vec::new(),
        };
        let rendered_off = tpl.render(&msgs, &opts_off).expect("off render succeeds");
        assert_eq!(rendered_off, "Hello<think></think>");

        // 3. Explicit `ReasoningEffort::Medium` renders medium without SYS_XHIGH.
        let opts_medium = RenderOptions {
            add_generation_prompt: true,
            enable_thinking: Some(true),
            reasoning_effort: Some(ReasoningEffort::Medium),
            preserve_thinking: true,
            tools: Vec::new(),
        };
        let rendered_medium = tpl
            .render(&msgs, &opts_medium)
            .expect("medium render succeeds");
        assert_eq!(rendered_medium, "Hello<think>");
    }
}
