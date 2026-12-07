#![forbid(unsafe_code)]

//! Byte-level BPE tokenizer (`tokenizer.json`) and `minijinja` chat template
//! renderer (`chat_template.jinja`) for `minicpm5_moe`.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, RwLock};

use fancy_regex::Regex;
use minijinja::value::{Kwargs, Value};
use minijinja::{Environment, Error, ErrorKind};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use unicode_normalization::UnicodeNormalization;

/// Canonical special token strings matching `openbmb/MiniCPM5-15B-A2.5B`.
pub const TOK_BOS: &str = "<s>";
pub const TOK_EOS: &str = "</s>";
pub const TOK_IM_START: &str = "<|im_start|>";
pub const TOK_IM_END: &str = "<|im_end|>";
pub const TOK_THINK_START: &str = "<think>";
pub const TOK_THINK_END: &str = "</think>";
pub const TOK_TOOL_RESPONSE_START: &str = "<tool_response>";
pub const TOK_TOOL_RESPONSE_END: &str = "</tool_response>";

/// Default MiniCPM5 chat template matching `openbmb/MiniCPM5-15B-A2.5B/chat_template.jinja`.
pub const DEFAULT_CHAT_TEMPLATE: &str = r##"{{- bos_token }}{%- if tools %}
    {%- set tool_definitions %}
        {{- "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>" }}
        {%- for tool in tools %}
            {{- "\n" }}
            {{- tool | tojson(ensure_ascii=False) }}
        {%- endfor %}
        {{- '\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function name="function-name"><param name="param-name">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name="param-name"><![CDATA[...multi-line value...]]></param>' }}
    {%- endset %}
    {{- '<|im_start|>system\n' }}
    {%- if messages[0].role == 'system' %}
        {%- if '<tool_def_sep>' in messages[0].content %}
            {{- messages[0].content.replace('<tool_def_sep>', tool_definitions) }}
        {%- else %}
            {{- messages[0].content + '\n\n' + tool_definitions }}
        {%- endif %}
    {%- else %}
        {{- tool_definitions.lstrip() }}
    {%- endif %}
    {{- '<|im_end|>\n' }}
{%- else %}
    {%- if messages[0].role == 'system' %}
        {{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
    {%- endif %}
{%- endif %}
{%- for message in messages %}
    {%- if message.content is string %}
        {%- set content = message.content %}
    {%- else %}
        {%- set content = '' %}
    {%- endif %}
    {%- if (message.role == "user") or (message.role == "system" and not loop.first) %}
        {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>' + '\n' }}
    {%- elif message.role == "assistant" %}
        {%- set reasoning_content = '' %}
        {%- if message.reasoning_content is string %}
            {%- set reasoning_content = message.reasoning_content %}
        {%- else %}
            {%- if '</think>' in content %}
                {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
                {%- set content = content.split('</think>')[-1].lstrip('\n') %}
            {%- endif %}
        {%- endif %}
        {%- if reasoning_content %}
            {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n') }}
        {%- elif '<think>' not in content and '</think>' not in content %}
            {{- '<|im_start|>' + message.role + '\n<think>\n\n</think>\n\n' + content.lstrip('\n') }}
        {%- else %}
            {{- '<|im_start|>' + message.role + '\n' + content }}
        {%- endif %}
        {%- if message.tool_calls %}
            {%- for tool_call in message.tool_calls %}
                {%- if (loop.first and content) or (not loop.first) %}
                    {{- '\n' }}
                {%- endif %}
                {%- if tool_call.function %}
                    {%- set tool_call = tool_call.function %}
                {%- endif %}
                {{- '<function name="' ~ tool_call.name ~ '">' }}
                {%- if tool_call.arguments is mapping %}
                    {%- for param_name, param_value in tool_call.arguments.items() %}
                        {%- if param_value is string %}
                            {%- set val_str = param_value %}
                        {%- else %}
                            {%- set val_str = param_value | tojson(ensure_ascii=False) %}
                        {%- endif %}
                        {{- '<param name="' ~ param_name ~ '">' }}
                        {%- if '<' in val_str or '&' in val_str or '\n' in val_str %}
                            {{- '<![CDATA[' + val_str + ']]>' }}
                        {%- else %}
                            {{- val_str }}
                        {%- endif %}
                        {{- '</param>' }}
                    {%- endfor %}
                {%- endif %}
                {{- '</function>' }}
            {%- endfor %}
        {%- endif %}
        {{- '<|im_end|>\n' }}
    {%- elif message.role == "tool" %}
        {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}
            {{- '<|im_start|>user' }}
        {%- endif %}
        {{- '\n<tool_response>\n' }}
        {%- if message.content is string %}
            {{- content }}
        {%- else %}
            {{- message.content | tojson(ensure_ascii=False) }}
        {%- endif %}
        {{- '\n</tool_response>' }}
        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
    {%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- else %}
        {{- '<think>\n' }}
    {%- endif %}
{%- endif %}"##;

/// Errors returned by [`MiniCpm5Tokenizer`] or [`MiniCpm5ChatTemplate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MiniCpm5ChatError {
    Io { path: String, reason: String },
    Json { path: String, reason: String },
    UnsupportedModel(String),
    UnsupportedPreTokenizer(String),
    UnsupportedNormalizer(String),
    UnknownPiece(String),
    TemplateCompile(String),
    TemplateRender(String),
}

impl fmt::Display for MiniCpm5ChatError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, reason } => write!(formatter, "cannot read {path}: {reason}"),
            Self::Json { path, reason } => write!(formatter, "invalid JSON in {path}: {reason}"),
            Self::UnsupportedModel(kind) => {
                write!(
                    formatter,
                    "unsupported tokenizer model '{kind}', expected BPE"
                )
            }
            Self::UnsupportedPreTokenizer(kind) => {
                write!(formatter, "unsupported pre_tokenizer '{kind}'")
            }
            Self::UnsupportedNormalizer(kind) => {
                write!(formatter, "unsupported normalizer '{kind}'")
            }
            Self::UnknownPiece(piece) => write!(formatter, "unknown vocabulary piece '{piece}'"),
            Self::TemplateCompile(reason) => {
                write!(formatter, "cannot compile chat_template.jinja: {reason}")
            }
            Self::TemplateRender(reason) => {
                write!(formatter, "chat template render failed: {reason}")
            }
        }
    }
}

impl std::error::Error for MiniCpm5ChatError {}

#[derive(Deserialize)]
struct TokenizerDoc {
    #[serde(default)]
    added_tokens: Vec<AddedTokenDoc>,
    #[serde(default)]
    normalizer: Option<NormalizerDoc>,
    pre_tokenizer: PreTokenizerDoc,
    model: BpeModelDoc,
}

#[derive(Deserialize)]
struct NormalizerDoc {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    normalizers: Vec<NormalizerDoc>,
}

#[derive(Deserialize)]
struct AddedTokenDoc {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
    #[serde(default)]
    lstrip: bool,
    #[serde(default)]
    rstrip: bool,
}

#[derive(Deserialize)]
struct PreTokenizerDoc {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    pretokenizers: Vec<PreTokenizerDoc>,
    #[serde(default)]
    pattern: Option<SplitPatternDoc>,
    #[serde(default)]
    behavior: Option<String>,
    #[serde(default)]
    invert: bool,
    #[serde(default)]
    add_prefix_space: bool,
    #[serde(default)]
    use_regex: bool,
}

#[derive(Deserialize)]
struct SplitPatternDoc {
    #[serde(rename = "Regex")]
    regex: Option<String>,
    #[serde(rename = "String")]
    literal: Option<String>,
}

#[derive(Deserialize)]
struct BpeModelDoc {
    #[serde(rename = "type")]
    kind: String,
    vocab: HashMap<String, u32>,
    merges: Vec<MergeEntry>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MergeEntry {
    Pair([String; 2]),
    Joined(String),
}

#[derive(Clone, Copy)]
enum NormalizerKind {
    None,
    Nfc,
}

enum PreTokenizerStep {
    SplitRegex { regex: Regex, invert: bool },
    SplitLiteral(String),
    ByteLevel { add_prefix_space: bool },
}

#[derive(Clone)]
struct AddedToken {
    id: u32,
    content: String,
    special: bool,
    lstrip: bool,
    rstrip: bool,
}

/// Maximum number of BPE piece-to-token-ID entries retained in the persistent
/// cross-turn piece cache on [`MiniCpm5Tokenizer`].
const MAX_PIECE_CACHE_ENTRIES: usize = 65_536;

/// Byte-level BPE tokenizer loaded from `tokenizer.json`.
pub struct MiniCpm5Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_piece: Vec<Option<String>>,
    merges: HashMap<(String, String), usize>,
    merge_by_id: HashMap<(u32, u32), (usize, u32)>,
    char_to_id: HashMap<char, u32>,
    added_tokens: Vec<AddedToken>,
    added_by_first_byte: Box<[Vec<usize>; 256]>,
    special_by_id: HashMap<u32, String>,
    normalizer: NormalizerKind,
    pre_steps: Vec<PreTokenizerStep>,
    /// True when every step before an optional final `ByteLevel` step is a
    /// zero-copy split (`SplitRegex` or `SplitLiteral`), enabling `&str` slice
    /// splitting without intermediate heap `String` allocations.
    can_slice_pre_steps: bool,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    /// Bounded, thread-safe persistent BPE piece cache shared across turns.
    piece_cache: RwLock<HashMap<Box<str>, Arc<[u32]>>>,
}

impl MiniCpm5Tokenizer {
    /// Load `tokenizer.json` from a model directory or direct file path.
    pub fn load(path: &Path) -> Result<Self, MiniCpm5ChatError> {
        let target = if path.is_dir() {
            path.join("tokenizer.json")
        } else {
            path.to_path_buf()
        };
        let raw = std::fs::read_to_string(&target).map_err(|error| MiniCpm5ChatError::Io {
            path: target.display().to_string(),
            reason: error.to_string(),
        })?;
        Self::from_json_str(&raw, &target.display().to_string())
    }

    /// Parse a tokenizer directly from `tokenizer.json` text.
    pub fn from_json_str(raw: &str, label: &str) -> Result<Self, MiniCpm5ChatError> {
        let doc: TokenizerDoc =
            serde_json::from_str(raw).map_err(|error| MiniCpm5ChatError::Json {
                path: label.to_string(),
                reason: error.to_string(),
            })?;
        if doc.model.kind != "BPE" {
            return Err(MiniCpm5ChatError::UnsupportedModel(doc.model.kind));
        }

        let normalizer = parse_normalizer(doc.normalizer.as_ref())?;
        let mut pre_steps = Vec::new();
        flatten_pre_tokenizer(&doc.pre_tokenizer, &mut pre_steps)?;

        let mut vocab = doc.model.vocab;
        let mut special_by_id = HashMap::new();
        let mut added_tokens = Vec::with_capacity(doc.added_tokens.len());
        for tok in doc.added_tokens {
            vocab.entry(tok.content.clone()).or_insert(tok.id);
            if tok.special {
                special_by_id.insert(tok.id, tok.content.clone());
            }
            added_tokens.push(AddedToken {
                id: tok.id,
                content: tok.content,
                special: tok.special,
                lstrip: tok.lstrip,
                rstrip: tok.rstrip,
            });
        }
        // Longest added tokens match first for greedy non-overlapping splitting.
        added_tokens.sort_by(|a, b| {
            b.content
                .len()
                .cmp(&a.content.len())
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut added_by_first_byte: Box<[Vec<usize>; 256]> =
            vec![Vec::new(); 256].into_boxed_slice().try_into().unwrap();
        for (idx, tok) in added_tokens.iter().enumerate() {
            if let Some(&first_byte) = tok.content.as_bytes().first() {
                added_by_first_byte[first_byte as usize].push(idx);
            }
        }

        let max_id = vocab
            .values()
            .copied()
            .max()
            .map(|m| m as usize + 1)
            .unwrap_or(0);
        let mut id_to_piece = vec![None; max_id];
        let mut char_to_id = HashMap::new();
        for (piece, &id) in &vocab {
            if let Some(slot) = id_to_piece.get_mut(id as usize) {
                *slot = Some(piece.clone());
            }
            let mut chars = piece.chars();
            if let (Some(ch), None) = (chars.next(), chars.next()) {
                char_to_id.insert(ch, id);
            }
        }

        let mut merges = HashMap::with_capacity(doc.model.merges.len());
        let mut merge_by_id = HashMap::with_capacity(doc.model.merges.len());
        for (rank, entry) in doc.model.merges.into_iter().enumerate() {
            let pair = match entry {
                MergeEntry::Pair([a, b]) => Some((a, b)),
                MergeEntry::Joined(line) => line
                    .split_once(' ')
                    .map(|(a, b)| (a.to_string(), b.to_string())),
            };
            if let Some((a, b)) = pair {
                if let (Some(&left_id), Some(&right_id)) = (vocab.get(&a), vocab.get(&b)) {
                    let mut combined = String::with_capacity(a.len() + b.len());
                    combined.push_str(&a);
                    combined.push_str(&b);
                    if let Some(&merged_id) = vocab.get(&combined) {
                        merge_by_id
                            .entry((left_id, right_id))
                            .or_insert((rank, merged_id));
                    }
                }
                merges.insert((a, b), rank);
            }
        }

        let can_slice_pre_steps = pre_steps.iter().enumerate().all(|(idx, step)| match step {
            PreTokenizerStep::SplitRegex { .. } | PreTokenizerStep::SplitLiteral(_) => true,
            PreTokenizerStep::ByteLevel { .. } => idx + 1 == pre_steps.len(),
        });
        let (byte_to_char, char_to_byte) = gpt2_byte_tables();
        Ok(Self {
            vocab,
            id_to_piece,
            merges,
            merge_by_id,
            char_to_id,
            added_tokens,
            added_by_first_byte,
            special_by_id,
            normalizer,
            pre_steps,
            can_slice_pre_steps,
            byte_to_char,
            char_to_byte,
            piece_cache: RwLock::new(HashMap::new()),
        })
    }

    /// Look up the token ID of an exact vocabulary or added-token string.
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    /// Encode text into token IDs (recognizing added/special tokens verbatim).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, MiniCpm5ChatError> {
        let mut ids = Vec::with_capacity(text.len() / 3);
        let mut scratch_ids: Vec<u32> = Vec::with_capacity(32);
        let mut sym_scratch: Vec<u32> = Vec::with_capacity(64);
        let mut local_new: HashMap<Box<str>, Arc<[u32]>> = HashMap::new();

        {
            let shared_cache = self
                .piece_cache
                .read()
                .unwrap_or_else(|poison| poison.into_inner());
            let mut cur_spans: Vec<(usize, usize)> = Vec::new();
            let mut next_spans: Vec<(usize, usize)> = Vec::new();
            let mut byte_scratch = String::with_capacity(128);

            for segment in self.split_added_tokens(text) {
                match segment {
                    Segment::TokenId(id) => ids.push(id),
                    Segment::Plain(raw) => {
                        let normalized: Cow<'_, str> = match self.normalizer {
                            NormalizerKind::None => Cow::Borrowed(raw),
                            NormalizerKind::Nfc if raw.is_ascii() => Cow::Borrowed(raw),
                            NormalizerKind::Nfc => Cow::Owned(raw.nfc().collect::<String>()),
                        };
                        if self.can_slice_pre_steps {
                            let (split_steps, final_byte_level) = match self.pre_steps.last() {
                                Some(PreTokenizerStep::ByteLevel { add_prefix_space }) => (
                                    &self.pre_steps[..self.pre_steps.len() - 1],
                                    Some(*add_prefix_space),
                                ),
                                _ => (self.pre_steps.as_slice(), None),
                            };
                            let text_ref = normalized.as_ref();
                            cur_spans.clear();
                            if !text_ref.is_empty() {
                                cur_spans.push((0, text_ref.len()));
                            }
                            for step in split_steps {
                                next_spans.clear();
                                apply_split_step_spans(step, text_ref, &cur_spans, &mut next_spans);
                                std::mem::swap(&mut cur_spans, &mut next_spans);
                            }
                            for &(start, end) in &cur_spans {
                                let slice = &text_ref[start..end];
                                if slice.is_empty() {
                                    continue;
                                }
                                let piece_str: &str =
                                    if let Some(add_prefix_space) = final_byte_level {
                                        byte_scratch.clear();
                                        if add_prefix_space && !slice.starts_with(' ') {
                                            byte_scratch.push(self.byte_to_char[b' ' as usize]);
                                        }
                                        for &b in slice.as_bytes() {
                                            byte_scratch.push(self.byte_to_char[b as usize]);
                                        }
                                        byte_scratch.as_str()
                                    } else {
                                        slice
                                    };
                                self.encode_pre_piece(
                                    piece_str,
                                    &shared_cache,
                                    &mut local_new,
                                    &mut scratch_ids,
                                    &mut sym_scratch,
                                    &mut ids,
                                )?;
                            }
                        } else {
                            let mut pieces = vec![normalized.into_owned()];
                            for step in &self.pre_steps {
                                pieces = apply_pre_step(step, pieces, &self.byte_to_char);
                            }
                            for piece in pieces {
                                if piece.is_empty() {
                                    continue;
                                }
                                self.encode_pre_piece(
                                    &piece,
                                    &shared_cache,
                                    &mut local_new,
                                    &mut scratch_ids,
                                    &mut sym_scratch,
                                    &mut ids,
                                )?;
                            }
                        }
                    }
                }
            }
        }

        if !local_new.is_empty() {
            let mut shared_cache = self
                .piece_cache
                .write()
                .unwrap_or_else(|poison| poison.into_inner());
            if shared_cache.len().saturating_add(local_new.len()) > MAX_PIECE_CACHE_ENTRIES {
                shared_cache.clear();
            }
            for (k, v) in local_new {
                if shared_cache.len() >= MAX_PIECE_CACHE_ENTRIES {
                    break;
                }
                shared_cache.insert(k, v);
            }
        }
        Ok(ids)
    }

    fn encode_pre_piece(
        &self,
        piece: &str,
        shared_cache: &HashMap<Box<str>, Arc<[u32]>>,
        local_new: &mut HashMap<Box<str>, Arc<[u32]>>,
        scratch_ids: &mut Vec<u32>,
        sym_scratch: &mut Vec<u32>,
        ids: &mut Vec<u32>,
    ) -> Result<(), MiniCpm5ChatError> {
        if let Some(&id) = self.vocab.get(piece) {
            ids.push(id);
            return Ok(());
        }
        if let Some(cached) = shared_cache.get(piece) {
            ids.extend_from_slice(cached);
            return Ok(());
        }
        if let Some(cached) = local_new.get(piece) {
            ids.extend_from_slice(cached);
            return Ok(());
        }
        scratch_ids.clear();
        self.bpe_encode_piece(piece, sym_scratch, scratch_ids)?;
        ids.extend_from_slice(scratch_ids);
        if local_new.len() < MAX_PIECE_CACHE_ENTRIES {
            local_new.insert(Box::from(piece), Arc::from(scratch_ids.as_slice()));
        }
        Ok(())
    }

    /// Decode token IDs back to UTF-8 text.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut out = String::new();
        let mut pending_bytes = Vec::new();
        for &id in ids {
            if skip_special_tokens && self.special_by_id.contains_key(&id) {
                continue;
            }
            if let Some(special) = self.special_by_id.get(&id) {
                if !pending_bytes.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&pending_bytes));
                    pending_bytes.clear();
                }
                out.push_str(special);
                continue;
            }
            if let Some(Some(piece)) = self.id_to_piece.get(id as usize) {
                if self.added_tokens.iter().any(|t| t.id == id && !t.special) {
                    if !pending_bytes.is_empty() {
                        out.push_str(&String::from_utf8_lossy(&pending_bytes));
                        pending_bytes.clear();
                    }
                    out.push_str(piece);
                    continue;
                }
                for ch in piece.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        pending_bytes.push(b);
                    } else {
                        if !pending_bytes.is_empty() {
                            out.push_str(&String::from_utf8_lossy(&pending_bytes));
                            pending_bytes.clear();
                        }
                        out.push(ch);
                    }
                }
            }
        }
        if !pending_bytes.is_empty() {
            out.push_str(&String::from_utf8_lossy(&pending_bytes));
        }
        out
    }

    /// Decode a single token piece for incremental streaming.
    pub fn decode_token_bytes(&self, id: u32, skip_special_tokens: bool) -> Vec<u8> {
        if skip_special_tokens && self.special_by_id.contains_key(&id) {
            return Vec::new();
        }
        if let Some(special) = self.special_by_id.get(&id) {
            return special.as_bytes().to_vec();
        }
        if let Some(Some(piece)) = self.id_to_piece.get(id as usize) {
            if self.added_tokens.iter().any(|t| t.id == id && !t.special) {
                return piece.as_bytes().to_vec();
            }
            let mut out = Vec::with_capacity(piece.len());
            for ch in piece.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    out.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
            return out;
        }
        Vec::new()
    }

    fn split_added_tokens<'a>(&self, text: &'a str) -> Vec<Segment<'a>> {
        if self.added_tokens.is_empty() || text.is_empty() {
            return if text.is_empty() {
                Vec::new()
            } else {
                vec![Segment::Plain(text)]
            };
        }
        let bytes = text.as_bytes();
        let mut out = Vec::new();
        let mut cursor = 0usize;
        let mut pos = 0usize;
        while pos < bytes.len() {
            let candidates = &self.added_by_first_byte[bytes[pos] as usize];
            if candidates.is_empty() {
                pos += 1;
                continue;
            }
            // Only match at UTF-8 char boundaries (`text` is valid UTF-8 and every
            // added token starts on a valid UTF-8 leading byte).
            let rest = &text[pos..];
            let mut matched: Option<&AddedToken> = None;
            for &idx in candidates {
                let tok = &self.added_tokens[idx];
                if rest.starts_with(&tok.content) {
                    matched = Some(tok);
                    break;
                }
            }
            let Some(tok) = matched else {
                pos += 1;
                continue;
            };
            let mut start = pos;
            let mut end = pos + tok.content.len();
            if tok.lstrip {
                while start > cursor {
                    let prev = text[cursor..start].chars().next_back();
                    if prev.is_some_and(char::is_whitespace) {
                        start -= prev.unwrap().len_utf8();
                    } else {
                        break;
                    }
                }
            }
            if tok.rstrip {
                while end < text.len() {
                    let next = text[end..].chars().next();
                    if next.is_some_and(char::is_whitespace) {
                        end += next.unwrap().len_utf8();
                    } else {
                        break;
                    }
                }
            }
            if start > cursor {
                out.push(Segment::Plain(&text[cursor..start]));
            }
            out.push(Segment::TokenId(tok.id));
            cursor = end;
            pos = end;
        }
        if cursor < text.len() {
            out.push(Segment::Plain(&text[cursor..]));
        }
        out
    }

    fn bpe_encode_piece(
        &self,
        piece: &str,
        sym_ids: &mut Vec<u32>,
        out: &mut Vec<u32>,
    ) -> Result<(), MiniCpm5ChatError> {
        if let Some(&id) = self.vocab.get(piece) {
            out.push(id);
            return Ok(());
        }
        // Fast allocation-free integer-ID BPE merge path when every single character
        // exists in `char_to_id` (true for all byte-level BPE pieces).
        sym_ids.clear();
        let mut all_mapped = true;
        for ch in piece.chars() {
            if let Some(&id) = self.char_to_id.get(&ch) {
                sym_ids.push(id);
            } else {
                all_mapped = false;
                break;
            }
        }
        if all_mapped {
            while sym_ids.len() >= 2 {
                let mut best_rank = usize::MAX;
                let mut best_idx = None;
                let mut best_merged = 0u32;
                for i in 0..sym_ids.len() - 1 {
                    if let Some(&(rank, merged_id)) =
                        self.merge_by_id.get(&(sym_ids[i], sym_ids[i + 1]))
                    {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = Some(i);
                            best_merged = merged_id;
                        }
                    }
                }
                let Some(idx) = best_idx else {
                    break;
                };
                sym_ids[idx] = best_merged;
                sym_ids.remove(idx + 1);
            }
            out.extend_from_slice(sym_ids);
            return Ok(());
        }
        let mut symbols: Vec<String> = piece.chars().map(|c| c.to_string()).collect();
        while symbols.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_idx = None;
            for i in 0..symbols.len() - 1 {
                if let Some(&rank) = self
                    .merges
                    .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(idx) = best_idx else {
                break;
            };
            let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
            symbols[idx] = merged;
            symbols.remove(idx + 1);
        }
        for sym in symbols {
            if let Some(&id) = self.vocab.get(&sym) {
                out.push(id);
            } else {
                return Err(MiniCpm5ChatError::UnknownPiece(sym));
            }
        }
        Ok(())
    }
}

enum Segment<'a> {
    Plain(&'a str),
    TokenId(u32),
}

fn parse_normalizer(doc: Option<&NormalizerDoc>) -> Result<NormalizerKind, MiniCpm5ChatError> {
    let Some(norm) = doc else {
        return Ok(NormalizerKind::None);
    };
    match norm.kind.as_str() {
        "NFC" => Ok(NormalizerKind::Nfc),
        "Sequence" => {
            let mut kind = NormalizerKind::None;
            for sub in &norm.normalizers {
                if sub.kind == "NFC" {
                    kind = NormalizerKind::Nfc;
                } else {
                    return Err(MiniCpm5ChatError::UnsupportedNormalizer(sub.kind.clone()));
                }
            }
            Ok(kind)
        }
        other => Err(MiniCpm5ChatError::UnsupportedNormalizer(other.to_string())),
    }
}

fn flatten_pre_tokenizer(
    doc: &PreTokenizerDoc,
    out: &mut Vec<PreTokenizerStep>,
) -> Result<(), MiniCpm5ChatError> {
    match doc.kind.as_str() {
        "Sequence" => {
            for sub in &doc.pretokenizers {
                flatten_pre_tokenizer(sub, out)?;
            }
            Ok(())
        }
        "Split" => {
            let behavior = doc.behavior.as_deref().unwrap_or("Isolated");
            if behavior != "Isolated" {
                return Err(MiniCpm5ChatError::UnsupportedPreTokenizer(format!(
                    "Split behavior '{behavior}'"
                )));
            }
            let pat = doc.pattern.as_ref().ok_or_else(|| {
                MiniCpm5ChatError::UnsupportedPreTokenizer("Split missing pattern".into())
            })?;
            if let Some(regex_src) = &pat.regex {
                let regex = Regex::new(regex_src).map_err(|error| {
                    MiniCpm5ChatError::UnsupportedPreTokenizer(format!(
                        "invalid split regex '{regex_src}': {error}"
                    ))
                })?;
                out.push(PreTokenizerStep::SplitRegex {
                    regex,
                    invert: doc.invert,
                });
                Ok(())
            } else if let Some(lit) = &pat.literal {
                out.push(PreTokenizerStep::SplitLiteral(lit.clone()));
                Ok(())
            } else {
                Err(MiniCpm5ChatError::UnsupportedPreTokenizer(
                    "Split pattern has neither Regex nor String".into(),
                ))
            }
        }
        "ByteLevel" => {
            if doc.use_regex {
                let default_pat =
                    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
                let regex = Regex::new(default_pat).map_err(|error| {
                    MiniCpm5ChatError::UnsupportedPreTokenizer(error.to_string())
                })?;
                out.push(PreTokenizerStep::SplitRegex {
                    regex,
                    invert: false,
                });
            }
            out.push(PreTokenizerStep::ByteLevel {
                add_prefix_space: doc.add_prefix_space,
            });
            Ok(())
        }
        other => Err(MiniCpm5ChatError::UnsupportedPreTokenizer(
            other.to_string(),
        )),
    }
}

fn apply_split_step_spans(
    step: &PreTokenizerStep,
    text: &str,
    inputs: &[(usize, usize)],
    next: &mut Vec<(usize, usize)>,
) {
    next.reserve(inputs.len());
    for &(base, end) in inputs {
        if base >= end {
            continue;
        }
        let piece = &text[base..end];
        match step {
            PreTokenizerStep::SplitRegex { regex, invert } => {
                let mut cursor = 0usize;
                for m in regex.find_iter(piece).flatten() {
                    if !invert && m.start() > cursor {
                        next.push((base + cursor, base + m.start()));
                    }
                    next.push((base + m.start(), base + m.end()));
                    cursor = m.end();
                }
                if cursor < piece.len() {
                    next.push((base + cursor, end));
                }
            }
            PreTokenizerStep::SplitLiteral(lit) => {
                if lit.is_empty() {
                    next.push((base, end));
                    continue;
                }
                let mut cursor = 0usize;
                while let Some(rel) = piece[cursor..].find(lit.as_str()) {
                    if rel > 0 {
                        next.push((base + cursor, base + cursor + rel));
                    }
                    next.push((base + cursor + rel, base + cursor + rel + lit.len()));
                    cursor += rel + lit.len();
                }
                if cursor < piece.len() {
                    next.push((base + cursor, end));
                }
            }
            PreTokenizerStep::ByteLevel { .. } => {
                unreachable!("ByteLevel is handled after borrowed split steps");
            }
        }
    }
}

fn apply_pre_step(
    step: &PreTokenizerStep,
    inputs: Vec<String>,
    byte_to_char: &[char; 256],
) -> Vec<String> {
    let mut next = Vec::with_capacity(inputs.len());
    for piece in inputs {
        if piece.is_empty() {
            continue;
        }
        match step {
            PreTokenizerStep::SplitRegex { regex, invert } => {
                let mut cursor = 0usize;
                for m in regex.find_iter(&piece).flatten() {
                    if !invert && m.start() > cursor {
                        next.push(piece[cursor..m.start()].to_string());
                    }
                    next.push(piece[m.start()..m.end()].to_string());
                    cursor = m.end();
                }
                if cursor < piece.len() {
                    next.push(piece[cursor..].to_string());
                }
            }
            PreTokenizerStep::SplitLiteral(lit) => {
                if lit.is_empty() {
                    next.push(piece);
                    continue;
                }
                let mut cursor = 0usize;
                while let Some(rel) = piece[cursor..].find(lit) {
                    if rel > 0 {
                        next.push(piece[cursor..cursor + rel].to_string());
                    }
                    next.push(lit.clone());
                    cursor += rel + lit.len();
                }
                if cursor < piece.len() {
                    next.push(piece[cursor..].to_string());
                }
            }
            PreTokenizerStep::ByteLevel { add_prefix_space } => {
                let mut encoded = String::with_capacity(piece.len() + 1);
                if *add_prefix_space && !piece.starts_with(' ') {
                    encoded.push(byte_to_char[b' ' as usize]);
                }
                for &b in piece.as_bytes() {
                    encoded.push(byte_to_char[b as usize]);
                }
                next.push(encoded);
            }
        }
    }
    next
}

fn gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).expect("valid GPT-2 byte-level unicode scalar");
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    (byte_to_char, char_to_byte)
}

/// One chat message rendered by [`MiniCpm5ChatTemplate`].
#[derive(Debug, Clone, Serialize)]
pub struct MiniCpm5ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<JsonValue>>,
}

/// Options controlling MiniCPM5 prompt rendering.
#[derive(Debug, Clone)]
pub struct MiniCpm5ChatRenderOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: bool,
    pub tools: Vec<JsonValue>,
}

impl Default for MiniCpm5ChatRenderOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: true,
            tools: Vec::new(),
        }
    }
}

/// Compiled MiniCPM5 Jinja chat template.
pub struct MiniCpm5ChatTemplate {
    source: String,
    bos_token: String,
}

impl MiniCpm5ChatTemplate {
    /// Load `chat_template.jinja` (or `tokenizer_config.json`'s `chat_template`)
    /// from `dir`, falling back to [`DEFAULT_CHAT_TEMPLATE`].
    pub fn load_from_dir(dir: &Path) -> Result<Self, MiniCpm5ChatError> {
        let bos_token = TOK_BOS.to_string();
        let jinja_path = dir.join("chat_template.jinja");
        if jinja_path.is_file() {
            let src =
                std::fs::read_to_string(&jinja_path).map_err(|error| MiniCpm5ChatError::Io {
                    path: jinja_path.display().to_string(),
                    reason: error.to_string(),
                })?;
            return Self::new(src, bos_token);
        }

        let tok_cfg_path = dir.join("tokenizer_config.json");
        if tok_cfg_path.is_file() {
            if let Ok(raw) = std::fs::read_to_string(&tok_cfg_path) {
                if let Ok(doc) = serde_json::from_str::<JsonValue>(&raw) {
                    if let Some(tpl) = doc.get("chat_template").and_then(JsonValue::as_str) {
                        return Self::new(tpl.to_string(), bos_token);
                    }
                }
            }
        }

        Self::new(DEFAULT_CHAT_TEMPLATE.to_string(), bos_token)
    }

    /// Compile an explicit Jinja chat template string.
    pub fn new(source: String, bos_token: String) -> Result<Self, MiniCpm5ChatError> {
        let mut env = build_env();
        env.add_template("chat", &source)
            .map_err(|error| MiniCpm5ChatError::TemplateCompile(error.to_string()))?;
        Ok(Self { source, bos_token })
    }

    /// Render a conversation into the prompt text expected by MiniCPM5.
    pub fn render(
        &self,
        messages: &[MiniCpm5ChatMessage],
        options: &MiniCpm5ChatRenderOptions,
    ) -> Result<String, MiniCpm5ChatError> {
        let mut env = build_env();
        env.add_template("chat", &self.source)
            .map_err(|error| MiniCpm5ChatError::TemplateCompile(error.to_string()))?;
        let tmpl = env
            .get_template("chat")
            .map_err(|error| MiniCpm5ChatError::TemplateRender(error.to_string()))?;

        let ctx = minijinja::context! {
            messages => messages,
            tools => options.tools,
            add_generation_prompt => options.add_generation_prompt,
            enable_thinking => options.enable_thinking,
            bos_token => self.bos_token,
            eos_token => TOK_EOS,
        };
        tmpl.render(ctx)
            .map_err(|error| MiniCpm5ChatError::TemplateRender(error.to_string()))
    }
}

fn build_env<'a>() -> Environment<'a> {
    let mut env = Environment::new();
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_filter("tojson", tojson_filter);
    env.add_function("raise_exception", raise_exception);
    env
}

fn tojson_filter(value: Value, kwargs: Kwargs) -> Result<String, Error> {
    let _ensure_ascii: Option<bool> = kwargs.get("ensure_ascii").ok();
    let indent: Option<usize> = kwargs.get("indent").ok();
    let json_val = serde_json::to_value(&value)
        .map_err(|error| Error::new(ErrorKind::InvalidOperation, error.to_string()))?;
    if indent.is_some() {
        serde_json::to_string_pretty(&json_val)
            .map_err(|error| Error::new(ErrorKind::InvalidOperation, error.to_string()))
    } else {
        serde_json::to_string(&json_val)
            .map_err(|error| Error::new(ErrorKind::InvalidOperation, error.to_string()))
    }
}

fn raise_exception(message: String) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, message))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn renders_default_template_with_thinking_tools_and_cdata() {
        let tpl = MiniCpm5ChatTemplate::new(DEFAULT_CHAT_TEMPLATE.to_string(), TOK_BOS.to_string())
            .unwrap();
        let messages = vec![
            MiniCpm5ChatMessage {
                role: "user".into(),
                content: "Check weather".into(),
                reasoning_content: None,
                tool_calls: None,
            },
            MiniCpm5ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                reasoning_content: Some("Need weather tool".into()),
                tool_calls: Some(vec![json!({
                    "function": {
                        "name": "get_weather",
                        "arguments": {
                            "city": "Beijing",
                            "note": "line1\nline2"
                        }
                    }
                })]),
            },
            MiniCpm5ChatMessage {
                role: "tool".into(),
                content: "{\"temp\":22}".into(),
                reasoning_content: None,
                tool_calls: None,
            },
        ];
        let rendered = tpl
            .render(
                &messages,
                &MiniCpm5ChatRenderOptions {
                    add_generation_prompt: true,
                    enable_thinking: true,
                    tools: vec![json!({
                        "type": "function",
                        "function": {"name": "get_weather", "parameters": {"type": "object"}}
                    })],
                },
            )
            .unwrap();
        assert!(rendered.starts_with("<s><|im_start|>system\n# Tools"));
        assert!(rendered.contains("<function name=\"get_weather\"><param name=\"city\">Beijing</param><param name=\"note\"><![CDATA[line1\nline2]]></param></function>"));
        assert!(rendered.contains("<tool_response>\n{\"temp\":22}\n</tool_response>"));
        assert!(rendered.ends_with("<|im_start|>assistant\n<think>\n"));

        let no_think = tpl
            .render(
                &messages[..1],
                &MiniCpm5ChatRenderOptions {
                    add_generation_prompt: true,
                    enable_thinking: false,
                    tools: Vec::new(),
                },
            )
            .unwrap();
        assert!(no_think.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn bpe_tokenizer_handles_added_tokens_and_roundtrip() {
        let tok_json = json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 0, "content": "<s>", "special": true, "normalized": false},
                {"id": 1, "content": "</s>", "special": true, "normalized": false},
                {"id": 8, "content": "<think>", "special": false, "normalized": false},
                {"id": 9, "content": "</think>", "special": false, "normalized": false},
                {"id": 10, "content": "<unused_0>", "special": false, "normalized": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": "\\p{N}{1,3}"}, "behavior": "Isolated", "invert": false},
                    {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}
                ]
            },
            "model": {
                "type": "BPE",
                "vocab": {
                    "<s>": 0, "</s>": 1, "h": 2, "i": 3, "hi": 4, "1": 5, "2": 6, "3": 7,
                    "<think>": 8, "</think>": 9, "<unused_0>": 10
                },
                "merges": [["h", "i"]]
            }
        });
        let tok = MiniCpm5Tokenizer::from_json_str(&tok_json.to_string(), "inline").unwrap();
        let ids = tok.encode("<s><think>hi123</think>").unwrap();
        assert_eq!(ids, vec![0, 8, 4, 5, 6, 7, 9]);
        assert_eq!(tok.decode(&ids, false), "<s><think>hi123</think>");
        assert_eq!(tok.decode(&ids, true), "<think>hi123</think>");
    }

    #[test]
    fn bpe_tokenizer_handles_many_added_tokens_lstrip_rstrip_and_long_prompts_fast() {
        let mut added = vec![
            json!({"id": 0, "content": "<s>", "special": true, "normalized": false}),
            json!({"id": 1, "content": "<|im_start|>", "special": true, "normalized": false}),
            json!({"id": 2, "content": "<|im_end|>", "special": true, "normalized": false}),
            json!({"id": 3, "content": "<|im_start|>extra", "special": true, "normalized": false}),
            json!({"id": 4, "content": "<STRIP>", "special": false, "normalized": false, "lstrip": true, "rstrip": true}),
        ];
        let mut vocab = serde_json::Map::new();
        for (k, v) in [
            ("<s>", 0u64),
            ("<|im_start|>", 1),
            ("<|im_end|>", 2),
            ("<|im_start|>extra", 3),
            ("<STRIP>", 4),
            ("h", 5),
            ("i", 6),
            ("hi", 7),
            ("Ġ", 8),
        ] {
            vocab.insert(k.to_string(), json!(v));
        }
        for k in 0..512u64 {
            let name = format!("<|unused_{k:03}|>");
            let id = 100 + k;
            added.push(json!({"id": id, "content": name, "special": true, "normalized": false}));
            vocab.insert(name, json!(id));
        }
        let tok_json = json!({
            "version": "1.0",
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": [["h", "i"]]
            }
        });
        let tok = MiniCpm5Tokenizer::from_json_str(&tok_json.to_string(), "inline").unwrap();
        // Longest-first match at same position + lstrip/rstrip whitespace trimming.
        let ids = tok
            .encode("<|im_start|>extra hi  <STRIP>  hi<|im_end|>")
            .unwrap();
        assert_eq!(ids, vec![3, 8, 7, 4, 7, 2]);

        // Linear scaling with 517 added tokens across 200 turns (~250 KB prompt) must stay fast.
        let turn = "<|im_start|>hi hi hi hi hi hi hi hi hi hi hi hi hi hi hi hi<|im_end|>";
        let big = turn.repeat(400);
        let t0 = std::time::Instant::now();
        let big_ids = tok.encode(&big).unwrap();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        assert_eq!(big_ids.len(), 400 * (1 + 1 + 15 * 2 + 1));
        assert!(
            elapsed_ms < 500.0,
            "encoding 517-added-token 400-turn prompt took {elapsed_ms:.1} ms (expected < 500 ms)"
        );
    }

    /// Reference implementation mirroring the original heap-allocating encoder
    /// to verify 100% bit-for-bit token ID equivalence of the zero-copy fast path.
    fn encode_reference(tok: &MiniCpm5Tokenizer, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut sym_scratch = Vec::new();
        let mut out_scratch = Vec::new();
        for segment in tok.split_added_tokens(text) {
            match segment {
                Segment::TokenId(id) => ids.push(id),
                Segment::Plain(raw) => {
                    let normalized = match tok.normalizer {
                        NormalizerKind::None => raw.to_string(),
                        NormalizerKind::Nfc => raw.nfc().collect::<String>(),
                    };
                    let mut pieces = vec![normalized];
                    for step in &tok.pre_steps {
                        pieces = apply_pre_step(step, pieces, &tok.byte_to_char);
                    }
                    for piece in pieces {
                        if piece.is_empty() {
                            continue;
                        }
                        if let Some(&id) = tok.vocab.get(&piece) {
                            ids.push(id);
                            continue;
                        }
                        out_scratch.clear();
                        tok.bpe_encode_piece(&piece, &mut sym_scratch, &mut out_scratch)
                            .unwrap();
                        ids.extend_from_slice(&out_scratch);
                    }
                }
            }
        }
        ids
    }

    #[test]
    fn fast_zero_copy_encode_matches_reference_bit_for_bit_across_unicode_numbers_and_50k_code() {
        let (byte_to_char, _) = gpt2_byte_tables();
        let mut vocab = serde_json::Map::new();
        for (byte, &ch) in byte_to_char.iter().enumerate() {
            vocab.insert(ch.to_string(), json!(byte as u64));
        }
        let mut next_id = 256u64;
        let mut merges: Vec<[String; 2]> = Vec::new();
        let mut add_merge = |a: &str, b: &str| {
            let merged = format!("{a}{b}");
            vocab.insert(merged, json!(next_id));
            next_id += 1;
            merges.push([a.to_string(), b.to_string()]);
        };
        add_merge("f", "n");
        add_merge("l", "e");
        add_merge("le", "t");
        add_merge("r", "e");
        add_merge("re", "t");
        add_merge("Ġ", "fn");
        add_merge("Ġ", "let");
        add_merge("1", "2");
        add_merge("12", "3");
        add_merge("Ġ", "Ġ");

        let bos_id = next_id;
        vocab.insert("<s>".into(), json!(bos_id));
        next_id += 1;
        let im_start_id = next_id;
        vocab.insert("<|im_start|>".into(), json!(im_start_id));
        next_id += 1;
        let im_end_id = next_id;
        vocab.insert("<|im_end|>".into(), json!(im_end_id));

        // 3-stage Sequence matching MiniCPM5's tokenizer.json:
        // Split("\p{N}{1,3}") -> Split(fancy_regex with negative lookahead) -> ByteLevel.
        let tok_json = json!({
            "version": "1.0",
            "added_tokens": [
                {"id": bos_id, "content": "<s>", "special": true, "normalized": false},
                {"id": im_start_id, "content": "<|im_start|>", "special": true, "normalized": false},
                {"id": im_end_id, "content": "<|im_end|>", "special": true, "normalized": false}
            ],
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": {"Regex": "\\p{N}{1,3}"},
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "Split",
                        "pattern": {"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
                        "behavior": "Isolated",
                        "invert": false
                    },
                    {
                        "type": "ByteLevel",
                        "add_prefix_space": false,
                        "use_regex": false
                    }
                ]
            },
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": merges
            }
        });
        let tok = MiniCpm5Tokenizer::from_json_str(&tok_json.to_string(), "inline").unwrap();
        assert!(tok.can_slice_pre_steps);

        // 1. Edge cases: ASCII, multi-byte UTF-8 / CJK, decomposed NFC (e + combining acute),
        //    1-6 digit numbers, whitespace/newline clusters with negative lookahead `(?!\S)`,
        //    and interleaved special tokens.
        let cases = [
            "<s><|im_start|>user\nHello, world! 1 12 123 1234 12345 123456<|im_end|>",
            "   \n\n   \t  fn let ret   \r\n   foo   bar   ",
            "中文测试：你好世界！Café vs Cafe\u{0301} — 🚀 987654321",
            "{\"key\": \"value\", \"nums\": [0, 42, 123456], \"nested\": {\"a\": true}}\n\n   ",
        ];
        for case in cases {
            let expected = encode_reference(&tok, case);
            let got_cold = tok.encode(case).unwrap();
            let got_warm = tok.encode(case).unwrap();
            assert_eq!(got_cold, expected, "cold fast encode mismatch for {case:?}");
            assert_eq!(
                got_warm, expected,
                "warm cached encode mismatch for {case:?}"
            );
        }

        // 2. Synthetic ~50K-token code prompt: verify bit-for-bit parity and cache reuse.
        let snippet = "fn step_123456(x: usize) -> usize { let ret = x + 42;   \n    ret }\n";
        let code_prompt = format!("<s><|im_start|>user\n{}<|im_end|>", snippet.repeat(1200));
        let expected_50k = encode_reference(&tok, &code_prompt);
        assert!(
            expected_50k.len() >= 50_000,
            "expected >= 50K tokens, got {}",
            expected_50k.len()
        );
        let got_50k_1 = tok.encode(&code_prompt).unwrap();
        let got_50k_2 = tok.encode(&code_prompt).unwrap();
        assert_eq!(got_50k_1, expected_50k);
        assert_eq!(got_50k_2, expected_50k);
    }
}
