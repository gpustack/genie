#![forbid(unsafe_code)]

//! Byte-level BPE tokenizer (`tokenizer.json`), `minijinja` chat template
//! framing (`chat_template.jinja`), and Hy4 special/multimodal token helpers.

use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use fancy_regex::Regex;
use minijinja::value::{Kwargs, Value};
use minijinja::{Environment, Error, ErrorKind};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use unicode_normalization::UnicodeNormalization;

/// Hy4 special token strings matching `tokenizer.json` and `chat_template.jinja`.
pub const TOK_HY_START: &str = "<｜hy_start:opensource｜>";
pub const TOK_HY_MIDDLE: &str = "<｜hy_middle:opensource｜>";
pub const TOK_HY_PAD: &str = "<｜hy_pad:opensource｜>";
pub const TOK_HY_END: &str = "<｜hy_end:opensource｜>";
pub const TOK_DFLY_MASK: &str = "<｜hy_place▁holder▁no▁120009｜>";
pub const TOK_THINK_BEGIN: &str = "<think:opensource>";
pub const TOK_THINK_END: &str = "</think:opensource>";
pub const TOK_TOOL_CALL_BEGIN: &str = "<tool_call:opensource>";
pub const TOK_TOOL_CALL_END: &str = "</tool_call:opensource>";
pub const TOK_TOOL_CALLS_BEGIN: &str = "<tool_calls:opensource>";
pub const TOK_TOOL_CALLS_END: &str = "</tool_calls:opensource>";
pub const TOK_TOOL_RESPONSE_BEGIN: &str = "<tool_response:opensource>";
pub const TOK_TOOL_RESPONSE_END: &str = "</tool_response:opensource>";
pub const TOK_REASONING_MODE: &str = "<｜reasoning_mode:opensource｜>";
pub const TOK_ARG_KEY_BEGIN: &str = "<arg_key:opensource>";
pub const TOK_ARG_KEY_END: &str = "</arg_key:opensource>";
pub const TOK_ARG_VALUE_BEGIN: &str = "<arg_value:opensource>";
pub const TOK_ARG_VALUE_END: &str = "</arg_value:opensource>";
pub const TOK_IMAGE_START: &str = "<｜hy_image▁start:opensource｜>";
pub const TOK_IMAGE_END: &str = "<｜hy_image▁end:opensource｜>";
pub const TOK_IMAGE_PAD: &str = "<｜hy_image▁pad:opensource｜>";
pub const TOK_IMAGE_NEWLINE: &str = "<｜hy_image▁newline:opensource｜>";
pub const TOK_VIDEO_START: &str = "<｜hy_video▁start:opensource｜>";
pub const TOK_VIDEO_END: &str = "<｜hy_video▁end:opensource｜>";
pub const TOK_VIDEO_PAD: &str = "<｜hy_video▁pad:opensource｜>";

/// Canonical single-image seed marker emitted by `chat_template.jinja`.
pub const IMAGE_SEED_BLOCK: &str =
    "<｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>";

/// Errors returned by [`Hy4Tokenizer`] or [`Hy4ChatTemplate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatError {
    Io { path: String, reason: String },
    Json { path: String, reason: String },
    UnsupportedModel(String),
    UnsupportedPreTokenizer(String),
    UnsupportedNormalizer(String),
    UnsupportedAddedToken(String),
    UnknownPiece(String),
    TemplateCompile(String),
    TemplateRender(String),
    ImagePlaceholderMismatch { expected: usize, found: usize },
}

impl fmt::Display for ChatError {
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
            Self::UnsupportedAddedToken(tok) => {
                write!(formatter, "unsupported normalized added token '{tok}'")
            }
            Self::UnknownPiece(piece) => write!(formatter, "unknown vocabulary piece '{piece}'"),
            Self::TemplateCompile(reason) => {
                write!(formatter, "cannot compile chat_template.jinja: {reason}")
            }
            Self::TemplateRender(reason) => {
                write!(formatter, "chat template render failed: {reason}")
            }
            Self::ImagePlaceholderMismatch { expected, found } => write!(
                formatter,
                "image placeholder mismatch: expected {expected} slots, found {found}"
            ),
        }
    }
}

impl std::error::Error for ChatError {}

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
    normalized: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PreTokenizerDoc {
    Split {
        #[serde(rename = "type")]
        kind: String,
        pattern: SplitPatternDoc,
        #[serde(default = "default_isolated")]
        behavior: String,
    },
    Sequence {
        #[serde(rename = "type")]
        kind: String,
        pretokenizers: Vec<PreTokenizerStepDoc>,
    },
    Unknown {
        #[serde(rename = "type")]
        kind: String,
    },
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PreTokenizerStepDoc {
    Split {
        #[serde(rename = "type")]
        kind: String,
        pattern: SplitPatternDoc,
        #[serde(default = "default_isolated")]
        behavior: String,
    },
    ByteLevel {
        #[serde(rename = "type")]
        kind: String,
    },
    Unknown {
        #[serde(rename = "type")]
        kind: String,
    },
}

fn default_isolated() -> String {
    "Isolated".to_string()
}

#[derive(Deserialize)]
struct SplitPatternDoc {
    #[serde(rename = "Regex")]
    regex: String,
}

#[derive(Deserialize)]
struct BpeModelDoc {
    #[serde(rename = "type")]
    kind: String,
    vocab: HashMap<String, u32>,
    merges: Vec<MergeDoc>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MergeDoc {
    Pair(String),
    Split([String; 2]),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NormalizerKind {
    None,
    Nfc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SplitBehavior {
    Isolated,
    Removed,
}

struct SplitStep {
    regex: Regex,
    behavior: SplitBehavior,
}

enum Segment<'a> {
    Added(u32),
    Plain(&'a str),
}

fn parse_normalizer(doc: Option<&NormalizerDoc>) -> Result<NormalizerKind, ChatError> {
    let Some(norm) = doc else {
        return Ok(NormalizerKind::None);
    };
    match norm.kind.as_str() {
        "None" => Ok(NormalizerKind::None),
        "NFC" => Ok(NormalizerKind::Nfc),
        "Sequence" => {
            if norm.normalizers.is_empty() {
                Ok(NormalizerKind::None)
            } else if norm.normalizers.len() == 1 {
                parse_normalizer(Some(&norm.normalizers[0]))
            } else {
                Err(ChatError::UnsupportedNormalizer("Sequence(>1)".to_string()))
            }
        }
        other => Err(ChatError::UnsupportedNormalizer(other.to_string())),
    }
}

fn compile_split_step(pattern: &str, behavior: &str) -> Result<SplitStep, ChatError> {
    let behavior = match behavior {
        "Isolated" => SplitBehavior::Isolated,
        "Removed" => SplitBehavior::Removed,
        other => {
            return Err(ChatError::UnsupportedPreTokenizer(format!(
                "Split behavior '{other}'"
            )));
        }
    };
    let regex = Regex::new(pattern).map_err(|err| ChatError::Json {
        path: "tokenizer.json".to_string(),
        reason: format!("invalid split regex '{pattern}': {err}"),
    })?;
    Ok(SplitStep { regex, behavior })
}

fn parse_pre_tokenizer(doc: &PreTokenizerDoc) -> Result<Vec<SplitStep>, ChatError> {
    match doc {
        PreTokenizerDoc::Split {
            kind,
            pattern,
            behavior,
        } if kind == "Split" => Ok(vec![compile_split_step(&pattern.regex, behavior)?]),
        PreTokenizerDoc::Sequence {
            kind,
            pretokenizers,
        } if kind == "Sequence" => {
            let mut steps = Vec::new();
            for step in pretokenizers {
                match step {
                    PreTokenizerStepDoc::Split {
                        kind,
                        pattern,
                        behavior,
                    } if kind == "Split" => {
                        steps.push(compile_split_step(&pattern.regex, behavior)?);
                    }
                    PreTokenizerStepDoc::ByteLevel { kind } if kind == "ByteLevel" => {}
                    PreTokenizerStepDoc::Split { kind, .. }
                    | PreTokenizerStepDoc::ByteLevel { kind }
                    | PreTokenizerStepDoc::Unknown { kind } => {
                        return Err(ChatError::UnsupportedPreTokenizer(kind.clone()));
                    }
                }
            }
            if steps.is_empty() {
                return Err(ChatError::UnsupportedPreTokenizer(
                    "Sequence with no Split steps".to_string(),
                ));
            }
            Ok(steps)
        }
        PreTokenizerDoc::Split { kind, .. }
        | PreTokenizerDoc::Sequence { kind, .. }
        | PreTokenizerDoc::Unknown { kind } => {
            Err(ChatError::UnsupportedPreTokenizer(kind.clone()))
        }
    }
}

fn split_pair(text: &str) -> (String, String) {
    match text.split_once(' ') {
        Some((left, right)) => (left.to_string(), right.to_string()),
        None => (text.to_string(), String::new()),
    }
}

fn pieces_by_id(vocab: &HashMap<String, u32>) -> Vec<Option<Box<str>>> {
    let bound = vocab.len().saturating_mul(4).saturating_add(1024);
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
    pieces
}

fn byte_alphabet() -> ([char; 256], HashMap<char, u8>) {
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut assigned = [false; 256];

    for byte in 0x21..=0x7Eu8 {
        byte_to_char[byte as usize] = byte as char;
        assigned[byte as usize] = true;
    }
    for byte in 0xA1..=0xACu8 {
        byte_to_char[byte as usize] = byte as char;
        assigned[byte as usize] = true;
    }
    for byte in 0xAE..=0xFFu8 {
        byte_to_char[byte as usize] = byte as char;
        assigned[byte as usize] = true;
    }

    let mut next = 256u32;
    for byte in 0..256usize {
        if !assigned[byte] {
            byte_to_char[byte] = char::from_u32(next).expect("valid Unicode scalar");
            next += 1;
        }
    }
    for (byte, &ch) in byte_to_char.iter().enumerate() {
        char_to_byte.insert(ch, byte as u8);
    }
    (byte_to_char, char_to_byte)
}

/// Byte-level BPE tokenizer loaded from `Hy4-flash`'s `tokenizer.json`.
pub struct Hy4Tokenizer {
    vocab: HashMap<String, u32>,
    pieces: Vec<Option<Box<str>>>,
    ranks: HashMap<(String, String), u32>,
    added: HashMap<String, u32>,
    scan: Vec<(String, u32)>,
    starts: [bool; 256],
    split_steps: Vec<SplitStep>,
    byte_to_char: Box<[char; 256]>,
    char_to_byte: HashMap<char, u8>,
    normalizer: NormalizerKind,
}

impl Hy4Tokenizer {
    /// Load `tokenizer.json` from disk.
    pub fn from_file(path: &Path) -> Result<Self, ChatError> {
        let doc = std::fs::read_to_string(path).map_err(|err| ChatError::Io {
            path: path.display().to_string(),
            reason: err.to_string(),
        })?;
        Self::from_json(&doc)
    }

    /// Parse `tokenizer.json` from JSON text.
    pub fn from_json(document: &str) -> Result<Self, ChatError> {
        let parsed: TokenizerDoc =
            serde_json::from_str(document).map_err(|err| ChatError::Json {
                path: "tokenizer.json".to_string(),
                reason: err.to_string(),
            })?;
        if parsed.model.kind != "BPE" {
            return Err(ChatError::UnsupportedModel(parsed.model.kind));
        }

        let normalizer = parse_normalizer(parsed.normalizer.as_ref())?;
        let split_steps = parse_pre_tokenizer(&parsed.pre_tokenizer)?;

        let mut ranks = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, merge) in parsed.model.merges.iter().enumerate() {
            let (left, right) = match merge {
                MergeDoc::Pair(text) => split_pair(text),
                MergeDoc::Split(pair) => (pair[0].clone(), pair[1].clone()),
            };
            ranks.insert((left, right), rank as u32);
        }

        if let Some(tok) = parsed.added_tokens.iter().find(|t| t.normalized) {
            return Err(ChatError::UnsupportedAddedToken(tok.content.clone()));
        }
        let added: HashMap<String, u32> = parsed
            .added_tokens
            .iter()
            .map(|t| (t.content.clone(), t.id))
            .collect();
        let mut scan: Vec<(String, u32)> = added
            .iter()
            .filter(|(c, _)| !c.is_empty())
            .map(|(c, &id)| (c.clone(), id))
            .collect();
        scan.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.0.cmp(&b.0)));

        let mut starts = [false; 256];
        for (content, _) in &scan {
            if let Some(&first) = content.as_bytes().first() {
                starts[first as usize] = true;
            }
        }

        let (byte_to_char, char_to_byte) = byte_alphabet();
        Ok(Self {
            pieces: pieces_by_id(&parsed.model.vocab),
            vocab: parsed.model.vocab,
            ranks,
            added,
            scan,
            starts,
            split_steps,
            byte_to_char: Box::new(byte_to_char),
            char_to_byte,
            normalizer,
        })
    }

    pub fn len(&self) -> usize {
        self.vocab.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vocab.is_empty()
    }

    /// Look up the token ID for a special/added token or vocabulary piece.
    pub fn id_of(&self, content: &str) -> Option<u32> {
        self.added
            .get(content)
            .or_else(|| self.vocab.get(content))
            .copied()
    }

    /// Encode `text` into token IDs, matching special/added tokens before
    /// running normalization, multi-step `Split` pre-tokenization, and BPE merges.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, ChatError> {
        let mut tokens = Vec::new();
        let mut plain = String::new();
        for seg in self.segments(text) {
            match seg {
                Segment::Added(id) => {
                    self.encode_plain(&mut tokens, std::mem::take(&mut plain))?;
                    tokens.push(id);
                }
                Segment::Plain(part) => plain.push_str(part),
            }
        }
        self.encode_plain(&mut tokens, plain)?;
        Ok(tokens)
    }

    fn segments<'a>(&self, text: &'a str) -> Vec<Segment<'a>> {
        let bytes = text.as_bytes();
        let mut out = Vec::new();
        let mut start = 0usize;
        let mut idx = 0usize;
        while idx < bytes.len() {
            if !self.starts[bytes[idx] as usize] {
                idx += 1;
                continue;
            }
            let rest = &text[idx..];
            let Some((content, id)) = self.scan.iter().find(|(c, _)| rest.starts_with(c)) else {
                idx += 1;
                continue;
            };
            if start < idx {
                out.push(Segment::Plain(&text[start..idx]));
            }
            out.push(Segment::Added(*id));
            idx += content.len();
            start = idx;
        }
        if start < bytes.len() {
            out.push(Segment::Plain(&text[start..]));
        }
        out
    }

    fn encode_plain(&self, tokens: &mut Vec<u32>, text: String) -> Result<(), ChatError> {
        if text.is_empty() {
            return Ok(());
        }
        let normalized = match self.normalizer {
            NormalizerKind::Nfc => text.nfc().collect(),
            NormalizerKind::None => text,
        };
        let mut pieces: Vec<&str> = vec![normalized.as_str()];
        for step in &self.split_steps {
            let mut next_pieces = Vec::new();
            for chunk in pieces {
                let mut cursor = 0usize;
                for m in step.regex.find_iter(chunk) {
                    let matched = m.map_err(|err| ChatError::Json {
                        path: "tokenizer.json".to_string(),
                        reason: format!("pre-tokenizer split failed: {err}"),
                    })?;
                    if matched.start() > cursor {
                        next_pieces.push(&chunk[cursor..matched.start()]);
                    }
                    if step.behavior == SplitBehavior::Isolated && !matched.as_str().is_empty() {
                        next_pieces.push(matched.as_str());
                    }
                    cursor = matched.end();
                }
                if cursor < chunk.len() {
                    next_pieces.push(&chunk[cursor..]);
                }
            }
            pieces = next_pieces;
        }

        for word in pieces {
            if word.is_empty() {
                continue;
            }
            for bpe_piece in self.bpe(word) {
                let id = self
                    .vocab
                    .get(&bpe_piece)
                    .copied()
                    .ok_or(ChatError::UnknownPiece(bpe_piece))?;
                tokens.push(id);
            }
        }
        Ok(())
    }

    fn bpe(&self, word: &str) -> Vec<String> {
        let mut parts: Vec<String> = word
            .bytes()
            .map(|b| self.byte_to_char[b as usize].to_string())
            .collect();
        while let Some(best) = parts
            .windows(2)
            .filter_map(|pair| {
                self.ranks
                    .get(&(pair[0].clone(), pair[1].clone()))
                    .map(|&rank| (rank, pair[0].clone(), pair[1].clone()))
            })
            .min_by_key(|(rank, _, _)| *rank)
        {
            let (_, left, right) = best;
            let mut merged = Vec::with_capacity(parts.len());
            let mut i = 0usize;
            while i < parts.len() {
                if i + 1 < parts.len() && parts[i] == left && parts[i + 1] == right {
                    merged.push(format!("{left}{right}"));
                    i += 2;
                } else {
                    merged.push(std::mem::take(&mut parts[i]));
                    i += 1;
                }
            }
            parts = merged;
            if parts.len() == 1 {
                break;
            }
        }
        parts
    }

    /// Decode token IDs back into raw bytes.
    pub fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, ChatError> {
        let mut bytes = Vec::new();
        for &token in tokens {
            let piece = match self.pieces.get(token as usize).and_then(|p| p.as_deref()) {
                Some(p) => p,
                None => self
                    .added
                    .iter()
                    .find(|(_, &id)| id == token)
                    .map(|(p, _)| p.as_str())
                    .or_else(|| {
                        self.vocab
                            .iter()
                            .find(|(_, &id)| id == token)
                            .map(|(p, _)| p.as_str())
                    })
                    .ok_or_else(|| ChatError::UnknownPiece(token.to_string()))?,
            };
            if self.added.get(piece).copied() == Some(token) {
                bytes.extend_from_slice(piece.as_bytes());
                continue;
            }
            for sym in piece.chars() {
                match self.char_to_byte.get(&sym) {
                    Some(&b) => bytes.push(b),
                    None => bytes.extend_from_slice(sym.encode_utf8(&mut [0u8; 4]).as_bytes()),
                }
            }
        }
        Ok(bytes)
    }

    /// Decode token IDs into lossy UTF-8 text.
    pub fn decode(&self, tokens: &[u32]) -> Result<String, ChatError> {
        let bytes = self.decode_bytes(tokens)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

struct PythonSeparators;

impl serde_json::ser::Formatter for PythonSeparators {
    fn begin_array_value<W>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        if !first {
            writer.write_all(b", ")
        } else {
            Ok(())
        }
    }

    fn begin_object_key<W>(&mut self, writer: &mut W, first: bool) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        if !first {
            writer.write_all(b", ")
        } else {
            Ok(())
        }
    }

    fn begin_object_value<W>(&mut self, writer: &mut W) -> std::io::Result<()>
    where
        W: ?Sized + std::io::Write,
    {
        writer.write_all(b": ")
    }
}

fn escape_non_ascii_json(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        if ch.is_ascii() {
            out.push(ch);
        } else {
            let code = ch as u32;
            if code <= 0xFFFF {
                out.push_str(&format!("\\u{code:04x}"));
            } else {
                let adj = code - 0x10000;
                let hi = 0xD800 + (adj >> 10);
                let lo = 0xDC00 + (adj & 0x3FF);
                out.push_str(&format!("\\u{hi:04x}\\u{lo:04x}"));
            }
        }
    }
    out
}

fn raise_exception(message: &str) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, message.to_string()))
}

fn tojson_filter(value: &Value, kwargs: Kwargs) -> Result<Value, Error> {
    let ensure_ascii: bool = kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(true);
    kwargs.assert_all_used()?;

    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, PythonSeparators);
    value
        .serialize(&mut ser)
        .map_err(|err| Error::new(ErrorKind::InvalidOperation, err.to_string()))?;
    let json_text = String::from_utf8(buf)
        .map_err(|err| Error::new(ErrorKind::InvalidOperation, err.to_string()))?;
    let final_text = if ensure_ascii {
        escape_non_ascii_json(&json_text)
    } else {
        json_text
    };
    Ok(Value::from(final_text))
}

/// One chat message rendered through [`Hy4ChatTemplate`].
#[derive(Debug, Clone, Serialize)]
pub struct Hy4ChatMessage {
    pub role: String,
    pub content: JsonValue,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<JsonValue>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

/// Options controlling `chat_template.jinja` evaluation for `Hy4-flash`.
#[derive(Debug, Clone, Default)]
pub struct Hy4ChatRenderOptions {
    pub tools: Vec<JsonValue>,
    pub add_generation_prompt: bool,
    pub reasoning_effort: Option<String>,
    pub preserved_thinking: Option<bool>,
    pub add_vision_id: Option<bool>,
}

/// Spatial grid dimensions for one image placeholder expansion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hy4ImagePlaceholderGrid {
    pub merged_height: usize,
    pub merged_width: usize,
    pub include_newline: bool,
}

impl Hy4ImagePlaceholderGrid {
    /// Expand into `<｜hy_image▁start:opensource｜> ... <｜hy_image▁end:opensource｜>`.
    pub fn format_tokens(&self) -> String {
        let mut out = String::from(TOK_IMAGE_START);
        for _ in 0..self.merged_height {
            for _ in 0..self.merged_width {
                out.push_str(TOK_IMAGE_PAD);
            }
            if self.include_newline {
                out.push_str(TOK_IMAGE_NEWLINE);
            }
        }
        out.push_str(TOK_IMAGE_END);
        out
    }
}

/// Expand each [`IMAGE_SEED_BLOCK`] in `rendered` with the corresponding visual grid.
pub fn expand_image_placeholders(
    rendered: &str,
    grids: &[Hy4ImagePlaceholderGrid],
) -> Result<String, ChatError> {
    let found = rendered.matches(IMAGE_SEED_BLOCK).count();
    if found != grids.len() {
        return Err(ChatError::ImagePlaceholderMismatch {
            expected: grids.len(),
            found,
        });
    }
    if grids.is_empty() {
        return Ok(rendered.to_string());
    }
    let mut out = String::with_capacity(rendered.len() + grids.len() * 256);
    let mut rest = rendered;
    for grid in grids {
        let (head, tail) = rest
            .split_once(IMAGE_SEED_BLOCK)
            .expect("verified match count");
        out.push_str(head);
        out.push_str(&grid.format_tokens());
        rest = tail;
    }
    out.push_str(rest);
    Ok(out)
}

/// Compiled `Hy4-flash` `chat_template.jinja` renderer backed by `minijinja`.
pub struct Hy4ChatTemplate {
    env: Environment<'static>,
}

impl Hy4ChatTemplate {
    /// Compile a Jinja template source string.
    pub fn from_jinja(source: &str) -> Result<Self, ChatError> {
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", raise_exception);
        env.add_filter("tojson", tojson_filter);
        env.add_template_owned("chat", source.to_string())
            .map_err(|err| ChatError::TemplateCompile(err.to_string()))?;
        Ok(Self { env })
    }

    /// Load `chat_template.jinja` (or `tokenizer_config.json["chat_template"]`) from `directory`.
    pub fn open_directory(directory: &Path) -> Result<Self, ChatError> {
        let jinja_path = directory.join("chat_template.jinja");
        if jinja_path.is_file() {
            let src = std::fs::read_to_string(&jinja_path).map_err(|err| ChatError::Io {
                path: jinja_path.display().to_string(),
                reason: err.to_string(),
            })?;
            return Self::from_jinja(&src);
        }
        let tok_cfg = directory.join("tokenizer_config.json");
        if tok_cfg.is_file() {
            let raw = std::fs::read_to_string(&tok_cfg).map_err(|err| ChatError::Io {
                path: tok_cfg.display().to_string(),
                reason: err.to_string(),
            })?;
            let parsed: JsonValue = serde_json::from_str(&raw).map_err(|err| ChatError::Json {
                path: tok_cfg.display().to_string(),
                reason: err.to_string(),
            })?;
            if let Some(tpl) = parsed.get("chat_template").and_then(JsonValue::as_str) {
                if !tpl.is_empty() {
                    return Self::from_jinja(tpl);
                }
            }
        }
        Err(ChatError::Io {
            path: jinja_path.display().to_string(),
            reason: "neither chat_template.jinja nor tokenizer_config.json['chat_template'] found"
                .to_string(),
        })
    }

    /// Render a conversation into prompt text.
    pub fn render(
        &self,
        messages: &[Hy4ChatMessage],
        options: &Hy4ChatRenderOptions,
    ) -> Result<String, ChatError> {
        let mut ctx = serde_json::Map::new();
        ctx.insert(
            "messages".to_string(),
            serde_json::to_value(messages)
                .map_err(|err| ChatError::TemplateRender(err.to_string()))?,
        );
        ctx.insert(
            "add_generation_prompt".to_string(),
            JsonValue::Bool(options.add_generation_prompt),
        );
        if !options.tools.is_empty() {
            ctx.insert("tools".to_string(), JsonValue::Array(options.tools.clone()));
        }
        if let Some(effort) = &options.reasoning_effort {
            ctx.insert(
                "reasoning_effort".to_string(),
                JsonValue::String(effort.clone()),
            );
        }
        if let Some(preserved) = options.preserved_thinking {
            ctx.insert("preserved_thinking".to_string(), JsonValue::Bool(preserved));
        }
        if let Some(add_vision_id) = options.add_vision_id {
            ctx.insert("add_vision_id".to_string(), JsonValue::Bool(add_vision_id));
        }

        let tmpl = self
            .env
            .get_template("chat")
            .map_err(|err| ChatError::TemplateRender(err.to_string()))?;
        tmpl.render(Value::from_serialize(&ctx))
            .map_err(|err| ChatError::TemplateRender(err.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn mini_hy4_tokenizer_json() -> String {
        json!({
            "added_tokens": [
                {"id": 120000, "content": TOK_HY_START, "normalized": false, "special": true},
                {"id": 120001, "content": TOK_HY_MIDDLE, "normalized": false, "special": true},
                {"id": 120025, "content": TOK_HY_END, "normalized": false, "special": true},
                {"id": 120029, "content": TOK_THINK_BEGIN, "normalized": false, "special": true},
                {"id": 120030, "content": TOK_THINK_END, "normalized": false, "special": true},
                {"id": 120039, "content": TOK_REASONING_MODE, "normalized": false, "special": true},
                {"id": 120118, "content": TOK_IMAGE_START, "normalized": false, "special": true},
                {"id": 120119, "content": TOK_IMAGE_END, "normalized": false, "special": true},
                {"id": 120120, "content": TOK_IMAGE_PAD, "normalized": false, "special": true},
                {"id": 120121, "content": TOK_IMAGE_NEWLINE, "normalized": false, "special": true}
            ],
            "normalizer": {"type": "Sequence", "normalizers": []},
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": "\\p{N}{1,3}"}, "behavior": "Isolated"},
                    {"type": "Split", "pattern": {"Regex": "[\\u4e00-\\u9fa5]+"}, "behavior": "Isolated"},
                    {"type": "Split", "pattern": {"Regex": " ?[\\p{L}]+|\\s+"}, "behavior": "Isolated"},
                    {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
                ]
            },
            "model": {
                "type": "BPE",
                "vocab": {
                    "h": 1, "i": 2, "hi": 3, "Ġ": 4, "1": 5, "2": 6, "12": 7,
                    "a": 8, "b": 9
                },
                "merges": ["h i", "1 2"]
            }
        })
        .to_string()
    }

    #[test]
    fn tokenizes_hy4_special_tokens_and_multistep_pretokenizer() {
        let tok = Hy4Tokenizer::from_json(&mini_hy4_tokenizer_json()).expect("tokenizer parses");
        assert_eq!(tok.id_of(TOK_HY_START), Some(120000));
        assert_eq!(tok.id_of(TOK_IMAGE_START), Some(120118));

        let input = format!("{TOK_HY_START}user{TOK_HY_MIDDLE}hi 12{TOK_HY_END}");
        // "user" isn't in mini vocab, so test known tokens "hi", " ", "12".
        let input2 = format!("{TOK_HY_START}hi 12{TOK_HY_END}");
        let ids = tok.encode(&input2).expect("encode succeeds");
        assert_eq!(ids, vec![120000, 3, 4, 7, 120025]);
        assert_eq!(tok.decode(&ids).unwrap(), input2);
        assert!(tok.encode(&input).is_err());
    }

    #[test]
    fn renders_hy4_jinja_chat_template_and_expands_images() {
        let jinja = r#"
{%- set HYTK = ':opensource' %}
{%- set hy_start = '<｜hy_start{}｜>'.format(HYTK) %}
{%- set hy_middle = '<｜hy_middle{}｜>'.format(HYTK) %}
{%- set hy_end = '<｜hy_end{}｜>'.format(HYTK) %}
{%- set img_s = '<｜hy_image▁start{}｜>'.format(HYTK) %}
{%- set img_p = '<｜hy_image▁pad{}｜>'.format(HYTK) %}
{%- set img_e = '<｜hy_image▁end{}｜>'.format(HYTK) %}
{%- set think_b = '<think{}>'.format(HYTK) %}
{%- set rmode = '<｜reasoning_mode{}｜>'.format(HYTK) %}
{%- if reasoning_effort is defined and reasoning_effort not in ['max', 'high', 'no_think'] -%}
{{- raise_exception('bad reasoning_effort') -}}
{%- endif -%}
{%- if tools is defined and tools -%}
{{- hy_start ~ 'system' ~ hy_middle ~ (tools[0] | tojson(ensure_ascii=False)) ~ rmode ~ hy_end -}}
{%- endif -%}
{%- for m in messages -%}
{{- hy_start ~ m.role ~ hy_middle -}}
{%- if m.content is string -%}{{- m.content -}}
{%- else -%}{%- for p in m.content -%}{%- if p.type == 'image' -%}{{- img_s ~ img_p ~ img_e -}}{%- else -%}{{- p.text -}}{%- endif -%}{%- endfor -%}{%- endif -%}
{{- hy_end -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- hy_start ~ 'assistant' ~ hy_middle ~ think_b -}}{%- endif -%}
"#;
        let tpl = Hy4ChatTemplate::from_jinja(jinja).expect("template compiles");
        let rendered = tpl
            .render(
                &[Hy4ChatMessage {
                    role: "user".to_string(),
                    content: json!([
                        {"type": "image"},
                        {"type": "text", "text": "describe"}
                    ]),
                    reasoning_content: None,
                    tool_calls: None,
                    tool_call_id: None,
                }],
                &Hy4ChatRenderOptions {
                    tools: vec![json!({"name": "ping", "strict": false})],
                    add_generation_prompt: true,
                    reasoning_effort: Some("high".to_string()),
                    preserved_thinking: None,
                    add_vision_id: None,
                },
            )
            .expect("render succeeds");

        assert!(rendered.contains(TOK_HY_START));
        assert!(rendered.contains(TOK_HY_MIDDLE));
        assert!(rendered.contains(TOK_HY_END));
        assert!(rendered.contains(IMAGE_SEED_BLOCK));
        assert!(rendered.contains(r#"{"name": "ping", "strict": false}"#));
        assert!(rendered.ends_with(&format!(
            "{TOK_HY_START}assistant{TOK_HY_MIDDLE}{TOK_THINK_BEGIN}"
        )));

        let expanded = expand_image_placeholders(
            &rendered,
            &[Hy4ImagePlaceholderGrid {
                merged_height: 2,
                merged_width: 2,
                include_newline: true,
            }],
        )
        .unwrap();
        assert_eq!(expanded.matches(TOK_IMAGE_PAD).count(), 4);
        assert_eq!(expanded.matches(TOK_IMAGE_NEWLINE).count(), 2);

        // Wrong image count must fail cleanly.
        assert!(matches!(
            expand_image_placeholders(&rendered, &[]),
            Err(ChatError::ImagePlaceholderMismatch {
                expected: 0,
                found: 1
            })
        ));

        // Invalid reasoning_effort triggers raise_exception cleanly.
        assert!(matches!(
            tpl.render(
                &[],
                &Hy4ChatRenderOptions {
                    reasoning_effort: Some("invalid".to_string()),
                    ..Default::default()
                }
            ),
            Err(ChatError::TemplateRender(_))
        ));

        // Non-ASCII tool JSON with `ensure_ascii=False` preserves UTF-8 literally and key order.
        let non_ascii = tpl
            .render(
                &[],
                &Hy4ChatRenderOptions {
                    tools: vec![json!({"name": "问候", "lang": "zh"})],
                    reasoning_effort: Some("no_think".to_string()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(non_ascii.contains(r#"{"name": "问候", "lang": "zh"}"#));
    }
}
