//! Pure-Rust (`#![forbid(unsafe_code)]`) GGUF-native byte-level BPE tokenizer.
//!
//! Constructed directly from `tokenizer.ggml.*` metadata stored inside a
//! [`GgufFile`] or [`GgufShardSet`], matching `llama.cpp`'s `llama-vocab.cpp`
//! behavior for GPT-2 byte-level BPE, `deepseek-v3` / `deepseek-v4` sequential
//! pre-tokenizer splitting, special/control token partitioning, byte fallback,
//! BOS/EOS handling (with no double-BOS), and incremental streaming UTF-8 decode.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fmt;

use fancy_regex::Regex;

use crate::gguf::{GgufFile, GgufMetadataValue, GgufShardSet};

const TOKENIZER_MODEL_KEY: &str = "tokenizer.ggml.model";
const TOKENIZER_PRE_KEY: &str = "tokenizer.ggml.pre";
const TOKENIZER_TOKENS_KEY: &str = "tokenizer.ggml.tokens";
const TOKENIZER_MERGES_KEY: &str = "tokenizer.ggml.merges";
const TOKENIZER_TOKEN_TYPE_KEY: &str = "tokenizer.ggml.token_type";
const TOKENIZER_BOS_ID_KEY: &str = "tokenizer.ggml.bos_token_id";
const TOKENIZER_EOS_ID_KEY: &str = "tokenizer.ggml.eos_token_id";
const TOKENIZER_EOT_ID_KEY: &str = "tokenizer.ggml.eot_token_id";
const TOKENIZER_EOM_ID_KEY: &str = "tokenizer.ggml.eom_token_id";
const TOKENIZER_UNK_ID_KEY: &str = "tokenizer.ggml.unknown_token_id";
const TOKENIZER_PAD_ID_KEY: &str = "tokenizer.ggml.padding_token_id";
const TOKENIZER_ADD_BOS_KEY: &str = "tokenizer.ggml.add_bos_token";
const TOKENIZER_ADD_EOS_KEY: &str = "tokenizer.ggml.add_eos_token";

/// Errors returned while constructing or executing [`GgufTokenizer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufTokenizerError {
    /// Required `tokenizer.ggml.*` key was missing from GGUF metadata.
    MissingMetadata(&'static str),
    /// Metadata key had an unexpected type or shape.
    InvalidMetadata {
        key: &'static str,
        reason: &'static str,
    },
    /// `tokenizer.ggml.model` is not supported (expected `"gpt2"`).
    UnsupportedModel(String),
    /// `tokenizer.ggml.pre` is not a supported BPE pre-tokenizer profile.
    UnsupportedPreTokenizer(String),
    /// Internal pre-tokenizer regex failed to compile or execute.
    Regex(String),
    /// A BPE merge entry did not contain a `"left right"` pair.
    InvalidMergeEntry { index: usize, entry: String },
    /// A special token ID in metadata was out of range for the vocabulary.
    TokenIdOutOfRange {
        key: &'static str,
        id: u32,
        vocab_size: usize,
    },
    /// Encoding encountered a piece absent from both the vocabulary and byte fallback.
    UnknownPiece(String),
    /// Decoding encountered a token ID outside `0..vocab_size`.
    UnknownTokenId(u32),
}

impl fmt::Display for GgufTokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingMetadata(key) => {
                write!(f, "missing required GGUF tokenizer metadata key '{key}'")
            }
            Self::InvalidMetadata { key, reason } => {
                write!(f, "invalid GGUF tokenizer metadata '{key}': {reason}")
            }
            Self::UnsupportedModel(model) => {
                write!(
                    f,
                    "unsupported GGUF tokenizer model '{model}', expected 'gpt2' BPE"
                )
            }
            Self::UnsupportedPreTokenizer(pre) => {
                write!(f, "unsupported GGUF pre-tokenizer '{pre}'")
            }
            Self::Regex(msg) => write!(f, "GGUF pre-tokenizer regex error: {msg}"),
            Self::InvalidMergeEntry { index, entry } => {
                write!(f, "invalid GGUF BPE merge at index {index}: '{entry}'")
            }
            Self::TokenIdOutOfRange {
                key,
                id,
                vocab_size,
            } => write!(
                f,
                "GGUF tokenizer metadata '{key}' = {id} out of range for vocab size {vocab_size}"
            ),
            Self::UnknownPiece(piece) => {
                write!(
                    f,
                    "GGUF vocabulary has no token or byte fallback for '{piece}'"
                )
            }
            Self::UnknownTokenId(id) => write!(f, "unknown GGUF token id {id}"),
        }
    }
}

impl std::error::Error for GgufTokenizerError {}

/// Token classification from `tokenizer.ggml.token_type` (`enum llama_token_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum GgufTokenType {
    Undefined = 0,
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
}

impl GgufTokenType {
    /// Decode a wire `llama_token_type` integer.
    pub const fn from_i32(raw: i32) -> Self {
        match raw {
            1 => Self::Normal,
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            _ => Self::Undefined,
        }
    }

    /// Encode to the wire `llama_token_type` integer.
    pub const fn as_i32(self) -> i32 {
        self as i32
    }

    /// Whether this token participates in atomic special-token splitting.
    pub const fn is_special(self) -> bool {
        matches!(self, Self::Control | Self::UserDefined | Self::Unknown)
    }
}

/// Pre-tokenizer regex profile matching `llama.cpp`'s `llama_vocab_get_bpe_pre`.
#[derive(Debug)]
pub struct GgufPreTokenizer {
    name: &'static str,
    stages: Vec<Regex>,
    ignore_merges: bool,
    default_add_bos: bool,
}

impl GgufPreTokenizer {
    /// Build a pre-tokenizer from `tokenizer.ggml.pre` (defaults to `"default"` if empty).
    pub fn from_name(pre: &str) -> Result<Self, GgufTokenizerError> {
        let (canonical, patterns, ignore_merges, default_add_bos): (
            &'static str,
            &[&str],
            bool,
            bool,
        ) = match pre {
            "deepseek-v3" | "deepseek-v4" | "deepseek3" | "hy_v4" | "hunyuan-dense"
            | "joyai-llm" => (
                "deepseek-v3",
                &[
                    r"\p{N}{1,3}",
                    r"[\u{4E00}-\u{9FA5}\u{3040}-\u{309F}\u{30A0}-\u{30FF}]+",
                    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##,
                ],
                false,
                false,
            ),
            "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "lfm2" => (
                "llama3",
                &[
                    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                ],
                true,
                true,
            ),
            "dbrx" | "smaug-bpe" | "chatglm-bpe" | "glm4" | "glm5" => (
                "llama3",
                &[
                    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                ],
                matches!(pre, "glm4" | "glm5"),
                false,
            ),
            "qwen2" | "deepseek-r1-qwen" | "stablelm2" => (
                "qwen2",
                &[
                    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                ],
                false,
                false,
            ),
            "qwen35" | "qwen4" => (
                "qwen35",
                &[
                    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                ],
                pre == "qwen4",
                false,
            ),
            "gpt-2" | "gpt2" | "phi-2" | "mpt" | "olmo" => (
                "gpt-2",
                &[r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"],
                false,
                false,
            ),
            "gpt-4o" | "llama4" | "minimax-m2" => (
                "gpt-4o",
                &[
                    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                ],
                false,
                false,
            ),
            "tekken" | "pixtral" => (
                "tekken",
                &[
                    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                ],
                true,
                true,
            ),
            "tekken-num3" => (
                "tekken-num3",
                &[
                    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
                ],
                true,
                true,
            ),
            "" | "default" => (
                "default",
                &[
                    r"[\p{P}\$\+<=>\^~\|]+",
                    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
                    r"\p{N}+",
                    r"[0-9]{3}",
                ],
                false,
                false,
            ),
            other => {
                return Err(GgufTokenizerError::UnsupportedPreTokenizer(
                    other.to_string(),
                ))
            }
        };

        let mut stages = Vec::with_capacity(patterns.len());
        for pat in patterns {
            let re = Regex::new(pat)
                .map_err(|err| GgufTokenizerError::Regex(format!("{pat}: {err}")))?;
            stages.push(re);
        }

        Ok(Self {
            name: canonical,
            stages,
            ignore_merges,
            default_add_bos,
        })
    }

    /// Canonical profile name.
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// Whether whole-word vocabulary matches bypass BPE merges (`llama.cpp` `ignore_merges`).
    pub const fn ignore_merges(&self) -> bool {
        self.ignore_merges
    }

    /// Split `text` sequentially across all pre-tokenizer regex stages, preserving
    /// unmatched intervening spans identically to `llama_vocab_regex_split`.
    pub fn split<'a>(&self, text: &'a str) -> Result<Vec<&'a str>, GgufTokenizerError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut chunks: Vec<&'a str> = vec![text];
        let mut next: Vec<&'a str> = Vec::new();

        for stage in &self.stages {
            next.clear();
            for chunk in &chunks {
                let mut prev = 0usize;
                let mut pos = 0usize;
                while pos <= chunk.len() {
                    let Some(m) = stage
                        .find_from_pos(chunk, pos)
                        .map_err(|err| GgufTokenizerError::Regex(err.to_string()))?
                    else {
                        break;
                    };
                    if m.start() > prev {
                        next.push(&chunk[prev..m.start()]);
                    }
                    if m.end() > m.start() {
                        next.push(&chunk[m.start()..m.end()]);
                        prev = m.end();
                        pos = m.end();
                    } else {
                        // Zero-width match: advance past the next UTF-8 scalar to guarantee progress.
                        prev = m.end();
                        if m.end() >= chunk.len() {
                            break;
                        }
                        let ch_len = chunk[m.end()..].chars().next().map_or(1, char::len_utf8);
                        pos = m.end() + ch_len;
                    }
                }
                if prev < chunk.len() {
                    next.push(&chunk[prev..]);
                }
            }
            std::mem::swap(&mut chunks, &mut next);
        }

        Ok(chunks)
    }
}

/// Fine-grained options for [`GgufTokenizer::encode_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeOptions {
    /// Prepend `bos_token_id` when configured and not already the leading token.
    pub add_bos: bool,
    /// Append `eos_token_id` when configured and not already the trailing token.
    pub add_eos: bool,
    /// Split `CONTROL` and `UNKNOWN` tokens atomically (`USER_DEFINED` tokens are
    /// always split atomically, matching `llama.cpp`).
    pub parse_special: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            add_bos: false,
            add_eos: false,
            parse_special: true,
        }
    }
}

struct SpecialEntry {
    text: Box<str>,
    id: u32,
    token_type: GgufTokenType,
    first_byte: u8,
}

/// GGUF-native byte-level BPE tokenizer.
pub struct GgufTokenizer {
    tokens: Vec<Box<str>>,
    token_types: Vec<GgufTokenType>,
    token_to_id: HashMap<Box<str>, u32>,
    /// Two-level merge priority map (`left -> right -> rank`) enabling zero-allocation lookups.
    merges: HashMap<Box<str>, HashMap<Box<str>, u32>>,
    /// Special/control/user-defined tokens sorted longest-first (tie-broken by id).
    special_tokens: Vec<SpecialEntry>,
    /// Optional `<0xXX>` byte-fallback token IDs indexed by byte value.
    byte_fallback_ids: [Option<u32>; 256],
    pre_tokenizer: GgufPreTokenizer,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    eot_token_id: Option<u32>,
    eom_token_id: Option<u32>,
    unknown_token_id: Option<u32>,
    padding_token_id: Option<u32>,
    add_bos_token: bool,
    add_eos_token: bool,
}

impl GgufTokenizer {
    /// Construct a tokenizer from the primary shard of a [`GgufShardSet`].
    pub fn from_shard_set(shards: &GgufShardSet) -> Result<Self, GgufTokenizerError> {
        Self::from_gguf(shards.primary())
    }

    /// Construct a tokenizer directly from `tokenizer.ggml.*` metadata in `file`.
    pub fn from_gguf(file: &GgufFile) -> Result<Self, GgufTokenizerError> {
        let model = file
            .metadata_str(TOKENIZER_MODEL_KEY)
            .ok_or(GgufTokenizerError::MissingMetadata(TOKENIZER_MODEL_KEY))?;
        if model != "gpt2" {
            return Err(GgufTokenizerError::UnsupportedModel(model.to_string()));
        }

        let pre_name = file.metadata_str(TOKENIZER_PRE_KEY).unwrap_or("default");
        let pre_tokenizer = GgufPreTokenizer::from_name(pre_name)?;

        let raw_tokens = file
            .metadata(TOKENIZER_TOKENS_KEY)
            .ok_or(GgufTokenizerError::MissingMetadata(TOKENIZER_TOKENS_KEY))?
            .as_string_array()
            .ok_or(GgufTokenizerError::InvalidMetadata {
                key: TOKENIZER_TOKENS_KEY,
                reason: "expected string array",
            })?;
        if raw_tokens.is_empty() {
            return Err(GgufTokenizerError::InvalidMetadata {
                key: TOKENIZER_TOKENS_KEY,
                reason: "vocabulary must not be empty",
            });
        }
        let vocab_size = raw_tokens.len();
        if vocab_size > u32::MAX as usize {
            return Err(GgufTokenizerError::InvalidMetadata {
                key: TOKENIZER_TOKENS_KEY,
                reason: "vocabulary exceeds u32::MAX tokens",
            });
        }

        let raw_token_types = match file.metadata(TOKENIZER_TOKEN_TYPE_KEY) {
            None => None,
            Some(val) => {
                let arr = val
                    .as_i32_array()
                    .ok_or(GgufTokenizerError::InvalidMetadata {
                        key: TOKENIZER_TOKEN_TYPE_KEY,
                        reason: "expected i32 array",
                    })?;
                if arr.len() < vocab_size {
                    return Err(GgufTokenizerError::InvalidMetadata {
                        key: TOKENIZER_TOKEN_TYPE_KEY,
                        reason: "fewer entries than tokenizer.ggml.tokens",
                    });
                }
                Some(arr)
            }
        };

        let raw_merges = file
            .metadata(TOKENIZER_MERGES_KEY)
            .ok_or(GgufTokenizerError::MissingMetadata(TOKENIZER_MERGES_KEY))?
            .as_string_array()
            .ok_or(GgufTokenizerError::InvalidMetadata {
                key: TOKENIZER_MERGES_KEY,
                reason: "expected string array",
            })?;

        let mut tokens: Vec<Box<str>> = Vec::with_capacity(vocab_size);
        let mut token_types: Vec<GgufTokenType> = Vec::with_capacity(vocab_size);
        let mut token_to_id: HashMap<Box<str>, u32> = HashMap::with_capacity(vocab_size);
        let mut special_tokens: Vec<SpecialEntry> = Vec::new();
        let mut byte_fallback_ids = [None; 256];

        for (idx, raw) in raw_tokens.iter().enumerate() {
            let id = idx as u32;
            let text: Box<str> = raw.as_str().into();
            let token_type = raw_token_types.map_or(GgufTokenType::Normal, |arr| {
                GgufTokenType::from_i32(arr[idx])
            });

            if token_type == GgufTokenType::Byte {
                if let Some(byte) = parse_hex_byte_token(&text) {
                    byte_fallback_ids[byte as usize] = Some(id);
                }
            }
            if token_type.is_special() {
                if let Some(&first_byte) = text.as_bytes().first() {
                    special_tokens.push(SpecialEntry {
                        text: text.clone(),
                        id,
                        token_type,
                        first_byte,
                    });
                }
            }

            token_to_id.entry(text.clone()).or_insert(id);
            tokens.push(text);
            token_types.push(token_type);
        }

        // Longest special token first, deterministic tie-break by token id.
        special_tokens.sort_by(|a, b| {
            b.text
                .len()
                .cmp(&a.text.len())
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut merges: HashMap<Box<str>, HashMap<Box<str>, u32>> = HashMap::new();
        for (rank, entry) in raw_merges.iter().enumerate() {
            let Some((left, right)) = split_merge_pair(entry) else {
                return Err(GgufTokenizerError::InvalidMergeEntry {
                    index: rank,
                    entry: entry.clone(),
                });
            };
            let right_map = merges.entry(left.into()).or_default();
            right_map.entry(right.into()).or_insert(rank as u32);
        }

        let bos_token_id = read_optional_token_id(file, TOKENIZER_BOS_ID_KEY, vocab_size)?;
        let eos_token_id = read_optional_token_id(file, TOKENIZER_EOS_ID_KEY, vocab_size)?;
        let eot_token_id = read_optional_token_id(file, TOKENIZER_EOT_ID_KEY, vocab_size)?;
        let eom_token_id = read_optional_token_id(file, TOKENIZER_EOM_ID_KEY, vocab_size)?;
        let unknown_token_id = read_optional_token_id(file, TOKENIZER_UNK_ID_KEY, vocab_size)?;
        let padding_token_id = read_optional_token_id(file, TOKENIZER_PAD_ID_KEY, vocab_size)?;

        let add_bos_token = read_optional_bool(file, TOKENIZER_ADD_BOS_KEY)?
            .unwrap_or(pre_tokenizer.default_add_bos);
        let add_eos_token = read_optional_bool(file, TOKENIZER_ADD_EOS_KEY)?.unwrap_or(false);

        let (byte_to_char, char_to_byte) = gpt2_byte_alphabet();

        Ok(Self {
            tokens,
            token_types,
            token_to_id,
            merges,
            special_tokens,
            byte_fallback_ids,
            pre_tokenizer,
            byte_to_char,
            char_to_byte,
            bos_token_id,
            eos_token_id,
            eot_token_id,
            eom_token_id,
            unknown_token_id,
            padding_token_id,
            add_bos_token,
            add_eos_token,
        })
    }

    /// Number of tokens in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Look up the token ID for an exact vocabulary piece or special token string.
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.token_to_id.get(text).copied()
    }

    /// Raw vocabulary string stored for `id`.
    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(Box::as_ref)
    }

    /// Token classification stored for `id`.
    pub fn token_type(&self, id: u32) -> Option<GgufTokenType> {
        self.token_types.get(id as usize).copied()
    }

    /// Pre-tokenizer profile configured for this vocabulary.
    pub fn pre_tokenizer(&self) -> &GgufPreTokenizer {
        &self.pre_tokenizer
    }

    pub const fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    pub const fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    pub const fn eot_token_id(&self) -> Option<u32> {
        self.eot_token_id
    }

    pub const fn eom_token_id(&self) -> Option<u32> {
        self.eom_token_id
    }

    pub const fn unknown_token_id(&self) -> Option<u32> {
        self.unknown_token_id
    }

    pub const fn padding_token_id(&self) -> Option<u32> {
        self.padding_token_id
    }

    pub const fn add_bos_token(&self) -> bool {
        self.add_bos_token
    }

    pub const fn add_eos_token(&self) -> bool {
        self.add_eos_token
    }

    /// Encode `text` into token IDs.
    ///
    /// Special/control tokens embedded in `text` are parsed atomically. When
    /// `add_special` is `true`, BOS/EOS are applied per `tokenizer.ggml.add_bos_token`
    /// and `tokenizer.ggml.add_eos_token` without duplicating a leading BOS or
    /// trailing EOS already present in `text`.
    pub fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>, GgufTokenizerError> {
        self.encode_with_options(
            text,
            EncodeOptions {
                add_bos: add_special && self.add_bos_token,
                add_eos: add_special && self.add_eos_token,
                parse_special: true,
            },
        )
    }

    /// Encode `text` with explicit BOS/EOS and special-token parsing controls.
    pub fn encode_with_options(
        &self,
        text: &str,
        options: EncodeOptions,
    ) -> Result<Vec<u32>, GgufTokenizerError> {
        let mut body = Vec::new();
        if !text.is_empty() {
            let fragments = self.partition_special_tokens(text, options.parse_special);
            for fragment in fragments {
                match fragment {
                    Fragment::Token(id) => body.push(id),
                    Fragment::Raw(span) => self.encode_raw_fragment(span, &mut body)?,
                }
            }
        }

        let mut output = Vec::with_capacity(body.len() + 2);
        if options.add_bos {
            if let Some(bos) = self.bos_token_id {
                if body.first().copied() != Some(bos) {
                    output.push(bos);
                }
            }
        }
        output.extend_from_slice(&body);
        if options.add_eos {
            if let Some(eos) = self.eos_token_id {
                if output.last().copied() != Some(eos) {
                    output.push(eos);
                }
            }
        }
        Ok(output)
    }

    /// Decode `token_ids` to a UTF-8 string (including special token text).
    pub fn decode(&self, token_ids: &[u32]) -> Result<String, GgufTokenizerError> {
        self.decode_with_special(token_ids, true)
    }

    /// Decode `token_ids` to a UTF-8 string, optionally suppressing `CONTROL` and
    /// `UNKNOWN` tokens.
    pub fn decode_with_special(
        &self,
        token_ids: &[u32],
        include_special: bool,
    ) -> Result<String, GgufTokenizerError> {
        let bytes = self.decode_bytes(token_ids, include_special)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Decode `token_ids` into raw unvalidated bytes (preserving split multi-byte UTF-8).
    pub fn decode_bytes(
        &self,
        token_ids: &[u32],
        include_special: bool,
    ) -> Result<Vec<u8>, GgufTokenizerError> {
        let mut bytes = Vec::new();
        for &id in token_ids {
            self.append_token_bytes(id, include_special, &mut bytes)?;
        }
        Ok(bytes)
    }

    /// Decode a single token into `dst`.
    pub fn append_token_bytes(
        &self,
        id: u32,
        include_special: bool,
        dst: &mut Vec<u8>,
    ) -> Result<(), GgufTokenizerError> {
        let Some(text) = self.tokens.get(id as usize) else {
            return Err(GgufTokenizerError::UnknownTokenId(id));
        };
        let token_type = self.token_types[id as usize];

        if !include_special && matches!(token_type, GgufTokenType::Control | GgufTokenType::Unknown)
        {
            return Ok(());
        }

        match token_type {
            GgufTokenType::Control | GgufTokenType::Unknown | GgufTokenType::UserDefined => {
                dst.extend_from_slice(text.as_bytes());
            }
            GgufTokenType::Byte => {
                if let Some(byte) = parse_hex_byte_token(text) {
                    dst.push(byte);
                } else {
                    self.decode_gpt2_piece(text, dst);
                }
            }
            GgufTokenType::Normal | GgufTokenType::Unused | GgufTokenType::Undefined => {
                self.decode_gpt2_piece(text, dst);
            }
        }
        Ok(())
    }

    fn decode_gpt2_piece(&self, piece: &str, dst: &mut Vec<u8>) {
        let mut utf8_buf = [0u8; 4];
        for ch in piece.chars() {
            if let Some(&byte) = self.char_to_byte.get(&ch) {
                dst.push(byte);
            } else {
                dst.extend_from_slice(ch.encode_utf8(&mut utf8_buf).as_bytes());
            }
        }
    }

    /// Partition `text` into atomic special tokens and plain spans using `llama.cpp`'s
    /// longest-special-token-first algorithm (`tokenizer_st_partition`).
    fn partition_special_tokens<'a>(
        &self,
        text: &'a str,
        parse_special: bool,
    ) -> Vec<Fragment<'a>> {
        let mut present = [false; 256];
        for &b in text.as_bytes() {
            present[b as usize] = true;
        }

        let mut fragments = vec![Fragment::Raw(text)];
        let mut next = Vec::new();

        for special in &self.special_tokens {
            if !parse_special
                && matches!(
                    special.token_type,
                    GgufTokenType::Control | GgufTokenType::Unknown
                )
            {
                continue;
            }
            if !present[special.first_byte as usize] {
                continue;
            }
            let needle = special.text.as_ref();
            if needle.len() > text.len() {
                continue;
            }

            let mut changed = false;
            next.clear();
            for frag in &fragments {
                match *frag {
                    Fragment::Token(id) => next.push(Fragment::Token(id)),
                    Fragment::Raw(mut span) => {
                        while let Some(pos) = span.find(needle) {
                            changed = true;
                            if pos > 0 {
                                next.push(Fragment::Raw(&span[..pos]));
                            }
                            next.push(Fragment::Token(special.id));
                            span = &span[pos + needle.len()..];
                        }
                        if !span.is_empty() {
                            next.push(Fragment::Raw(span));
                        }
                    }
                }
            }
            if changed {
                std::mem::swap(&mut fragments, &mut next);
            }
        }

        fragments
    }

    fn encode_raw_fragment(
        &self,
        text: &str,
        output: &mut Vec<u32>,
    ) -> Result<(), GgufTokenizerError> {
        let words = self.pre_tokenizer.split(text)?;
        let mut encoded = String::new();
        for word in words {
            if word.is_empty() {
                continue;
            }
            encoded.clear();
            encoded.reserve(word.len() * 2);
            for &b in word.as_bytes() {
                encoded.push(self.byte_to_char[b as usize]);
            }

            if self.pre_tokenizer.ignore_merges {
                if let Some(&id) = self.token_to_id.get(encoded.as_str()) {
                    output.push(id);
                    continue;
                }
            }

            self.bpe_encode_word(&encoded, output)?;
        }
        Ok(())
    }

    /// Priority-queue BPE merge matching `llama.cpp`'s `llm_tokenizer_bpe_session`.
    fn bpe_encode_word(
        &self,
        encoded: &str,
        output: &mut Vec<u32>,
    ) -> Result<(), GgufTokenizerError> {
        struct Symbol {
            start: usize,
            len: usize,
            prev: Option<usize>,
            next: Option<usize>,
        }

        let mut symbols: Vec<Symbol> = Vec::new();
        for (start, ch) in encoded.char_indices() {
            let idx = symbols.len();
            let prev = idx.checked_sub(1);
            if let Some(p) = prev {
                symbols[p].next = Some(idx);
            }
            symbols.push(Symbol {
                start,
                len: ch.len_utf8(),
                prev,
                next: None,
            });
        }
        if symbols.is_empty() {
            return Ok(());
        }

        type MergeCandidate = (Reverse<(u32, usize)>, usize, usize);

        // Heap entries: Reverse((rank, left_idx)) with (right_idx, merged_len) for staleness check.
        let mut queue: BinaryHeap<MergeCandidate> = BinaryHeap::new();
        let try_push = |left: usize,
                        right: usize,
                        symbols: &[Symbol],
                        queue: &mut BinaryHeap<MergeCandidate>| {
            let l_sym = &symbols[left];
            let r_sym = &symbols[right];
            let l_str = &encoded[l_sym.start..l_sym.start + l_sym.len];
            let r_str = &encoded[r_sym.start..r_sym.start + r_sym.len];
            if let Some(&rank) = self.merges.get(l_str).and_then(|m| m.get(r_str)) {
                queue.push((Reverse((rank, left)), right, l_sym.len + r_sym.len));
            }
        };

        for idx in 1..symbols.len() {
            try_push(idx - 1, idx, &symbols, &mut queue);
        }

        while let Some((Reverse((_, left)), right, expected_len)) = queue.pop() {
            if symbols[left].len == 0
                || symbols[right].len == 0
                || symbols[left].next != Some(right)
                || symbols[left].len + symbols[right].len != expected_len
            {
                continue;
            }

            symbols[left].len += symbols[right].len;
            symbols[right].len = 0;

            let next_after = symbols[right].next;
            symbols[left].next = next_after;
            if let Some(n) = next_after {
                symbols[n].prev = Some(left);
            }

            if let Some(p) = symbols[left].prev {
                try_push(p, left, &symbols, &mut queue);
            }
            if let Some(n) = symbols[left].next {
                try_push(left, n, &symbols, &mut queue);
            }
        }

        let mut cursor = Some(0usize);
        while let Some(idx) = cursor {
            let sym = &symbols[idx];
            if sym.len > 0 {
                let piece = &encoded[sym.start..sym.start + sym.len];
                if let Some(&id) = self.token_to_id.get(piece) {
                    output.push(id);
                } else {
                    self.emit_byte_fallback(piece, output)?;
                }
            }
            cursor = sym.next;
        }
        Ok(())
    }

    fn emit_byte_fallback(
        &self,
        piece: &str,
        output: &mut Vec<u32>,
    ) -> Result<(), GgufTokenizerError> {
        let mut char_buf = [0u8; 4];
        for ch in piece.chars() {
            let single = ch.encode_utf8(&mut char_buf);
            if let Some(&id) = self.token_to_id.get(single) {
                output.push(id);
                continue;
            }
            if let Some(&raw_byte) = self.char_to_byte.get(&ch) {
                if let Some(byte_id) = self.byte_fallback_ids[raw_byte as usize] {
                    output.push(byte_id);
                    continue;
                }
            }
            if let Some(unk) = self.unknown_token_id {
                output.push(unk);
                continue;
            }
            return Err(GgufTokenizerError::UnknownPiece(piece.to_string()));
        }
        Ok(())
    }
}

/// Incremental UTF-8 streaming decoder that holds back incomplete trailing
/// multi-byte UTF-8 sequences across token boundaries.
#[derive(Debug, Clone)]
pub struct GgufStreamingDecoder {
    pending: Vec<u8>,
    include_special: bool,
}

impl GgufStreamingDecoder {
    /// Create a new streaming decoder.
    pub const fn new(include_special: bool) -> Self {
        Self {
            pending: Vec::new(),
            include_special,
        }
    }

    /// Push one generated token ID and return any newly completed UTF-8 text.
    pub fn push(
        &mut self,
        tokenizer: &GgufTokenizer,
        token_id: u32,
    ) -> Result<String, GgufTokenizerError> {
        tokenizer.append_token_bytes(token_id, self.include_special, &mut self.pending)?;
        Ok(self.drain_ready())
    }

    /// Flush any remaining incomplete bytes at end-of-stream (using U+FFFD replacement).
    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let flushed = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        flushed
    }

    /// Whether incomplete trailing UTF-8 bytes are currently buffered.
    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// Clear any buffered incomplete bytes.
    pub fn reset(&mut self) {
        self.pending.clear();
    }

    fn drain_ready(&mut self) -> String {
        let mut out = String::new();
        let mut consumed = 0usize;
        while consumed < self.pending.len() {
            let slice = &self.pending[consumed..];
            match std::str::from_utf8(slice) {
                Ok(valid) => {
                    out.push_str(valid);
                    consumed = self.pending.len();
                    break;
                }
                Err(err) => {
                    let valid_len = err.valid_up_to();
                    if valid_len > 0 {
                        if let Ok(valid) = std::str::from_utf8(&slice[..valid_len]) {
                            out.push_str(valid);
                        }
                        consumed += valid_len;
                    }
                    match err.error_len() {
                        Some(invalid_len) => {
                            out.push('\u{FFFD}');
                            consumed += invalid_len;
                        }
                        None => {
                            // Incomplete multi-byte UTF-8 sequence at tail: keep buffered.
                            break;
                        }
                    }
                }
            }
        }
        if consumed > 0 {
            self.pending.drain(..consumed);
        }
        out
    }
}

#[derive(Clone, Copy)]
enum Fragment<'a> {
    Raw(&'a str),
    Token(u32),
}

/// Split a GGUF BPE merge `"left right"` matching `llama.cpp` (`strchr(word + 1, ' ')`).
fn split_merge_pair(entry: &str) -> Option<(&str, &str)> {
    let bytes = entry.as_bytes();
    if bytes.len() < 2 {
        return None;
    }
    // ASCII space (0x20) is never a UTF-8 continuation byte, so `1 + pos` is always a char boundary.
    let sep_rel = bytes[1..].iter().position(|&b| b == b' ')?;
    let sep = 1 + sep_rel;
    Some((&entry[..sep], &entry[sep + 1..]))
}

/// Parse an SPM/GGUF byte token of the form `<0xXX>` into its byte value.
fn parse_hex_byte_token(text: &str) -> Option<u8> {
    let bytes = text.as_bytes();
    if bytes.len() != 6 || &bytes[..3] != b"<0x" || bytes[5] != b'>' {
        return None;
    }
    let hex = std::str::from_utf8(&bytes[3..5]).ok()?;
    u8::from_str_radix(hex, 16).ok()
}

fn read_optional_token_id(
    file: &GgufFile,
    key: &'static str,
    vocab_size: usize,
) -> Result<Option<u32>, GgufTokenizerError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    let raw = val
        .as_u64_lossless()
        .ok_or(GgufTokenizerError::InvalidMetadata {
            key,
            reason: "expected non-negative integer token id",
        })?;
    let id = u32::try_from(raw).map_err(|_| GgufTokenizerError::InvalidMetadata {
        key,
        reason: "token id exceeds u32::MAX",
    })?;
    if id as usize >= vocab_size {
        return Err(GgufTokenizerError::TokenIdOutOfRange {
            key,
            id,
            vocab_size,
        });
    }
    Ok(Some(id))
}

fn read_optional_bool(
    file: &GgufFile,
    key: &'static str,
) -> Result<Option<bool>, GgufTokenizerError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    match val {
        GgufMetadataValue::Bool(b) => Ok(Some(*b)),
        _ => Err(GgufTokenizerError::InvalidMetadata {
            key,
            reason: "expected boolean",
        }),
    }
}

/// Reversible GPT-2 byte-to-Unicode table (`bytes_to_unicode` / `unicode_byte_to_utf8_map`).
fn gpt2_byte_alphabet() -> ([char; 256], HashMap<char, u8>) {
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut assigned = [false; 256];

    for b in 0x21..=0x7Eu8 {
        byte_to_char[b as usize] = b as char;
        assigned[b as usize] = true;
    }
    for b in 0xA1..=0xACu8 {
        byte_to_char[b as usize] = b as char;
        assigned[b as usize] = true;
    }
    for b in 0xAE..=0xFFu8 {
        byte_to_char[b as usize] = b as char;
        assigned[b as usize] = true;
    }

    let mut next = 256u32;
    for b in 0..256usize {
        if !assigned[b] {
            byte_to_char[b] = char::from_u32(next).expect("GPT-2 byte map stays inside Unicode");
            next += 1;
        }
    }

    for (b, &ch) in byte_to_char.iter().enumerate() {
        char_to_byte.insert(ch, b as u8);
    }

    (byte_to_char, char_to_byte)
}
