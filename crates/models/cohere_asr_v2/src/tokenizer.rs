#![forbid(unsafe_code)]

//! SentencePiece `Precompiled` Darts-clone trie + `ByteFallback` BPE tokenizers
//! for `cohere_asr_v2`:
//! - [`CohereAsrV2Tokenizer`] (`tokenizer.json`, 16,384 vocab, 6-token direct prompt)
//! - [`CohereAsrV2AlignmentTokenizer`] (`alignment_tokenizer/tokenizer.json`, sparse
//!   14,716 entries with CTC blank `"▁"` at ID `14964`, pure-Rust regex normalizer,
//!   and full Unicode `NFKC` + `.casefold()`).

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::path::Path;

use base64::Engine as _;
use regex::Regex;
use serde::Deserialize;
use serde_json::Value;
use thiserror::Error;
use unicode_normalization::UnicodeNormalization;

use crate::config::TranscriptMode;

/// The 14 ISO-639-1 language codes supported by `cohere_asr_v2`.
pub const SUPPORTED_LANGUAGES: [&str; 14] = [
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// SentencePiece word-boundary metaspace character (`U+2581`).
const METASPACE: char = '▁';

/// Errors produced when loading or running `cohere_asr_v2` tokenizers.
#[derive(Debug, Error)]
pub enum CohereTokenizerError {
    #[error("I/O error reading '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON parse error in '{path}': {source}")]
    Json {
        path: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("invalid tokenizer data: {reason}")]
    Invalid { reason: String },
    #[error("unsupported language '{language}'; expected one of {SUPPORTED_LANGUAGES:?}")]
    UnsupportedLanguage { language: String },
    #[error("unknown token id {id}")]
    UnknownTokenId { id: u32 },
}

// ---------------------------------------------------------------------------
// SentencePiece `Precompiled` Darts-clone double-array trie normalizer
// ---------------------------------------------------------------------------

/// Pure-Rust SentencePiece `Precompiled` character normalizer backed by a
/// Darts-clone double-array trie and NUL-terminated UTF-8 replacement pool.
#[derive(Debug, Clone)]
pub struct PrecompiledNormalizer {
    units: Vec<u32>,
    pool: Vec<u8>,
}

#[inline]
const fn darts_has_leaf(unit: u32) -> bool {
    ((unit >> 8) & 1) == 1
}

#[inline]
const fn darts_value(unit: u32) -> usize {
    (unit & 0x7FFF_FFFF) as usize
}

#[inline]
const fn darts_label(unit: u32) -> u32 {
    unit & ((1u32 << 31) | 0xFF)
}

#[inline]
const fn darts_offset(unit: u32) -> usize {
    ((unit >> 10) as usize) << (((unit & (1u32 << 9)) >> 6) as usize)
}

impl PrecompiledNormalizer {
    /// Construct an identity (pass-through) normalizer with an empty trie.
    pub fn identity() -> Self {
        Self {
            units: Vec::new(),
            pool: Vec::new(),
        }
    }

    /// Decode a base64-encoded `precompiled_charsmap` blob.
    pub fn from_base64(b64: &str) -> Result<Self, CohereTokenizerError> {
        let raw = base64::engine::general_purpose::STANDARD
            .decode(b64.as_bytes())
            .map_err(|err| CohereTokenizerError::Invalid {
                reason: format!("invalid base64 precompiled_charsmap: {err}"),
            })?;
        Self::from_bytes(&raw)
    }

    /// Parse a raw `precompiled_charsmap` binary blob.
    pub fn from_bytes(raw: &[u8]) -> Result<Self, CohereTokenizerError> {
        if raw.is_empty() {
            return Ok(Self::identity());
        }
        if raw.len() < 4 {
            return Err(CohereTokenizerError::Invalid {
                reason: format!("precompiled_charsmap too short ({} bytes < 4)", raw.len()),
            });
        }
        let trie_byte_len = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
        if !trie_byte_len.is_multiple_of(4) {
            return Err(CohereTokenizerError::Invalid {
                reason: format!(
                    "precompiled_charsmap trie_byte_len ({trie_byte_len}) is not a multiple of 4"
                ),
            });
        }
        let pool_start =
            4usize
                .checked_add(trie_byte_len)
                .ok_or_else(|| CohereTokenizerError::Invalid {
                    reason: "precompiled_charsmap trie_byte_len overflow".to_owned(),
                })?;
        if pool_start > raw.len() {
            return Err(CohereTokenizerError::Invalid {
                reason: format!(
                    "precompiled_charsmap truncated: header declares {pool_start} bytes, got {}",
                    raw.len()
                ),
            });
        }

        let unit_count = trie_byte_len / 4;
        let mut units = Vec::with_capacity(unit_count);
        for &chunk in raw[4..pool_start].as_chunks::<4>().0 {
            units.push(u32::from_le_bytes(chunk));
        }
        let pool = raw[pool_start..].to_vec();
        Ok(Self { units, pool })
    }

    /// Apply longest-prefix UTF-8 normalization over `text`.
    pub fn transform(&self, text: &str) -> Result<String, CohereTokenizerError> {
        if self.units.is_empty() || text.is_empty() {
            return Ok(text.to_owned());
        }

        let bytes = text.as_bytes();
        let mut out = String::with_capacity(text.len());
        let mut i = 0usize;

        while i < bytes.len() {
            let mut node_pos = 0usize;
            let mut unit = self.units[node_pos];
            node_pos ^= darts_offset(unit);

            let mut best_match: Option<(usize, usize)> = None;
            for (step, &b) in bytes[i..].iter().enumerate() {
                node_pos ^= usize::from(b);
                let Some(&next_unit) = self.units.get(node_pos) else {
                    break;
                };
                unit = next_unit;
                if darts_label(unit) != u32::from(b) {
                    break;
                }
                node_pos ^= darts_offset(unit);
                if darts_has_leaf(unit) {
                    let Some(&leaf_unit) = self.units.get(node_pos) else {
                        break;
                    };
                    best_match = Some((step + 1, darts_value(leaf_unit)));
                }
            }

            if let Some((matched_len, pool_offset)) = best_match {
                let next_i = i + matched_len;
                if !text.is_char_boundary(next_i) {
                    return Err(CohereTokenizerError::Invalid {
                        reason: format!(
                            "precompiled match ended at non-UTF-8 char boundary {next_i} (start {i}, len {matched_len})"
                        ),
                    });
                }
                let tail =
                    self.pool
                        .get(pool_offset..)
                        .ok_or_else(|| CohereTokenizerError::Invalid {
                            reason: format!(
                                "precompiled pool_offset {pool_offset} out of bounds (pool len {})",
                                self.pool.len()
                            ),
                        })?;
                let nul_rel = tail.iter().position(|&b| b == 0).ok_or_else(|| {
                    CohereTokenizerError::Invalid {
                        reason: format!(
                            "unterminated replacement string at pool_offset {pool_offset}"
                        ),
                    }
                })?;
                let repl = std::str::from_utf8(&tail[..nul_rel]).map_err(|err| {
                    CohereTokenizerError::Invalid {
                        reason: format!(
                            "non-UTF-8 replacement at pool_offset {pool_offset}: {err}"
                        ),
                    }
                })?;
                out.push_str(repl);
                i = next_i;
            } else {
                let ch = text
                    .get(i..)
                    .and_then(|s| s.chars().next())
                    .ok_or_else(|| CohereTokenizerError::Invalid {
                        reason: format!("UTF-8 cursor misaligned at byte offset {i}"),
                    })?;
                out.push(ch);
                i += ch.len_utf8();
            }
        }

        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Shared JSON parsing and O(N log N) BPE + ByteFallback core
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
struct RawAddedToken {
    id: u32,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawMerge {
    Pair(String, String),
    Joined(String),
}

#[derive(Debug, Deserialize)]
struct RawBpeModel {
    #[serde(rename = "type")]
    model_type: String,
    #[serde(default)]
    byte_fallback: bool,
    #[serde(default)]
    unk_token: Option<String>,
    vocab: HashMap<String, u32>,
    merges: Vec<RawMerge>,
}

#[derive(Debug, Deserialize)]
struct RawTokenizerFile {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    #[serde(default)]
    normalizer: Option<Value>,
    model: RawBpeModel,
}

fn parse_byte_token(piece: &str) -> Option<u8> {
    let bytes = piece.as_bytes();
    if bytes.len() == 6
        && bytes[0] == b'<'
        && bytes[1] == b'0'
        && bytes[2] == b'x'
        && bytes[5] == b'>'
    {
        u8::from_str_radix(&piece[3..5], 16).ok()
    } else {
        None
    }
}

fn extract_precompiled_normalizer(
    normalizer: Option<&Value>,
) -> Result<PrecompiledNormalizer, CohereTokenizerError> {
    let Some(val) = normalizer else {
        return Ok(PrecompiledNormalizer::identity());
    };
    if let Some(b64) = find_precompiled_b64(val) {
        return PrecompiledNormalizer::from_base64(b64);
    }
    Ok(PrecompiledNormalizer::identity())
}

fn find_precompiled_b64(val: &Value) -> Option<&str> {
    let obj = val.as_object()?;
    if obj.get("type").and_then(Value::as_str) == Some("Precompiled") {
        return obj.get("precompiled_charsmap").and_then(Value::as_str);
    }
    if obj.get("type").and_then(Value::as_str) == Some("Sequence") {
        for item in obj.get("normalizers")?.as_array()? {
            if let Some(found) = find_precompiled_b64(item) {
                return Some(found);
            }
        }
    }
    None
}

#[derive(Debug, Clone)]
struct BpeCore {
    vocab: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    id_to_byte: HashMap<u32, u8>,
    byte_token_ids: [Option<u32>; 256],
    merges: HashMap<(String, String), u32>,
    added_by_id: HashMap<u32, RawAddedToken>,
    added_by_content: Vec<RawAddedToken>,
    byte_fallback: bool,
    unk_token_id: Option<u32>,
    precompiled: PrecompiledNormalizer,
}

impl BpeCore {
    fn from_file(path: &Path) -> Result<Self, CohereTokenizerError> {
        let raw = fs::read_to_string(path).map_err(|source| CohereTokenizerError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_json_str(&raw, &path.display().to_string())
    }

    fn from_json_str(json: &str, source_label: &str) -> Result<Self, CohereTokenizerError> {
        let parsed: RawTokenizerFile =
            serde_json::from_str(json).map_err(|source| CohereTokenizerError::Json {
                path: source_label.to_owned(),
                source,
            })?;
        if parsed.model.model_type != "BPE" {
            return Err(CohereTokenizerError::Invalid {
                reason: format!(
                    "expected BPE tokenizer model in '{source_label}', got '{}'",
                    parsed.model.model_type
                ),
            });
        }

        let mut vocab = parsed.model.vocab;
        let mut id_to_token = HashMap::with_capacity(vocab.len() + parsed.added_tokens.len());
        let mut id_to_byte = HashMap::with_capacity(256);
        let mut byte_token_ids = [None; 256];

        for (piece, &id) in &vocab {
            id_to_token.insert(id, piece.clone());
            if let Some(byte_val) = parse_byte_token(piece) {
                id_to_byte.insert(id, byte_val);
                byte_token_ids[usize::from(byte_val)] = Some(id);
            }
        }

        let mut added_by_id = HashMap::with_capacity(parsed.added_tokens.len());
        let mut added_by_content = Vec::with_capacity(parsed.added_tokens.len());
        for tok in parsed.added_tokens {
            vocab.entry(tok.content.clone()).or_insert(tok.id);
            id_to_token
                .entry(tok.id)
                .or_insert_with(|| tok.content.clone());
            added_by_id.insert(tok.id, tok.clone());
            added_by_content.push(tok);
        }
        // Sort longest-first for greedy matching of added tokens.
        added_by_content.sort_by(|a, b| {
            b.content
                .len()
                .cmp(&a.content.len())
                .then_with(|| a.id.cmp(&b.id))
        });

        let mut merges = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, merge) in parsed.model.merges.into_iter().enumerate() {
            let (left, right) = match merge {
                RawMerge::Pair(a, b) => (a, b),
                RawMerge::Joined(s) => {
                    let Some((a, b)) = s.split_once(' ') else {
                        return Err(CohereTokenizerError::Invalid {
                            reason: format!("malformed merge rule '{s}' at rank {rank}"),
                        });
                    };
                    (a.to_owned(), b.to_owned())
                }
            };
            merges.insert((left, right), rank as u32);
        }

        let unk_token_id = parsed
            .model
            .unk_token
            .as_deref()
            .and_then(|u| vocab.get(u).copied());
        let precompiled = extract_precompiled_normalizer(parsed.normalizer.as_ref())?;

        Ok(Self {
            vocab,
            id_to_token,
            id_to_byte,
            byte_token_ids,
            merges,
            added_by_id,
            added_by_content,
            byte_fallback: parsed.model.byte_fallback,
            unk_token_id,
            precompiled,
        })
    }

    /// `O(N log N)` BPE merge + `ByteFallback` over a pre-normalized string.
    fn bpe_encode_normalized(
        &self,
        normalized: &str,
    ) -> Result<Vec<(String, u32)>, CohereTokenizerError> {
        if normalized.is_empty() {
            return Ok(Vec::new());
        }

        struct Node {
            sym: String,
            prev: Option<usize>,
            next: Option<usize>,
            version: u32,
            alive: bool,
        }

        let chars: Vec<char> = normalized.chars().collect();
        let n = chars.len();
        let mut nodes: Vec<Node> = Vec::with_capacity(n);
        for (idx, ch) in chars.into_iter().enumerate() {
            let mut s = String::with_capacity(ch.len_utf8());
            s.push(ch);
            nodes.push(Node {
                sym: s,
                prev: idx.checked_sub(1),
                next: if idx + 1 < n { Some(idx + 1) } else { None },
                version: 0,
                alive: true,
            });
        }

        // Min-heap ordered by `(merge_rank, left_index)` matching HF `tokenizers` BPE.
        type MergeCandidate = (u32, usize, u32, usize, u32);
        let mut heap: BinaryHeap<Reverse<MergeCandidate>> = BinaryHeap::with_capacity(n);
        for i in 0..n.saturating_sub(1) {
            if let Some(&rank) = self
                .merges
                .get(&(nodes[i].sym.clone(), nodes[i + 1].sym.clone()))
            {
                heap.push(Reverse((rank, i, 0, i + 1, 0)));
            }
        }

        while let Some(Reverse((_rank, l, lv, r, rv))) = heap.pop() {
            if !nodes[l].alive
                || !nodes[r].alive
                || nodes[l].version != lv
                || nodes[r].version != rv
                || nodes[l].next != Some(r)
            {
                continue;
            }

            let right_sym = std::mem::take(&mut nodes[r].sym);
            let right_next = nodes[r].next;
            nodes[r].alive = false;
            nodes[l].sym.push_str(&right_sym);
            nodes[l].version = nodes[l].version.wrapping_add(1);
            nodes[l].next = right_next;
            if let Some(rr) = right_next {
                nodes[rr].prev = Some(l);
            }

            if let Some(ll) = nodes[l].prev {
                if nodes[ll].alive {
                    if let Some(&new_rank) = self
                        .merges
                        .get(&(nodes[ll].sym.clone(), nodes[l].sym.clone()))
                    {
                        heap.push(Reverse((
                            new_rank,
                            ll,
                            nodes[ll].version,
                            l,
                            nodes[l].version,
                        )));
                    }
                }
            }
            if let Some(rr) = nodes[l].next {
                if nodes[rr].alive {
                    if let Some(&new_rank) = self
                        .merges
                        .get(&(nodes[l].sym.clone(), nodes[rr].sym.clone()))
                    {
                        heap.push(Reverse((
                            new_rank,
                            l,
                            nodes[l].version,
                            rr,
                            nodes[rr].version,
                        )));
                    }
                }
            }
        }

        let mut out = Vec::with_capacity(n);
        let mut cursor = Some(0usize);
        while let Some(idx) = cursor {
            let sym = &nodes[idx].sym;
            if let Some(&id) = self.vocab.get(sym.as_str()) {
                out.push((sym.clone(), id));
            } else if self.byte_fallback {
                for &b in sym.as_bytes() {
                    let Some(bid) = self.byte_token_ids[usize::from(b)] else {
                        return Err(CohereTokenizerError::Invalid {
                            reason: format!("missing byte fallback token <0x{b:02X}>"),
                        });
                    };
                    out.push((format!("<0x{b:02X}>"), bid));
                }
            } else if let Some(unk_id) = self.unk_token_id {
                out.push(("<unk>".to_owned(), unk_id));
            } else {
                return Err(CohereTokenizerError::Invalid {
                    reason: format!("out-of-vocabulary symbol '{sym}' without byte_fallback"),
                });
            }
            cursor = nodes[idx].next;
        }
        Ok(out)
    }

    /// Decode a slice of token pieces using SentencePiece's
    /// `Replace("▁", " ") -> ByteFallback -> Fuse -> Strip(" ", start=1, stop=0)` pipeline
    /// (without trailing `.trim()`).
    fn convert_tokens_to_string(&self, tokens: &[&str]) -> String {
        let mut out = String::new();
        let mut byte_buf: Vec<u8> = Vec::new();
        let flush_bytes = |buf: &mut Vec<u8>, dst: &mut String| {
            if !buf.is_empty() {
                dst.push_str(&String::from_utf8_lossy(buf));
                buf.clear();
            }
        };

        for &piece in tokens {
            if let Some(byte_val) = parse_byte_token(piece) {
                byte_buf.push(byte_val);
            } else {
                flush_bytes(&mut byte_buf, &mut out);
                for ch in piece.chars() {
                    if ch == METASPACE {
                        out.push(' ');
                    } else {
                        out.push(ch);
                    }
                }
            }
        }
        flush_bytes(&mut byte_buf, &mut out);
        out.strip_prefix(' ').map(str::to_owned).unwrap_or(out)
    }

    fn decode(
        &self,
        ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String, CohereTokenizerError> {
        let mut out = String::new();
        let mut byte_buf: Vec<u8> = Vec::new();
        let flush_bytes = |buf: &mut Vec<u8>, dst: &mut String| {
            if !buf.is_empty() {
                dst.push_str(&String::from_utf8_lossy(buf));
                buf.clear();
            }
        };

        for &id in ids {
            if let Some(added) = self.added_by_id.get(&id) {
                if skip_special_tokens && added.special {
                    continue;
                }
                flush_bytes(&mut byte_buf, &mut out);
                out.push_str(&added.content);
                continue;
            }
            if let Some(&byte_val) = self.id_to_byte.get(&id) {
                byte_buf.push(byte_val);
                continue;
            }
            let Some(piece) = self.id_to_token.get(&id) else {
                return Err(CohereTokenizerError::UnknownTokenId { id });
            };
            flush_bytes(&mut byte_buf, &mut out);
            for ch in piece.chars() {
                if ch == METASPACE {
                    out.push(' ');
                } else {
                    out.push(ch);
                }
            }
        }
        flush_bytes(&mut byte_buf, &mut out);
        Ok(out.strip_prefix(' ').map(str::to_owned).unwrap_or(out))
    }
}

// ---------------------------------------------------------------------------
// Main ASR tokenizer (`tokenizer.json`)
// ---------------------------------------------------------------------------

/// Main 16,384-token SentencePiece BPE tokenizer for `cohere_asr_v2`.
#[derive(Debug, Clone)]
pub struct CohereAsrV2Tokenizer {
    core: BpeCore,
    word_start_id: u32,
    start_of_context_id: u32,
    start_of_transcript_id: u32,
    pnc_id: u32,
    nopnc_id: u32,
    verbatim_id: u32,
    clean_id: u32,
    unklang_id: u32,
    eos_token_id: u32,
    pad_token_id: u32,
    language_ids: HashMap<String, u32>,
}

impl CohereAsrV2Tokenizer {
    /// Load `tokenizer.json` from a checkpoint directory.
    pub fn from_dir(dir: &Path) -> Result<Self, CohereTokenizerError> {
        Self::from_file(&dir.join("tokenizer.json"))
    }

    /// Load `tokenizer.json` from an explicit path.
    pub fn from_file(path: &Path) -> Result<Self, CohereTokenizerError> {
        let core = BpeCore::from_file(path)?;
        Self::from_core(core)
    }

    /// Parse `tokenizer.json` from a JSON string.
    pub fn from_json_str(json: &str, source_label: &str) -> Result<Self, CohereTokenizerError> {
        let core = BpeCore::from_json_str(json, source_label)?;
        Self::from_core(core)
    }

    fn from_core(core: BpeCore) -> Result<Self, CohereTokenizerError> {
        let require_id = |token: &str| -> Result<u32, CohereTokenizerError> {
            core.vocab
                .get(token)
                .copied()
                .ok_or_else(|| CohereTokenizerError::Invalid {
                    reason: format!("missing required token '{token}' in tokenizer.json"),
                })
        };

        let word_start_id = require_id("▁")?;
        let start_of_context_id = require_id("<|startofcontext|>")?;
        let start_of_transcript_id = require_id("<|startoftranscript|>")?;
        let pnc_id = require_id("<|pnc|>")?;
        let nopnc_id = require_id("<|nopnc|>")?;
        let verbatim_id = require_id("<|verbatim|>")?;
        let clean_id = require_id("<|clean|>")?;
        let unklang_id = require_id("<|unklang|>")?;
        let eos_token_id = require_id("<|endoftext|>")?;
        let pad_token_id = require_id("<pad>")?;

        let mut language_ids = HashMap::with_capacity(SUPPORTED_LANGUAGES.len());
        for lang in SUPPORTED_LANGUAGES {
            let tag = format!("<|{lang}|>");
            let id = require_id(&tag)?;
            language_ids.insert(lang.to_owned(), id);
        }

        Ok(Self {
            core,
            word_start_id,
            start_of_context_id,
            start_of_transcript_id,
            pnc_id,
            nopnc_id,
            verbatim_id,
            clean_id,
            unklang_id,
            eos_token_id,
            pad_token_id,
            language_ids,
        })
    }

    /// Vocabulary size (`16,384`).
    pub fn vocab_size(&self) -> usize {
        self.core.vocab.len()
    }

    /// Maximum token ID present in this tokenizer's vocabulary or added tokens.
    pub fn max_token_id(&self) -> Option<u32> {
        self.core.id_to_token.keys().copied().max()
    }

    /// Token ID of `"▁"` (`decoder_start_token_id = 13764`).
    pub const fn word_start_id(&self) -> u32 {
        self.word_start_id
    }

    /// Token ID of `<|endoftext|>` (`3`).
    pub const fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    /// Token ID of `<pad>` (`2`).
    pub const fn pad_token_id(&self) -> u32 {
        self.pad_token_id
    }

    /// Look up the token ID for a language tag or `<|unklang|>` when `None` / `""` / `"auto"`.
    pub fn language_token_id(&self, language: Option<&str>) -> Result<u32, CohereTokenizerError> {
        let Some(raw) = language else {
            return Ok(self.unklang_id);
        };
        let norm = raw.trim().to_ascii_lowercase();
        if norm.is_empty() || norm == "auto" {
            return Ok(self.unklang_id);
        }
        self.language_ids
            .get(&norm)
            .copied()
            .ok_or(CohereTokenizerError::UnsupportedLanguage { language: norm })
    }

    /// Build the exact 6-token decoder prompt IDs directly without passing through
    /// `Prepend("▁")` (which would otherwise double-prepend `13764`).
    pub fn prompt_ids(
        &self,
        language: Option<&str>,
        mode: TranscriptMode,
        pnc: bool,
    ) -> Result<[u32; 6], CohereTokenizerError> {
        let lang_id = self.language_token_id(language)?;
        let mode_id = match mode {
            TranscriptMode::Verbatim => self.verbatim_id,
            TranscriptMode::Clean => self.clean_id,
        };
        Ok([
            self.word_start_id,
            self.start_of_context_id,
            self.start_of_transcript_id,
            if pnc { self.pnc_id } else { self.nopnc_id },
            mode_id,
            lang_id,
        ])
    }

    /// Main normalizer sequence: `Precompiled -> Prepend("▁") -> Replace(" ", "▁")`
    /// with the exact empty-string guard before `Prepend("▁")`.
    pub fn normalize_main(&self, text: &str) -> Result<String, CohereTokenizerError> {
        if text.is_empty() {
            return Ok(String::new());
        }
        let s = self.core.precompiled.transform(text)?;
        if s.is_empty() {
            return Ok(String::new());
        }
        let mut out = String::with_capacity(3 + s.len() + 16);
        out.push(METASPACE);
        for ch in s.chars() {
            if ch == ' ' {
                out.push(METASPACE);
            } else {
                out.push(ch);
            }
        }
        Ok(out)
    }

    /// Tokenize raw text into BPE token pieces (including `<0xXX>` byte fallback pieces).
    pub fn tokenize_pieces(&self, text: &str) -> Result<Vec<String>, CohereTokenizerError> {
        let norm = self.normalize_main(text)?;
        let pairs = self.core.bpe_encode_normalized(&norm)?;
        Ok(pairs.into_iter().map(|(piece, _)| piece).collect())
    }

    /// Encode plain text (splitting on `added_tokens` first, matching HF `tokenizers`).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, CohereTokenizerError> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let mut ids = Vec::new();
        let mut plain_start = 0usize;
        let mut cursor = 0usize;

        while cursor < text.len() {
            if text.as_bytes()[cursor] == b'<' {
                let tail = &text[cursor..];
                if let Some(tok) = self
                    .core
                    .added_by_content
                    .iter()
                    .find(|t| tail.starts_with(&t.content))
                {
                    if cursor > plain_start {
                        let norm = self.normalize_main(&text[plain_start..cursor])?;
                        for (_, id) in self.core.bpe_encode_normalized(&norm)? {
                            ids.push(id);
                        }
                    }
                    ids.push(tok.id);
                    cursor += tok.content.len();
                    plain_start = cursor;
                    continue;
                }
            }
            let ch = text[cursor..].chars().next().expect("valid UTF-8 char");
            cursor += ch.len_utf8();
        }

        if plain_start < text.len() {
            let norm = self.normalize_main(&text[plain_start..])?;
            for (_, id) in self.core.bpe_encode_normalized(&norm)? {
                ids.push(id);
            }
        }
        Ok(ids)
    }

    /// Convert BPE token pieces to text via `Replace("▁", " ") -> ByteFallback -> Fuse -> Strip(1, 0)`.
    pub fn convert_tokens_to_string(&self, tokens: &[&str]) -> String {
        self.core.convert_tokens_to_string(tokens)
    }

    /// Decode token IDs, optionally skipping special tokens (no trailing `.trim()`).
    pub fn decode(
        &self,
        ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String, CohereTokenizerError> {
        self.core.decode(ids, skip_special_tokens)
    }

    /// Decode generated transcript token IDs matching `CohereAsrV2Processor.decode`
    /// (`skip_special_tokens = true` followed by `.trim()`).
    pub fn decode_transcript(&self, ids: &[u32]) -> Result<String, CohereTokenizerError> {
        Ok(self.decode(ids, true)?.trim().to_owned())
    }
}

// ---------------------------------------------------------------------------
// Alignment tokenizer (`alignment_tokenizer/tokenizer.json`) + NFKC casefold
// ---------------------------------------------------------------------------

/// Word-to-CTC-label mapping produced for forced alignment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MappedCtcLabels {
    /// Original split word strings (including punctuation-only words whose
    /// corresponding `word_labels` entry is empty).
    pub words: Vec<String>,
    /// Per-word non-blank CTC label IDs (`blank_id = 14964` stripped).
    pub word_labels: Vec<Vec<u32>>,
    /// Flattened non-blank CTC target sequence across all words.
    pub labels: Vec<u32>,
    /// Count of adjacent equal target IDs in `labels`.
    pub repeats: usize,
}

/// Alignment CTC tokenizer (`alignment_tokenizer/tokenizer.json`).
#[derive(Debug, Clone)]
pub struct CohereAsrV2AlignmentTokenizer {
    core: BpeCore,
    blank_id: u32,
    nd_no_re: Regex,
    cps_not_dot_re: Regex,
}

impl CohereAsrV2AlignmentTokenizer {
    /// Load `alignment_tokenizer/tokenizer.json` from a checkpoint directory.
    pub fn from_dir(dir: &Path) -> Result<Self, CohereTokenizerError> {
        Self::from_file(&dir.join("alignment_tokenizer").join("tokenizer.json"))
    }

    /// Load `alignment_tokenizer/tokenizer.json` from an explicit path.
    pub fn from_file(path: &Path) -> Result<Self, CohereTokenizerError> {
        let core = BpeCore::from_file(path)?;
        Self::from_core(core)
    }

    /// Parse `alignment_tokenizer/tokenizer.json` from a JSON string.
    pub fn from_json_str(json: &str, source_label: &str) -> Result<Self, CohereTokenizerError> {
        let core = BpeCore::from_json_str(json, source_label)?;
        Self::from_core(core)
    }

    fn from_core(core: BpeCore) -> Result<Self, CohereTokenizerError> {
        let blank_id = *core
            .vocab
            .get("▁")
            .ok_or_else(|| CohereTokenizerError::Invalid {
                reason: "missing CTC blank token '▁' in alignment_tokenizer/tokenizer.json"
                    .to_owned(),
            })?;
        let nd_no_re =
            Regex::new(r"^[\p{Nd}\p{No}]$").map_err(|err| CohereTokenizerError::Invalid {
                reason: format!("failed to compile [\\p{{Nd}}\\p{{No}}] regex: {err}"),
            })?;
        let cps_not_dot_re = Regex::new(r"^[[\p{C}\p{P}\p{S}]&&[^.]]$").map_err(|err| {
            CohereTokenizerError::Invalid {
                reason: format!("failed to compile punctuation filter regex: {err}"),
            }
        })?;

        Ok(Self {
            core,
            blank_id,
            nd_no_re,
            cps_not_dot_re,
        })
    }

    /// CTC blank token ID (`14,964` for `"▁"`).
    pub const fn blank_id(&self) -> u32 {
        self.blank_id
    }

    /// Maximum token ID present in this alignment tokenizer's vocabulary or added tokens.
    pub fn max_token_id(&self) -> Option<u32> {
        self.core.id_to_token.keys().copied().max()
    }

    /// Exact 7-step normalizer matching `alignment_tokenizer/tokenizer.json`.
    pub fn normalize_alignment(&self, text: &str) -> Result<String, CohereTokenizerError> {
        if text.is_empty() {
            return Ok(String::new());
        }

        // Step 1: Replace `[\s\x{1C}-\x{1F}]+` with `" "`.
        let mut chars: Vec<char> = Vec::with_capacity(text.len());
        let mut in_ws = false;
        for ch in text.chars() {
            if ch.is_whitespace() || matches!(ch, '\u{001C}'..='\u{001F}') {
                if !in_ws {
                    chars.push(' ');
                    in_ws = true;
                }
            } else {
                chars.push(ch);
                in_ws = false;
            }
        }

        let mut utf8_buf = [0u8; 4];
        let is_nd_no = |ch: char, buf: &mut [u8; 4]| -> bool {
            let s = ch.encode_utf8(buf);
            self.nd_no_re.is_match(s)
        };
        let is_cps_not_dot = |ch: char, buf: &mut [u8; 4]| -> bool {
            let s = ch.encode_utf8(buf);
            self.cps_not_dot_re.is_match(s)
        };

        // Step 2: Replace `(?<=[\p{Nd}\p{No}])\x{066B}(?=[\p{Nd}\p{No}])` with `"."`.
        for i in 0..chars.len() {
            if chars[i] == '\u{066B}'
                && i > 0
                && i + 1 < chars.len()
                && is_nd_no(chars[i - 1], &mut utf8_buf)
                && is_nd_no(chars[i + 1], &mut utf8_buf)
            {
                chars[i] = '.';
            }
        }

        // Step 3: Drop `[\p{C}\p{P}\p{S}]&&[^.]`, plus `.` unless flanked by `[\p{Nd}\p{No}]`.
        let mut filtered = String::with_capacity(chars.len());
        for (i, &ch) in chars.iter().enumerate() {
            if ch == '.' {
                let keep_dot = i > 0
                    && i + 1 < chars.len()
                    && is_nd_no(chars[i - 1], &mut utf8_buf)
                    && is_nd_no(chars[i + 1], &mut utf8_buf);
                if keep_dot {
                    filtered.push('.');
                }
            } else if !is_cps_not_dot(ch, &mut utf8_buf) {
                filtered.push(ch);
            }
        }

        // Step 4: Strip both ends (`char::is_whitespace`).
        let trimmed = filtered.trim();
        if trimmed.is_empty() {
            return Ok(String::new());
        }

        // Step 5: Precompiled Darts-clone trie normalizer.
        let pre = self.core.precompiled.transform(trimmed)?;
        if pre.is_empty() {
            return Ok(String::new());
        }

        // Steps 6 & 7: Prepend `"▁"` and replace `" "` with `"▁"`.
        let mut out = String::with_capacity(3 + pre.len() + 16);
        out.push(METASPACE);
        for ch in pre.chars() {
            if ch == ' ' {
                out.push(METASPACE);
            } else {
                out.push(ch);
            }
        }
        Ok(out)
    }

    /// Encode already-casefolded text using the alignment tokenizer (returning raw IDs
    /// before blank filtering).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, CohereTokenizerError> {
        let norm = self.normalize_alignment(text)?;
        let pairs = self.core.bpe_encode_normalized(&norm)?;
        Ok(pairs.into_iter().map(|(_, id)| id).collect())
    }

    /// Split `text` into words (token-by-token for `zh`/`ja` or CJK-majority auto-lang;
    /// `Metaspace` word split otherwise) and map each word via `NFKC + casefold` to
    /// non-blank CTC labels, matching `CohereAsrV2Processor._map_to_ctc_labels`.
    pub fn map_to_ctc_labels(
        &self,
        main_tokenizer: &CohereAsrV2Tokenizer,
        text: &str,
        language: Option<&str>,
    ) -> Result<MappedCtcLabels, CohereTokenizerError> {
        let normalized_lang = language.map(|l| l.trim().to_ascii_lowercase());
        let no_space = match normalized_lang.as_deref() {
            Some("ja" | "zh") => true,
            None | Some("" | "auto") => audio::is_chinese_or_japanese_script(text),
            Some(_) => false,
        };

        let raw_pieces: Vec<String> = if no_space {
            main_tokenizer.tokenize_pieces(text)?
        } else {
            let norm = main_tokenizer.normalize_main(text)?;
            split_metaspace(&norm)
        };

        let mut words = Vec::with_capacity(raw_pieces.len());
        let mut word_labels = Vec::with_capacity(raw_pieces.len());
        let mut labels = Vec::new();

        for piece in raw_pieces {
            let word = main_tokenizer.convert_tokens_to_string(&[piece.as_str()]);
            let folded = nfkc_casefold(&word);
            let raw_ids = self.encode(&folded)?;
            let ctc_ids: Vec<u32> = raw_ids
                .into_iter()
                .filter(|&id| id != self.blank_id)
                .collect();
            labels.extend_from_slice(&ctc_ids);
            words.push(word);
            word_labels.push(ctc_ids);
        }

        let repeats = labels.windows(2).filter(|w| w[0] == w[1]).count();
        Ok(MappedCtcLabels {
            words,
            word_labels,
            labels,
            repeats,
        })
    }
}

/// Split a `normalize_main` string on `'▁'` matching HF
/// `Metaspace(replacement='▁', prepend_scheme="never", split=true)`.
fn split_metaspace(normalized: &str) -> Vec<String> {
    let mut pieces = Vec::new();
    let mut current = String::new();
    for ch in normalized.chars() {
        if ch == METASPACE && !current.is_empty() {
            pieces.push(std::mem::take(&mut current));
        }
        current.push(ch);
    }
    if !current.is_empty() {
        pieces.push(current);
    }
    pieces
}

/// Full Unicode `NFKC` normalization followed by Unicode `CaseFolding` (`C + F`),
/// matching Python `unicodedata.normalize("NFKC", text).casefold()` across all
/// `1,112,064` Unicode scalar values (including German `"ß" -> "ss"` and Greek `'ς' -> 'σ'`).
pub fn nfkc_casefold(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.nfkc() {
        push_casefold_char(ch, &mut out);
    }
    out
}

fn push_casefold_char(ch: char, out: &mut String) {
    let cp = ch as u32;
    match cp {
        // Cherokee: casefold maps small Cherokee (AB70..=ABBF, 13F8..=13FD) to uppercase
        // Cherokee (13A0..=13F5), while Rust `to_lowercase` maps 13A0..=13F5 to AB70..=ABBF.
        0x13A0..=0x13F5 => out.push(ch),
        0x13F8..=0x13FD => {
            if let Some(c) = char::from_u32(cp - 8) {
                out.push(c);
            }
        }
        0xAB70..=0xABBF => {
            if let Some(c) = char::from_u32(cp - 0xAB70 + 0x13A0) {
                out.push(c);
            }
        }
        // Greek extended prosgegrammeni ranges.
        0x1F80..=0x1F8F => {
            if let Some(c) = char::from_u32(0x1F00 + (cp & 7)) {
                out.push(c);
                out.push('\u{03B9}');
            }
        }
        0x1F90..=0x1F9F => {
            if let Some(c) = char::from_u32(0x1F20 + (cp & 7)) {
                out.push(c);
                out.push('\u{03B9}');
            }
        }
        0x1FA0..=0x1FAF => {
            if let Some(c) = char::from_u32(0x1F60 + (cp & 7)) {
                out.push(c);
                out.push('\u{03B9}');
            }
        }
        // Individual Unicode CaseFolding (C+F) overrides after NFKC.
        0x00DF | 0x1E9E => out.push_str("ss"),
        0x01F0 => out.push_str("j\u{030C}"),
        0x0345 => out.push('\u{03B9}'),
        0x0390 => out.push_str("\u{03B9}\u{0308}\u{0301}"),
        0x03B0 => out.push_str("\u{03C5}\u{0308}\u{0301}"),
        0x03C2 => out.push('\u{03C3}'),
        0x1C80 => out.push('\u{0432}'),
        0x1C81 => out.push('\u{0434}'),
        0x1C82 => out.push('\u{043E}'),
        0x1C83 => out.push('\u{0441}'),
        0x1C84 | 0x1C85 => out.push('\u{0442}'),
        0x1C86 => out.push('\u{044A}'),
        0x1C87 => out.push('\u{0463}'),
        0x1C88 => out.push('\u{A64B}'),
        0x1E96 => out.push_str("h\u{0331}"),
        0x1E97 => out.push_str("t\u{0308}"),
        0x1E98 => out.push_str("w\u{030A}"),
        0x1E99 => out.push_str("y\u{030A}"),
        0x1F50 => out.push_str("\u{03C5}\u{0313}"),
        0x1F52 => out.push_str("\u{03C5}\u{0313}\u{0300}"),
        0x1F54 => out.push_str("\u{03C5}\u{0313}\u{0301}"),
        0x1F56 => out.push_str("\u{03C5}\u{0313}\u{0342}"),
        0x1FB2 => out.push_str("\u{1F70}\u{03B9}"),
        0x1FB3 | 0x1FBC => out.push_str("\u{03B1}\u{03B9}"),
        0x1FB4 => out.push_str("\u{03AC}\u{03B9}"),
        0x1FB6 => out.push_str("\u{03B1}\u{0342}"),
        0x1FB7 => out.push_str("\u{03B1}\u{0342}\u{03B9}"),
        0x1FC2 => out.push_str("\u{1F74}\u{03B9}"),
        0x1FC3 | 0x1FCC => out.push_str("\u{03B7}\u{03B9}"),
        0x1FC4 => out.push_str("\u{03AE}\u{03B9}"),
        0x1FC6 => out.push_str("\u{03B7}\u{0342}"),
        0x1FC7 => out.push_str("\u{03B7}\u{0342}\u{03B9}"),
        0x1FD2 => out.push_str("\u{03B9}\u{0308}\u{0300}"),
        0x1FD6 => out.push_str("\u{03B9}\u{0342}"),
        0x1FD7 => out.push_str("\u{03B9}\u{0308}\u{0342}"),
        0x1FE2 => out.push_str("\u{03C5}\u{0308}\u{0300}"),
        0x1FE4 => out.push_str("\u{03C1}\u{0313}"),
        0x1FE6 => out.push_str("\u{03C5}\u{0342}"),
        0x1FE7 => out.push_str("\u{03C5}\u{0308}\u{0342}"),
        0x1FF2 => out.push_str("\u{1F7C}\u{03B9}"),
        0x1FF3 | 0x1FFC => out.push_str("\u{03C9}\u{03B9}"),
        0x1FF4 => out.push_str("\u{03CE}\u{03B9}"),
        0x1FF6 => out.push_str("\u{03C9}\u{0342}"),
        0x1FF7 => out.push_str("\u{03C9}\u{0342}\u{03B9}"),
        _ => {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nfkc_casefold_handles_german_greek_ligatures_and_cherokee() {
        assert_eq!(nfkc_casefold("Straße"), "strasse");
        assert_eq!(nfkc_casefold("GROẞE"), "grosse");
        assert_eq!(nfkc_casefold("ΟΔΥΣΣΕΥΣ"), "οδυσσευσ");
        assert_eq!(nfkc_casefold("λόγος"), "λόγοσ");
        assert_eq!(nfkc_casefold("ﬁle ﬂow"), "file flow");
        assert_eq!(nfkc_casefold("\u{AB70}"), "\u{13A0}");
    }

    #[test]
    fn precompiled_rejects_malformed_blobs() {
        assert!(PrecompiledNormalizer::from_bytes(&[1, 2, 3]).is_err());
        // Non-multiple-of-4 trie_byte_len
        assert!(PrecompiledNormalizer::from_bytes(&[3, 0, 0, 0, 0, 0, 0]).is_err());
        // Truncated trie
        assert!(PrecompiledNormalizer::from_bytes(&[16, 0, 0, 0, 1, 2, 3, 4]).is_err());
        // Identity empty blob succeeds
        let id = PrecompiledNormalizer::from_bytes(&[]).unwrap();
        assert_eq!(id.transform("hello").unwrap(), "hello");
    }

    #[test]
    fn split_metaspace_preserves_leading_markers() {
        assert_eq!(
            split_metaspace("▁hello▁world▁▁x"),
            vec!["▁hello", "▁world", "▁", "▁x"]
        );
        assert!(split_metaspace("").is_empty());
    }
}
