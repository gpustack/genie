//! The byte-level BPE tokenizer the Qwen3.5 directory carries.
//!
//! `tokenizer.json` is read as written: the vocabulary, the merge list, the
//! added tokens, and the pre-tokenizer split pattern all come from the file.
//! Nothing about the vocabulary is assumed, so a directory with a different
//! vocabulary tokenizes with its own.
//!
//! # What this implements
//!
//! * The byte-level alphabet, where every byte maps to one printable character
//!   so any byte string is a valid word.
//! * The merge loop, which repeatedly joins the adjacent pair with the lowest
//!   merge rank.
//! * The pre-tokenizer split, so merges never run across a word boundary.
//!
//! # Normalization
//!
//! The normalizer in `tokenizer.json` is applied before the pre-tokenizer
//! splits. The reference normalizer is NFC, so a prompt carrying decomposed
//! combining marks is tokenized from its composed form. A document that
//! declares a normalizer this crate does not implement is refused by name,
//! because skipping it would silently tokenize different text than the
//! reference does.

use std::collections::HashMap;

use fancy_regex::Regex;
use serde::Deserialize;
use unicode_normalization::UnicodeNormalization;

/// Why a tokenizer directory could not be used.
#[derive(Debug)]
pub enum TokenizerError {
    /// The document could not be read.
    Io(String),
    /// The document is not valid JSON.
    Json(String),
    /// The model is not the byte-level BPE this crate implements.
    UnsupportedModel(String),
    /// The pre-tokenizer is not the one split this crate implements.
    UnsupportedPreTokenizer(String),
    /// The document declares a normalizer this crate does not implement.
    UnsupportedNormalizer(String),
    /// An added token is matched against text this build does not produce.
    UnsupportedAddedToken(String),
    /// A word produced a piece the vocabulary does not hold.
    UnknownPiece(String),
}

impl std::fmt::Display for TokenizerError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(reason) => write!(formatter, "cannot read the tokenizer: {reason}"),
            Self::Json(reason) => write!(formatter, "the tokenizer is not valid JSON: {reason}"),
            Self::UnsupportedModel(kind) => {
                write!(formatter, "the tokenizer model is '{kind}', not BPE")
            }
            Self::UnsupportedPreTokenizer(kind) => {
                write!(
                    formatter,
                    "the pre-tokenizer is '{kind}', not the byte-level split"
                )
            }
            Self::UnsupportedNormalizer(kind) => {
                write!(formatter, "the normalizer '{kind}' is not implemented")
            }
            Self::UnsupportedAddedToken(content) => write!(
                formatter,
                "the added token '{content}' is matched against normalized text"
            ),
            Self::UnknownPiece(piece) => {
                write!(formatter, "the vocabulary has no piece for '{piece}'")
            }
        }
    }
}

impl std::error::Error for TokenizerError {}

/// The parts of `tokenizer.json` this crate reads.
#[derive(Deserialize)]
struct Document {
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
    /// Absent in a document that declares no normalizer.
    #[serde(default)]
    normalizer: Option<Normalizer>,
    pre_tokenizer: PreTokenizer,
    model: BpeModel,
}

/// The normalizer block, which is `{"type": "NFC"}` in the reference files.
#[derive(Deserialize)]
struct Normalizer {
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Deserialize)]
struct AddedToken {
    id: u32,
    content: String,
    /// Whether the reference matches this token against normalized text.
    ///
    /// The special tokens this directory carries all declare `false`, so they
    /// are matched against the text as written. That matters because the
    /// pre-tokenizer pattern would otherwise cut them into ordinary pieces
    /// before anything looked for them.
    #[serde(default)]
    normalized: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PreTokenizer {
    Split {
        r#type: String,
        pattern: PreTokenizerPattern,
    },
    Sequence {
        pretokenizers: Vec<SequenceStep>,
    },
    Unknown {
        r#type: String,
    },
}

#[derive(Deserialize)]
#[serde(untagged)]
enum SequenceStep {
    Split {
        r#type: String,
        pattern: PreTokenizerPattern,
    },
    ByteLevel {
        #[allow(dead_code)]
        r#type: String,
    },
    Unknown {
        #[allow(dead_code)]
        r#type: String,
    },
}

#[derive(Deserialize)]
struct PreTokenizerPattern {
    #[serde(rename = "Regex")]
    regex: String,
}

#[derive(Deserialize)]
struct BpeModel {
    r#type: String,
    vocab: HashMap<String, u32>,
    merges: Vec<Merge>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Merge {
    Pair(String),
    Split([String; 2]),
}

/// One piece of the input text, as the pre-split scan produced it.
enum Segment<'a> {
    /// An added token, by index.
    Added(u32),
    /// Text that goes through the normalizer, the split and the merge loop.
    Plain(&'a str),
}

/// The piece each token id names, indexed by the id.
///
/// The vocabulary is a map from a piece to its id, and the decoder reads it
/// the other way round. The index is built once, when the tokenizer is
/// loaded, so the decoder's read is a read and not a walk.
///
/// The index is as long as the largest id the vocabulary names. A document
/// that names an id far outside the vocabulary's own range is malformed, and
/// sizing the index by such an id would ask for gigabytes, so the index
/// stops at a bound and the decoder walks the vocabulary for an id past it.
fn pieces_by_id(
    vocab: &HashMap<String, u32>,
    added: &HashMap<String, u32>,
) -> Vec<Option<Box<str>>> {
    let bound = vocab
        .len()
        .saturating_add(added.len())
        .saturating_mul(4)
        .saturating_add(1024);
    let mut pieces: Vec<Option<Box<str>>> = Vec::new();
    for (piece, id) in vocab {
        let slot = *id as usize;
        if slot >= bound {
            continue;
        }
        if slot >= pieces.len() {
            pieces.resize(slot + 1, None);
        }
        pieces[slot] = Some(piece.as_str().into());
    }
    // Index added tokens (`</think>`, `<tool_call>`, etc.) in the same `O(1)` table
    // without overwriting any vocabulary entry, preserving vocab-first precedence and
    // avoiding `O(|vocab|)` HashMap walks during streaming decode.
    for (piece, id) in added {
        let slot = *id as usize;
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

/// A loaded byte-level BPE tokenizer.
pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    /// The piece each token id names, indexed by the id.
    ///
    /// The vocabulary is keyed by piece, and the decoder asks the other way
    /// round: it has an id and wants the piece. A walk over the whole
    /// vocabulary per id is what the decoder used to do, and the engine
    /// decodes the answer again at every token, so the walk was the most
    /// expensive thing in a decode step that is not the device's.
    ///
    /// An id the vocabulary does not hold has no piece here, and the decoder
    /// falls back to the added tokens for it.
    pieces: Vec<Option<Box<str>>>,
    ranks: HashMap<(String, String), u32>,
    added: HashMap<String, u32>,
    /// The added tokens, longest first, for the pre-split scan.
    ///
    /// The order is what makes the scan deterministic when one added token is
    /// a prefix of another: the longest match at a position wins.
    scan: Vec<(String, u32)>,
    /// Which bytes an added token can begin with, so the scan skips the rest.
    starts: [bool; 256],
    split: Regex,
    byte_to_char: Box<[char; 256]>,
    char_to_byte: HashMap<char, u8>,
    normalizer: NormalizerKind,
}

/// Which normalizer the document declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NormalizerKind {
    /// Unicode Normalization Form C.
    Nfc,
    /// The document declared that no normalization happens.
    None,
}

impl Tokenizer {
    /// Read a `tokenizer.json`.
    pub fn from_json(document: &str) -> Result<Self, TokenizerError> {
        let parsed: Document = serde_json::from_str(document)
            .map_err(|error| TokenizerError::Json(error.to_string()))?;

        if parsed.model.r#type != "BPE" {
            return Err(TokenizerError::UnsupportedModel(parsed.model.r#type));
        }

        let normalizer = match parsed.normalizer.as_ref().map(|block| block.kind.as_str()) {
            None | Some("None") => NormalizerKind::None,
            Some("NFC") => NormalizerKind::Nfc,
            Some(other) => return Err(TokenizerError::UnsupportedNormalizer(other.to_string())),
        };

        let pattern = split_pattern(&parsed.pre_tokenizer)?;
        let split = Regex::new(&pattern)
            .map_err(|error| TokenizerError::Json(format!("bad split pattern: {error}")))?;

        let mut ranks = HashMap::with_capacity(parsed.model.merges.len());
        for (rank, merge) in parsed.model.merges.iter().enumerate() {
            let (left, right) = match merge {
                Merge::Pair(text) => split_pair(text),
                Merge::Split(pair) => (pair[0].clone(), pair[1].clone()),
            };
            ranks.insert((left, right), rank as u32);
        }

        let (byte_to_char, char_to_byte) = byte_alphabet();

        let added: HashMap<String, u32> = parsed
            .added_tokens
            .iter()
            .map(|token| (token.content.clone(), token.id))
            .collect();
        // A token that declares `normalized: true` is matched against the
        // normalized text, which is a different scan against different
        // offsets. This build matches every added token against the text as
        // written, so such a directory is refused rather than approximated.
        if let Some(token) = parsed.added_tokens.iter().find(|token| token.normalized) {
            return Err(TokenizerError::UnsupportedAddedToken(token.content.clone()));
        }
        let mut scan: Vec<(String, u32)> = added
            .iter()
            .filter(|(content, _)| !content.is_empty())
            .map(|(content, id)| (content.clone(), *id))
            .collect();
        // Longest first, so a token that is a prefix of another wins the
        // position it shares with it.
        scan.sort_by(|left, right| right.0.len().cmp(&left.0.len()).then(left.0.cmp(&right.0)));
        let mut starts = [false; 256];
        for (content, _) in &scan {
            if let Some(first) = content.as_bytes().first() {
                starts[*first as usize] = true;
            }
        }

        Ok(Self {
            pieces: pieces_by_id(&parsed.model.vocab, &added),
            vocab: parsed.model.vocab,
            ranks,
            added,
            scan,
            starts,
            split,
            byte_to_char: Box::new(byte_to_char),
            char_to_byte,
            normalizer,
        })
    }

    /// The vocabulary size, including the added tokens.
    pub fn len(&self) -> usize {
        self.vocab.len()
    }

    /// Whether the tokenizer holds no vocabulary at all.
    pub fn is_empty(&self) -> bool {
        self.vocab.is_empty()
    }

    /// The index a piece of text names, if this vocabulary holds it.
    ///
    /// Added tokens are checked first, because a special token also appears
    /// in the vocabulary and the added entry is the authoritative index. A
    /// caller uses this to resolve an identifier the directory records by
    /// name, such as the tokenizer's own end-of-sequence string, without
    /// knowing which kind of entry the model declared it as.
    pub fn id_of(&self, content: &str) -> Option<u32> {
        self.added
            .get(content)
            .or_else(|| self.vocab.get(content))
            .copied()
    }

    /// Turn text into the token indices the model consumes.
    ///
    /// Added tokens are recognized first. The pre-tokenizer pattern cuts
    /// `<|im_start|>` into ordinary letter and punctuation pieces, so a
    /// lookup that only ran per pre-tokenized word would hand the merge loop
    /// a special token in pieces and never produce its index. Matching them
    /// against the text as written, which is what their `normalized` flag
    /// asks for, keeps the delimiters whole.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        let mut tokens = Vec::new();
        let mut plain = String::new();
        for segment in self.segments(text) {
            match segment {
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

    /// Split the text into added-token matches and the plain text between.
    ///
    /// The scan walks left to right and takes the longest added token at each
    /// position, which is the same choice the reference makes when one
    /// added token is a prefix of another.
    fn segments<'a>(&self, text: &'a str) -> Vec<Segment<'a>> {
        let bytes = text.as_bytes();
        let mut out = Vec::new();
        let mut start = 0usize;
        let mut index = 0usize;
        while index < bytes.len() {
            if !self.starts[bytes[index] as usize] {
                index += 1;
                continue;
            }
            let rest = &text[index..];
            let Some((content, id)) = self
                .scan
                .iter()
                .find(|(content, _)| rest.starts_with(content))
            else {
                index += 1;
                continue;
            };
            if start < index {
                out.push(Segment::Plain(&text[start..index]));
            }
            out.push(Segment::Added(*id));
            index += content.len();
            start = index;
        }
        if start < bytes.len() {
            out.push(Segment::Plain(&text[start..]));
        }
        out
    }

    /// Normalize one plain segment and run the split and the merge loop.
    fn encode_plain(&self, tokens: &mut Vec<u32>, text: String) -> Result<(), TokenizerError> {
        if text.is_empty() {
            return Ok(());
        }
        let normalized: String = match self.normalizer {
            NormalizerKind::Nfc => text.nfc().collect(),
            NormalizerKind::None => text,
        };
        // The pre-tokenizer keeps each match and drops what falls between
        // them, so the pieces are the matches themselves.
        for found in self.split.find_iter(&normalized) {
            let word = found
                .map_err(|error| TokenizerError::Json(format!("the split failed: {error}")))?
                .as_str();
            for piece in self.bpe(word) {
                let id = self
                    .vocab
                    .get(&piece)
                    .copied()
                    .ok_or_else(|| TokenizerError::UnknownPiece(piece.clone()))?;
                tokens.push(id);
            }
        }
        Ok(())
    }

    /// The text one token stands for.
    pub fn decode(&self, tokens: &[u32]) -> Result<String, TokenizerError> {
        let bytes = self.decode_bytes(tokens)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// The bytes the tokens stand for, before UTF-8 is re-assembled.
    ///
    /// Byte-level pieces map back to their raw bytes, so a multi-byte
    /// character split across pieces survives until the caller joins them.
    /// Symbols outside the byte alphabet, such as special-token text, go
    /// through as their own UTF-8 bytes. An index outside the vocabulary is
    /// an error, not a silent gap.
    pub fn decode_bytes(&self, tokens: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        let mut bytes = Vec::new();
        for token in tokens {
            // The vocabulary's piece comes first and the added token's piece
            // is the fallback, which is the order the old walk used. An id
            // the index does not hold falls back to the walk, because the
            // index stops at a bound and a malformed document can name an id
            // past it.
            let piece = match self
                .pieces
                .get(*token as usize)
                .and_then(|piece| piece.as_deref())
            {
                Some(piece) => piece,
                None => self
                    .vocab
                    .iter()
                    .find(|(_, id)| **id == *token)
                    .map(|(piece, _)| piece.as_str())
                    .or_else(|| {
                        self.added
                            .iter()
                            .find(|(_, id)| **id == *token)
                            .map(|(piece, _)| piece.as_str())
                    })
                    .ok_or_else(|| TokenizerError::UnknownPiece(token.to_string()))?,
            };
            for symbol in piece.chars() {
                match self.char_to_byte.get(&symbol) {
                    Some(byte) => bytes.push(*byte),
                    None => bytes.extend_from_slice(symbol.encode_utf8(&mut [0u8; 4]).as_bytes()),
                }
            }
        }
        Ok(bytes)
    }

    /// The merge-ranked split of one pre-tokenized word.
    fn bpe(&self, word: &str) -> Vec<String> {
        let symbols: Vec<String> = word
            .bytes()
            .map(|byte| self.byte_to_char[byte as usize].to_string())
            .collect();

        let mut parts: Vec<String> = symbols;
        while let Some(best) = parts
            .windows(2)
            .filter_map(|pair| {
                self.ranks
                    .get(&(pair[0].clone(), pair[1].clone()))
                    .map(|rank| (*rank, pair[0].clone(), pair[1].clone()))
            })
            .min_by_key(|(rank, _, _)| *rank)
        {
            let (_, left, right) = best;
            let mut merged = Vec::with_capacity(parts.len());
            let mut index = 0usize;
            while index < parts.len() {
                if index + 1 < parts.len() && parts[index] == left && parts[index + 1] == right {
                    merged.push(format!("{left}{right}"));
                    index += 2;
                } else {
                    merged.push(std::mem::take(&mut parts[index]));
                    index += 1;
                }
            }
            parts = merged;
            if parts.len() == 1 {
                break;
            }
        }
        parts
    }
}

/// Pull the split pattern out of either shape the pre-tokenizer can take.
fn split_pattern(pre_tokenizer: &PreTokenizer) -> Result<String, TokenizerError> {
    match pre_tokenizer {
        PreTokenizer::Split { r#type, pattern } if r#type == "Split" => Ok(pattern.regex.clone()),
        PreTokenizer::Sequence { pretokenizers } => {
            for step in pretokenizers {
                if let SequenceStep::Split { r#type, pattern } = step {
                    if r#type == "Split" {
                        return Ok(pattern.regex.clone());
                    }
                }
            }
            Err(TokenizerError::UnsupportedPreTokenizer("sequence".into()))
        }
        PreTokenizer::Unknown { r#type } | PreTokenizer::Split { r#type, .. } => {
            Err(TokenizerError::UnsupportedPreTokenizer(r#type.clone()))
        }
    }
}

fn split_pair(text: &str) -> (String, String) {
    match text.split_once(' ') {
        Some((left, right)) => (left.to_string(), right.to_string()),
        None => (text.to_string(), String::new()),
    }
}

/// The GPT-2 byte-level alphabet: every byte gets one printable character.
///
/// Bytes that already have a safe printable form map to themselves. The rest
/// map to code points from 256 upward, in byte order, so the map is reversible
/// and every code point in it is valid on its own.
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

    // Everything left takes a code point from 256 upward, in byte order.
    // Byte zero is part of this order, so it is not handled separately: it
    // would shift every later byte onto the wrong code point.
    let mut next = 256u32;
    for byte in 0..256usize {
        if !assigned[byte] {
            byte_to_char[byte] = char::from_u32(next).expect("the range stays inside Unicode");
            next += 1;
        }
    }

    for (byte, symbol) in byte_to_char.iter().enumerate() {
        char_to_byte.insert(*symbol, byte as u8);
    }
    (byte_to_char, char_to_byte)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DOCUMENT: &str = r#"{
        "added_tokens": [],
        "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "."}},
        "model": {"type": "BPE", "vocab": {"a": 3, "Ã": 5, "©": 6}, "merges": []}
    }"#;

    fn tokenizer() -> Tokenizer {
        Tokenizer::from_json(DOCUMENT).expect("the document parses")
    }

    #[test]
    fn an_unknown_index_is_an_error_not_a_gap() {
        let error = tokenizer()
            .decode_bytes(&[3, 999])
            .expect_err("the unknown index must fail");
        assert!(matches!(error, TokenizerError::UnknownPiece(_)));
    }

    #[test]
    fn a_split_multibyte_character_reassembles_across_tokens() {
        // 'é' is the bytes C3 A9; the byte alphabet maps them to 'Ã' and
        // '©', which this vocabulary stores as two separate tokens.
        let text = tokenizer().decode(&[5, 6]).expect("the indices are known");
        assert_eq!(text, "é");
    }

    #[test]
    fn added_tokens_decode_via_indexed_pieces_without_overriding_vocab() {
        let doc = r#"{
            "added_tokens": [
                {"id": 7, "content": "<|im_end|>", "special": true},
                {"id": 3, "content": "OVERRIDE", "special": false}
            ],
            "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "."}},
            "model": {"type": "BPE", "vocab": {"a": 3, "Ã": 5, "©": 6}, "merges": []}
        }"#;
        let tok = Tokenizer::from_json(doc).expect("the document parses");
        assert_eq!(
            tok.decode_bytes(&[7]).expect("added token must be indexed"),
            b"<|im_end|>"
        );
        assert_eq!(
            tok.pieces.get(7).and_then(|p| p.as_deref()),
            Some("<|im_end|>")
        );
        // Existing vocab entry at id 3 must not be overwritten by added_tokens.
        assert_eq!(tok.decode_bytes(&[3]).expect("vocab entry intact"), b"a");
    }
}
