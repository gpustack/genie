//! Exact `encode_record`, `render`, question option validation, and FP64 softmax
//! matching upstream `joint_schema_model.py`.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

use serde::ser::{SerializeMap, SerializeSeq, Serializer};
use serde::Serialize;
use serde_json::{Map, Value};

use crate::error::JointSchemaError;

/// Exact system prompt prepended to every Clef decision record.
pub const SYSTEM_PROMPT: &str = "Read the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.";

/// Default description for `noul` option `"true"`.
pub const DEFAULT_NOUL_TRUE_DESCRIPTION: &str = "The proposition is true or the answer is yes.";

/// Default description for `noul` option `"false"`.
pub const DEFAULT_NOUL_FALSE_DESCRIPTION: &str = "The proposition is false or the answer is no.";

/// Minimum allowed keys in a `choice` question's `criteria`.
pub const MIN_CHOICE_OPTIONS: usize = 1;

/// Maximum allowed keys in a `choice` question's `criteria`.
pub const MAX_CHOICE_OPTIONS: usize = 255;

/// Minimum allowed levels in a `score` question's `criteria`.
pub const MIN_SCORE_LEVELS: usize = 2;

/// Maximum allowed levels in a `score` question's `criteria`.
pub const MAX_SCORE_LEVELS: usize = 10;

/// Supported `JointSchemaHead` question primitives (`type_embedding` indices `0..3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum QuestionType {
    /// Yes/no probability question (`type_embedding` index `0`).
    Noul = 0,
    /// Discrete multi-option selection (`type_embedding` index `1`).
    Choice = 1,
    /// Ordered rubric score (`type_embedding` index `2`).
    Score = 2,
}

impl QuestionType {
    /// Wire name emitted inside `TYPE: <name>` schema fragments.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Noul => "noul",
            Self::Choice => "choice",
            Self::Score => "score",
        }
    }

    /// Embedding table index (`0`, `1`, or `2`).
    pub const fn embedding_index(self) -> usize {
        self as usize
    }
}

/// Optional description overrides for a `noul` question's `"true"` / `"false"` options.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NoulCriteria {
    /// Override for `"true"` (`None` keeps the default; `Some(Value::Null)` omits `"description"`).
    pub when_true: Option<Value>,
    /// Override for `"false"` (`None` keeps the default; `Some(Value::Null)` omits `"description"`).
    pub when_false: Option<Value>,
}

/// Backbone- and server-agnostic specification of one decision question.
#[derive(Debug, Clone, PartialEq)]
pub enum QuestionSpec {
    /// Yes/no probability question (`type: "noul"`).
    Noul {
        instructions: Option<Value>,
        criteria: Option<NoulCriteria>,
    },
    /// Discrete multi-option selection (`type: "choice"`, `1..=255` keys).
    Choice {
        instructions: Option<Value>,
        /// `(option_id, description)` pairs (sorted lexicographically by `option_id` during encoding).
        criteria: Vec<(String, Value)>,
    },
    /// Ordered rubric score (`type: "score"`, `2..=10` levels `"0"`..`"N-1"`).
    Score {
        instructions: Option<Value>,
        /// Ordered rubric level descriptions.
        criteria: Vec<Value>,
    },
}

impl QuestionSpec {
    /// The question primitive type.
    pub const fn question_type(&self) -> QuestionType {
        match self {
            Self::Noul { .. } => QuestionType::Noul,
            Self::Choice { .. } => QuestionType::Choice,
            Self::Score { .. } => QuestionType::Score,
        }
    }

    fn instructions(&self) -> Option<&Value> {
        match self {
            Self::Noul { instructions, .. }
            | Self::Choice { instructions, .. }
            | Self::Score { instructions, .. } => instructions.as_ref(),
        }
    }
}

/// Pre-expanded token sequence for one visual input (e.g. `[<|vision_start|>, <|image_pad|> * N, <|vision_end|>]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisualPlaceholder {
    /// Caller-owned index into the decoded image list.
    pub image_index: usize,
    /// Placeholder token IDs emitted verbatim into `input_ids`.
    pub tokens: Vec<u32>,
}

/// Named Jev placeholder asset substituted into rendered `state` text (or prepended if unreferenced).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetPlaceholder {
    /// Non-empty asset key matched against rendered `state` text (longest-key-first).
    pub key: String,
    /// Pre-expanded visual placeholder token sequence.
    pub placeholder: VisualPlaceholder,
}

/// Input record passed to [`encode_record`].
#[derive(Debug, Clone, PartialEq)]
pub struct RecordInput<'a> {
    /// Arbitrary JSON state value (`Value::String` is rendered verbatim; all other values use compact key-sorted JSON).
    pub state: &'a Value,
    /// Ordered `(question_id, QuestionSpec)` list preserving request insertion order.
    pub questions: &'a [(String, QuestionSpec)],
    /// Optional named Jev assets for single-pass longest-key-first substitution (or sorted prepending).
    pub assets: &'a [AssetPlaceholder],
    /// Optional positional Clef images prepended before `state` (matching `_encode_media`).
    pub images: &'a [VisualPlaceholder],
    /// Maximum total `input_ids.len()` permitted (context limit).
    pub max_length: usize,
    /// Optional independent cap on `state` token length before `max_length` truncation.
    pub max_state_tokens: Option<usize>,
}

/// Token span `[start, end)` inside [`EncodedRecord::input_ids`] occupied by one image placeholder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisualSpan {
    /// Inclusive start token index in `input_ids`.
    pub start: usize,
    /// Exclusive end token index in `input_ids` (guaranteed `end <= schema_offset`).
    pub end: usize,
    /// Caller-owned index of the image occupying this span.
    pub image_index: usize,
}

/// Encoded token spans and option metadata for one question inside [`EncodedRecord`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedQuestion {
    /// Original question identifier from the request.
    pub question_id: String,
    /// Question primitive (`noul`, `choice`, or `score`).
    pub question_type: QuestionType,
    /// Inclusive-start / exclusive-end token span of the rendered instruction in `input_ids`.
    pub question_span: (usize, usize),
    /// Per-option `(start, end)` token spans in `input_ids`, aligned with `option_ids`.
    pub option_spans: Vec<(usize, usize)>,
    /// Ordered option identifiers (`["true", "false"]`, sorted `choice` keys, or `"0"..N`).
    pub option_ids: Vec<String>,
}

/// Result of [`encode_record`], exposing exact `prefix_len`, `schema_offset`,
/// question/option spans, and visual spans for 3-track `(KV, GDN, memory)` caching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedRecord {
    /// Full prompt token sequence (`prefix + prefix_media + state + schema + suffix`).
    pub input_ids: Vec<u32>,
    /// Token length of the shared system+user header before any media or state tokens.
    pub prefix_len: usize,
    /// Token offset where `schema_ids` begins (`prefix_and_media_len + state_len`).
    pub schema_offset: usize,
    /// Encoded questions with absolute token spans (`>= schema_offset`).
    pub questions: Vec<EncodedQuestion>,
    /// Absolute visual spans in `input_ids` (every span satisfies `span.end <= schema_offset`).
    pub visual_spans: Vec<VisualSpan>,
}

/// Render a JSON value identically to `joint_schema_model.py:render`.
///
/// - `Value::String(s)` returns `s` verbatim without JSON quoting.
/// - All other JSON values serialize compactly (`separators=(",",":")`,
///   `ensure_ascii=False`) with all nested object keys recursively sorted in
///   lexicographical Unicode code-point order.
pub fn render(value: &Value) -> String {
    if let Value::String(text) = value {
        return text.clone();
    }
    serde_json::to_string(&SortedValue(value))
        .expect("serializing an in-memory serde_json::Value with sorted keys cannot fail")
}

struct SortedValue<'a>(&'a Value);

impl Serialize for SortedValue<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            Value::Null => serializer.serialize_unit(),
            Value::Bool(b) => serializer.serialize_bool(*b),
            Value::Number(n) => n.serialize(serializer),
            Value::String(s) => serializer.serialize_str(s),
            Value::Array(items) => {
                let mut seq = serializer.serialize_seq(Some(items.len()))?;
                for item in items {
                    seq.serialize_element(&SortedValue(item))?;
                }
                seq.end()
            }
            Value::Object(map) => {
                let mut entries: Vec<(&str, &Value)> =
                    map.iter().map(|(k, v)| (k.as_str(), v)).collect();
                entries.sort_unstable_by_key(|(a, _)| *a);
                let mut ser_map = serializer.serialize_map(Some(entries.len()))?;
                for (k, v) in entries {
                    ser_map.serialize_entry(k, &SortedValue(v))?;
                }
                ser_map.end()
            }
        }
    }
}

/// Resolve ordered `(option_id, optional_description)` pairs for one question,
/// matching `joint_schema_model.py:question_options` and SystemOne limits.
pub fn question_options(
    question_id: &str,
    question: &QuestionSpec,
) -> Result<Vec<(String, Option<Value>)>, JointSchemaError> {
    match question {
        QuestionSpec::Noul { criteria, .. } => {
            let mut when_true = Some(Value::String(DEFAULT_NOUL_TRUE_DESCRIPTION.to_owned()));
            let mut when_false = Some(Value::String(DEFAULT_NOUL_FALSE_DESCRIPTION.to_owned()));
            if let Some(overrides) = criteria {
                if let Some(val) = &overrides.when_true {
                    when_true = (!val.is_null()).then(|| val.clone());
                }
                if let Some(val) = &overrides.when_false {
                    when_false = (!val.is_null()).then(|| val.clone());
                }
            }
            Ok(vec![
                ("true".to_owned(), when_true),
                ("false".to_owned(), when_false),
            ])
        }
        QuestionSpec::Choice { criteria, .. } => {
            let mut sorted: BTreeMap<String, Option<Value>> = BTreeMap::new();
            for (key, value) in criteria {
                sorted.insert(key.clone(), (!value.is_null()).then(|| value.clone()));
            }
            if sorted.len() < MIN_CHOICE_OPTIONS || sorted.len() > MAX_CHOICE_OPTIONS {
                return Err(JointSchemaError::InvalidRequest(format!(
                    "choice question '{question_id}' must have between {MIN_CHOICE_OPTIONS} and {MAX_CHOICE_OPTIONS} options, got {}",
                    sorted.len()
                )));
            }
            Ok(sorted.into_iter().collect())
        }
        QuestionSpec::Score { criteria, .. } => {
            if criteria.len() < MIN_SCORE_LEVELS || criteria.len() > MAX_SCORE_LEVELS {
                return Err(JointSchemaError::InvalidRequest(format!(
                    "score question '{question_id}' must have between {MIN_SCORE_LEVELS} and {MAX_SCORE_LEVELS} levels, got {}",
                    criteria.len()
                )));
            }
            Ok(criteria
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    (index.to_string(), (!value.is_null()).then(|| value.clone()))
                })
                .collect())
        }
    }
}

enum StateSegment<'a> {
    Text(&'a str),
    Visual(&'a VisualPlaceholder),
}

fn truncate_state_atomic(state_ids: &mut Vec<u32>, spans: &mut Vec<VisualSpan>, limit: usize) {
    if state_ids.len() <= limit {
        return;
    }
    let mut effective_limit = limit;
    for span in spans.iter() {
        if span.start < effective_limit && span.end > effective_limit {
            effective_limit = span.start;
            break;
        }
    }
    state_ids.truncate(effective_limit);
    spans.retain(|span| span.end <= effective_limit);
}

/// Encode a decision record into piecewise-BPE token IDs and spans matching
/// `joint_schema_model.py:encode_record` token-for-token.
///
/// The caller supplies `tokenize`, which MUST encode text with
/// `add_special_tokens = false` (matching `tokenizer(text, add_special_tokens=False)`).
/// Each schema fragment is tokenized separately so BPE merge boundaries match
/// upstream Python exactly.
pub fn encode_record<E, F>(
    record: &RecordInput<'_>,
    mut tokenize: F,
) -> Result<EncodedRecord, JointSchemaError>
where
    E: std::fmt::Display,
    F: FnMut(&str) -> Result<Vec<u32>, E>,
{
    if record.questions.is_empty() {
        return Err(JointSchemaError::InvalidRequest(
            "at least one question is required".to_owned(),
        ));
    }
    if record.max_length == 0 {
        return Err(JointSchemaError::InvalidRequest(
            "max_length must be greater than zero".to_owned(),
        ));
    }

    let mut tok = |text: &str| -> Result<Vec<u32>, JointSchemaError> {
        tokenize(text)
            .map_err(|err| JointSchemaError::InvalidRequest(format!("tokenizer error: {err}")))
    };

    // 1. Piecewise schema encoding (exact match with `joint_schema_model.py`).
    let mut schema_ids = tok("\n\nSCHEMA FIELDS:\n")?;
    let mut raw_questions = Vec::with_capacity(record.questions.len());

    for (question_index, (question_id, question)) in record.questions.iter().enumerate() {
        if question_id.is_empty() {
            return Err(JointSchemaError::InvalidRequest(
                "question_id must not be empty".to_owned(),
            ));
        }
        let header = format!(
            "\nFIELD {}\nID: {question_id}\nTYPE: {}\nINSTRUCTION: ",
            question_index + 1,
            question.question_type().as_str()
        );
        schema_ids.extend(tok(&header)?);

        let question_start = schema_ids.len();
        let rendered_instruction = match question.instructions() {
            None | Some(Value::Null) => question_id.clone(),
            Some(Value::String(s)) if s.is_empty() => question_id.clone(),
            Some(other) => render(other),
        };
        schema_ids.extend(tok(&rendered_instruction)?);
        let question_end = schema_ids.len();
        if question_end == question_start {
            return Err(JointSchemaError::InvalidRequest(format!(
                "question '{question_id}' instruction produced zero tokens"
            )));
        }

        schema_ids.extend(tok("\nALLOWED OPTIONS:\n")?);

        let options = question_options(question_id, question)?;
        let mut option_spans = Vec::with_capacity(options.len());
        let mut option_ids = Vec::with_capacity(options.len());

        for (option_index, (option_id, description)) in options.into_iter().enumerate() {
            schema_ids.extend(tok(&format!("OPTION {}: ", option_index + 1))?);
            let option_start = schema_ids.len();
            let mut semantics = Map::new();
            semantics.insert("option_id".to_owned(), Value::String(option_id.clone()));
            if let Some(desc) = description {
                semantics.insert("description".to_owned(), desc);
            }
            let rendered_semantics = render(&Value::Object(semantics));
            schema_ids.extend(tok(&rendered_semantics)?);
            let option_end = schema_ids.len();
            if option_end == option_start {
                return Err(JointSchemaError::InvalidRequest(format!(
                    "question '{question_id}' option '{option_id}' produced zero tokens"
                )));
            }
            option_spans.push((option_start, option_end));
            option_ids.push(option_id);
            schema_ids.extend(tok("\n")?);
        }

        schema_ids.extend(tok("END FIELD\n")?);
        raw_questions.push(EncodedQuestion {
            question_id: question_id.clone(),
            question_type: question.question_type(),
            question_span: (question_start, question_end),
            option_spans,
            option_ids,
        });
    }

    // 2. Prefix and suffix fragments.
    let mut prefix_ids = tok(&format!(
        "<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n"
    ))?;
    let prefix_len = prefix_ids.len();
    let suffix_ids =
        tok("\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:")?;

    // 3. Validate assets & perform single-pass longest-key-first matching on rendered state.
    let state_text = render(record.state);
    let mut unique_assets: BTreeMap<&str, &VisualPlaceholder> = BTreeMap::new();
    for asset in record.assets {
        if asset.key.is_empty() {
            return Err(JointSchemaError::InvalidRequest(
                "asset key must not be empty".to_owned(),
            ));
        }
        if asset.placeholder.tokens.is_empty() {
            return Err(JointSchemaError::InvalidRequest(format!(
                "asset '{}' visual placeholder must not be empty",
                asset.key
            )));
        }
        if unique_assets
            .insert(asset.key.as_str(), &asset.placeholder)
            .is_some()
        {
            return Err(JointSchemaError::InvalidRequest(format!(
                "duplicate asset key '{}'",
                asset.key
            )));
        }
    }
    for image in record.images {
        if image.tokens.is_empty() {
            return Err(JointSchemaError::InvalidRequest(format!(
                "positional image {} visual placeholder must not be empty",
                image.image_index
            )));
        }
    }

    let mut state_segments: Vec<StateSegment<'_>> = Vec::new();
    let mut referenced_assets: BTreeSet<&str> = BTreeSet::new();

    if unique_assets.is_empty() {
        if !state_text.is_empty() {
            state_segments.push(StateSegment::Text(&state_text));
        }
    } else {
        let mut keys_longest_first: Vec<(&str, &VisualPlaceholder)> =
            unique_assets.iter().map(|(&k, &v)| (k, v)).collect();
        keys_longest_first.sort_unstable_by_key(|(k, _)| (Reverse(k.len()), *k));

        let mut first_byte_mask = [false; 256];
        for (k, _) in &keys_longest_first {
            if let Some(&b) = k.as_bytes().first() {
                first_byte_mask[usize::from(b)] = true;
            }
        }

        let state_bytes = state_text.as_bytes();
        let mut pos = 0usize;
        let mut text_start = 0usize;
        while pos < state_text.len() {
            let rest = &state_text[pos..];
            if first_byte_mask[usize::from(state_bytes[pos])] {
                if let Some(&(key, placeholder)) = keys_longest_first
                    .iter()
                    .find(|(k, _)| rest.starts_with(*k))
                {
                    if pos > text_start {
                        state_segments.push(StateSegment::Text(&state_text[text_start..pos]));
                    }
                    state_segments.push(StateSegment::Visual(placeholder));
                    referenced_assets.insert(key);
                    pos += key.len();
                    text_start = pos;
                    continue;
                }
            }
            let ch_len = rest.chars().next().map_or(1, char::len_utf8);
            pos += ch_len;
        }
        if text_start < state_text.len() {
            state_segments.push(StateSegment::Text(&state_text[text_start..]));
        }
    }

    // 4. Prepend positional `images` (in order) + unreferenced `assets` (sorted by key) before state.
    let mut visual_spans: Vec<VisualSpan> = Vec::new();
    let mut had_prefix_media = false;

    for image in record.images {
        let start = prefix_ids.len();
        prefix_ids.extend_from_slice(&image.tokens);
        let end = prefix_ids.len();
        visual_spans.push(VisualSpan {
            start,
            end,
            image_index: image.image_index,
        });
        had_prefix_media = true;
    }

    for (key, placeholder) in &unique_assets {
        if referenced_assets.contains(key) {
            continue;
        }
        let start = prefix_ids.len();
        prefix_ids.extend_from_slice(&placeholder.tokens);
        let end = prefix_ids.len();
        visual_spans.push(VisualSpan {
            start,
            end,
            image_index: placeholder.image_index,
        });
        had_prefix_media = true;
    }

    if had_prefix_media {
        prefix_ids.extend(tok("\n")?);
    }

    // 5. Tokenize state segments into `state_ids` + relative visual spans.
    let mut state_ids: Vec<u32> = Vec::new();
    let mut state_spans: Vec<VisualSpan> = Vec::new();
    for segment in state_segments {
        match segment {
            StateSegment::Text(text) => {
                state_ids.extend(tok(text)?);
            }
            StateSegment::Visual(placeholder) => {
                let start = state_ids.len();
                state_ids.extend_from_slice(&placeholder.tokens);
                let end = state_ids.len();
                state_spans.push(VisualSpan {
                    start,
                    end,
                    image_index: placeholder.image_index,
                });
            }
        }
    }

    // 6. Atomic visual-span truncation for `max_state_tokens` and `max_length`.
    if let Some(cap) = record.max_state_tokens {
        truncate_state_atomic(&mut state_ids, &mut state_spans, cap);
    }

    let fixed_length = prefix_ids.len() + schema_ids.len() + suffix_ids.len();
    if fixed_length > record.max_length {
        return Err(JointSchemaError::PromptTooLong {
            fixed_tokens: fixed_length,
            max_length: record.max_length,
        });
    }
    let state_budget = record.max_length - fixed_length;
    truncate_state_atomic(&mut state_ids, &mut state_spans, state_budget);

    // 7. Shift spans into final `input_ids` coordinates.
    let state_offset = prefix_ids.len();
    for span in state_spans {
        visual_spans.push(VisualSpan {
            start: span.start + state_offset,
            end: span.end + state_offset,
            image_index: span.image_index,
        });
    }

    let schema_offset = prefix_ids.len() + state_ids.len();
    let questions: Vec<EncodedQuestion> = raw_questions
        .into_iter()
        .map(|q| EncodedQuestion {
            question_id: q.question_id,
            question_type: q.question_type,
            question_span: (
                q.question_span.0 + schema_offset,
                q.question_span.1 + schema_offset,
            ),
            option_spans: q
                .option_spans
                .into_iter()
                .map(|(s, e)| (s + schema_offset, e + schema_offset))
                .collect(),
            option_ids: q.option_ids,
        })
        .collect();

    let mut input_ids = Vec::with_capacity(
        prefix_ids.len() + state_ids.len() + schema_ids.len() + suffix_ids.len(),
    );
    input_ids.extend_from_slice(&prefix_ids);
    input_ids.extend_from_slice(&state_ids);
    input_ids.extend_from_slice(&schema_ids);
    input_ids.extend_from_slice(&suffix_ids);

    if input_ids.is_empty() || questions.is_empty() {
        return Err(JointSchemaError::InvalidRequest(
            "record produced no model input or questions".to_owned(),
        ));
    }

    Ok(EncodedRecord {
        input_ids,
        prefix_len,
        schema_offset,
        questions,
        visual_spans,
    })
}

/// Numerically stable FP64 softmax converting per-option logits into probabilities.
///
/// Guarantees finite probabilities summing to `1.0` with zero NaN/Inf even on
/// extreme logits.
pub fn logits_to_probabilities(logits: &[f32]) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let max_val = logits
        .iter()
        .map(|&v| f64::from(v))
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_val.is_finite() {
        let uniform = 1.0 / (logits.len() as f64);
        return vec![uniform; logits.len()];
    }
    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0_f64;
    for &v in logits {
        let shifted = f64::from(v) - max_val;
        let e = if shifted.is_finite() {
            shifted.exp()
        } else {
            0.0
        };
        exps.push(e);
        sum += e;
    }
    if !sum.is_finite() || sum <= 0.0 {
        let uniform = 1.0 / (logits.len() as f64);
        return vec![uniform; logits.len()];
    }
    for e in &mut exps {
        *e /= sum;
    }
    exps
}
