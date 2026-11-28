//! What a model directory records about generation and stopping.
//!
//! Both come from the files the converter copied beside the weights, and both
//! are read as written. Nothing here is keyed to a model size or to a model
//! name: a directory that records different values produces different
//! defaults, and a directory that records none produces the neutral ones.

use std::collections::BTreeSet;
use std::path::Path;

use serde::Deserialize;

use crate::tokenizer::Tokenizer;

/// Why the generation defaults could not be read.
#[derive(Debug)]
pub enum GenerationDefaultsError {
    /// A file the reader needs could not be read.
    Io { path: String, reason: String },
    /// A file the reader needs is not valid JSON.
    Json { path: String, reason: String },
    /// A field is present but not the shape this reader accepts.
    Invalid { path: String, reason: String },
}

impl std::fmt::Display for GenerationDefaultsError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { path, reason } => write!(formatter, "cannot read {path}: {reason}"),
            Self::Json { path, reason } => write!(formatter, "{path} is not valid JSON: {reason}"),
            Self::Invalid { path, reason } => write!(formatter, "{path} is not usable: {reason}"),
        }
    }
}

impl std::error::Error for GenerationDefaultsError {}

/// The fields of `generation_config.json` this reader takes.
#[derive(Debug, Default, Deserialize)]
struct RawGeneration {
    #[serde(default)]
    do_sample: Option<bool>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    eos_token_id: Option<serde_json::Value>,
}

/// The fields of `tokenizer_config.json` this reader takes.
#[derive(Debug, Default, Deserialize)]
struct RawTokenizerConfig {
    #[serde(default)]
    eos_token: Option<serde_json::Value>,
}

/// The model's own generation defaults, all optional.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GenerationDefaults {
    /// False selects the greedy path, which is temperature zero.
    pub do_sample: Option<bool>,
    pub temperature: Option<f32>,
    pub top_k: Option<i32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
}

impl GenerationDefaults {
    /// Read `generation_config.json` from a model directory.
    ///
    /// A directory without the file has no model defaults, which is not an
    /// error: the neutral defaults then stand.
    pub fn read(directory: &Path) -> Result<Self, GenerationDefaultsError> {
        let path = directory.join("generation_config.json");
        let Ok(document) = std::fs::read_to_string(&path) else {
            return Ok(Self::default());
        };
        let raw: RawGeneration =
            serde_json::from_str(&document).map_err(|error| GenerationDefaultsError::Json {
                path: path.display().to_string(),
                reason: error.to_string(),
            })?;
        Ok(Self {
            do_sample: raw.do_sample,
            temperature: raw.temperature,
            top_k: raw.top_k,
            top_p: raw.top_p,
            min_p: raw.min_p,
            repetition_penalty: raw.repetition_penalty,
            presence_penalty: raw.presence_penalty,
            frequency_penalty: raw.frequency_penalty,
        })
    }

    /// The stop identifiers `generation_config.json` records.
    ///
    /// The field is a scalar or a list; both are accepted, and anything else
    /// is an error naming the file rather than a silent empty set.
    pub fn eos_ids(directory: &Path) -> Result<StopIds, GenerationDefaultsError> {
        let path = directory.join("generation_config.json");
        let Ok(document) = std::fs::read_to_string(&path) else {
            return Ok(StopIds::default());
        };
        let raw: RawGeneration =
            serde_json::from_str(&document).map_err(|error| GenerationDefaultsError::Json {
                path: path.display().to_string(),
                reason: error.to_string(),
            })?;
        let mut ids = BTreeSet::new();
        match raw.eos_token_id {
            None => {}
            Some(value) => collect_ids(&value, &path.display().to_string(), &mut ids)?,
        }
        Ok(StopIds(ids))
    }
}

/// The stop identifiers a model directory records.
///
/// This is the union of three real sources and nothing else:
/// `config.json`'s `text_config.eos_token_id`, `generation_config.json`'s
/// `eos_token_id`, and the index of the tokenizer's own `eos_token` string.
/// Every other added token is an ordinary vocabulary entry and is not a stop
/// identifier.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StopIds(pub BTreeSet<u32>);

impl StopIds {
    /// Whether the union holds no identifier at all.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The identifiers, in ascending order.
    pub fn as_slice(&self) -> Vec<u32> {
        self.0.iter().copied().collect()
    }

    /// Whether `token` ends generation.
    pub fn contains(&self, token: u32) -> bool {
        self.0.contains(&token)
    }

    /// Add one identifier.
    pub fn insert(&mut self, token: u32) {
        self.0.insert(token);
    }
}

/// Read a scalar or a list of identifiers into `ids`.
fn collect_ids(
    value: &serde_json::Value,
    path: &str,
    ids: &mut BTreeSet<u32>,
) -> Result<(), GenerationDefaultsError> {
    match value {
        serde_json::Value::Null => Ok(()),
        serde_json::Value::Number(number) => {
            let id = number
                .as_u64()
                .ok_or_else(|| GenerationDefaultsError::Invalid {
                    path: path.to_string(),
                    reason: format!("the stop identifier {number} is not a whole number"),
                })?;
            ids.insert(id as u32);
            Ok(())
        }
        serde_json::Value::Array(items) => {
            for item in items {
                let id = item
                    .as_u64()
                    .ok_or_else(|| GenerationDefaultsError::Invalid {
                        path: path.to_string(),
                        reason: "a stop identifier is not a whole number".to_string(),
                    })?;
                ids.insert(id as u32);
            }
            Ok(())
        }
        other => Err(GenerationDefaultsError::Invalid {
            path: path.to_string(),
            reason: format!("the stop identifiers {other} are neither a number nor a list"),
        }),
    }
}

/// The stop identifiers the whole directory records.
///
/// A source that is missing contributes nothing, which is what makes a
/// text-only directory and a multimodal one both readable. A source that is
/// present and malformed is an error.
pub fn stop_ids(
    directory: &Path,
    tokenizer: &Tokenizer,
) -> Result<StopIds, GenerationDefaultsError> {
    let mut ids = GenerationDefaults::eos_ids(directory)?;

    let config_path = directory.join("config.json");
    let document =
        std::fs::read_to_string(&config_path).map_err(|error| GenerationDefaultsError::Io {
            path: config_path.display().to_string(),
            reason: error.to_string(),
        })?;
    let parsed: serde_json::Value =
        serde_json::from_str(&document).map_err(|error| GenerationDefaultsError::Json {
            path: config_path.display().to_string(),
            reason: error.to_string(),
        })?;
    if let Some(body) = parsed.get("text_config") {
        if let Some(value) = body.get("eos_token_id") {
            collect_ids(value, &config_path.display().to_string(), &mut ids.0)?;
        }
    }

    // The tokenizer names its own end-of-sequence as a string. Resolving it
    // through the vocabulary is what keeps the identifier in step with the
    // vocabulary this directory actually ships.
    let tokenizer_path = directory.join("tokenizer_config.json");
    if let Ok(document) = std::fs::read_to_string(&tokenizer_path) {
        let raw: RawTokenizerConfig =
            serde_json::from_str(&document).map_err(|error| GenerationDefaultsError::Json {
                path: tokenizer_path.display().to_string(),
                reason: error.to_string(),
            })?;
        if let Some(name) = raw.eos_token.as_ref().and_then(|value| value.as_str()) {
            if let Some(id) = tokenizer.id_of(name) {
                ids.insert(id);
            }
        }
    }

    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scalar_and_a_list_both_read_as_identifiers() {
        let mut ids = BTreeSet::new();
        collect_ids(&serde_json::json!(7), "x", &mut ids).expect("a scalar reads");
        collect_ids(&serde_json::json!([8, 9]), "x", &mut ids).expect("a list reads");
        assert_eq!(ids.into_iter().collect::<Vec<_>>(), vec![7, 8, 9]);
    }

    #[test]
    fn a_malformed_identifier_field_is_refused() {
        let mut ids = BTreeSet::new();
        let error = collect_ids(&serde_json::json!("im_end"), "x", &mut ids)
            .expect_err("a string is not an identifier");
        assert!(matches!(error, GenerationDefaultsError::Invalid { .. }));
    }
}
