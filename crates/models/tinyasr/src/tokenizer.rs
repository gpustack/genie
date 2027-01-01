#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;

use thiserror::Error;

use crate::config::{TinyAsrConfig, TinyAsrConfigError};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TinyAsrTokenizer {
    pieces: Vec<String>,
}

#[derive(Debug, Error)]
pub enum TinyAsrTokenizerError {
    #[error("I/O error reading '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON parse error in '{path}': {reason}")]
    Json { path: String, reason: String },
    #[error(transparent)]
    Config(#[from] TinyAsrConfigError),
    #[error("invalid TinyASR tokenizer: {0}")]
    Invalid(String),
}

impl TinyAsrTokenizer {
    pub fn from_dir(dir: &Path, config: &TinyAsrConfig) -> Result<Self, TinyAsrTokenizerError> {
        let path = dir.join("tokens.json");
        let raw = fs::read_to_string(&path).map_err(|source| TinyAsrTokenizerError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_str(&raw, config).map_err(|err| match err {
            TinyAsrTokenizerError::Json { reason, .. } => TinyAsrTokenizerError::Json {
                path: path.display().to_string(),
                reason,
            },
            other => other,
        })
    }

    pub fn from_str(raw: &str, config: &TinyAsrConfig) -> Result<Self, TinyAsrTokenizerError> {
        let pieces: Vec<String> =
            serde_json::from_str(raw).map_err(|err| TinyAsrTokenizerError::Json {
                path: "tokens.json".to_owned(),
                reason: err.to_string(),
            })?;
        if pieces.is_empty() {
            return Err(TinyAsrTokenizerError::Invalid(
                "token table is empty".to_owned(),
            ));
        }
        if pieces.iter().any(|piece| piece.is_empty()) {
            return Err(TinyAsrTokenizerError::Invalid(
                "token table contains an empty piece".to_owned(),
            ));
        }
        let expected = config.vocabulary_size()?;
        if pieces.len() != expected {
            return Err(TinyAsrTokenizerError::Invalid(format!(
                "token count {} does not match runtime vocab {expected}",
                pieces.len()
            )));
        }
        Ok(Self { pieces })
    }

    pub fn pieces(&self) -> &[String] {
        &self.pieces
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: &str = r#"{
      "format": "TZF3",
      "runtime_config": {
        "shared": 32, "lang_size": 1024, "n_langs": 1, "vocab": 4,
        "pos_dim": 48, "decoder_dim": 512, "joiner_dim": 512,
        "context": 2, "blank": 0, "left_context": 128, "chunk": 16,
        "num_encoder_layers.0": 2, "downsampling_factor.0": 1,
        "feedforward_dim.0": 512, "num_heads.0": 4, "encoder_dim.0": 192,
        "query_head_dim.0": 32, "value_head_dim.0": 12,
        "pos_head_dim.0": 4, "cnn_module_kernel.0": 31, "n_stacks": 1
      },
      "text_config": { "lang.0": "en" },
      "architecture": "zipformer",
      "model_type": "tinyasr",
      "quantization": { "group_size": 64, "bits": 8, "mode": "affine" }
    }"#;

    #[test]
    fn validates_token_count() {
        let config = CONFIG.parse::<TinyAsrConfig>().unwrap();
        let tokenizer = TinyAsrTokenizer::from_str(r#"["<blk>", "a", "b", "c"]"#, &config).unwrap();
        assert_eq!(tokenizer.len(), 4);
        assert!(TinyAsrTokenizer::from_str(r#"["<blk>", "a"]"#, &config).is_err());
    }
}
