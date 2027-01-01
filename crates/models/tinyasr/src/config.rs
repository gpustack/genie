#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;
use serde_json::Value;
use thiserror::Error;

pub const MODEL_TYPE: &str = "tinyasr";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TinyAsrArchitecture {
    Zipformer,
    Zapformer,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct TinyAsrQuantizationConfig {
    pub group_size: usize,
    pub bits: u32,
    pub mode: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct TinyAsrConfig {
    pub format: String,
    pub runtime_config: BTreeMap<String, i64>,
    pub text_config: BTreeMap<String, String>,
    pub architecture: TinyAsrArchitecture,
    pub model_type: String,
    pub quantization: TinyAsrQuantizationConfig,
    #[serde(default)]
    pub runtime_overrides: Vec<Value>,
    #[serde(default)]
    pub runtime_sha256: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub source_file: Option<String>,
    #[serde(default)]
    pub source_sha256: Option<String>,
}

#[derive(Debug, Error)]
pub enum TinyAsrConfigError {
    #[error("I/O error reading '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON parse error in '{path}': {reason}")]
    Json { path: String, reason: String },
    #[error("invalid TinyASR config: {0}")]
    Invalid(String),
}

impl TinyAsrConfig {
    pub fn from_dir(dir: &Path) -> Result<Self, TinyAsrConfigError> {
        let path = dir.join("config.json");
        let raw = fs::read_to_string(&path).map_err(|source| TinyAsrConfigError::Io {
            path: path.display().to_string(),
            source,
        })?;
        raw.parse::<Self>().map_err(|err| match err {
            TinyAsrConfigError::Json { reason, .. } => TinyAsrConfigError::Json {
                path: path.display().to_string(),
                reason,
            },
            other => other,
        })
    }

    pub fn validate(&self) -> Result<(), TinyAsrConfigError> {
        if self.model_type != MODEL_TYPE {
            return Err(TinyAsrConfigError::Invalid(format!(
                "expected model_type '{MODEL_TYPE}', got '{}'",
                self.model_type
            )));
        }
        if !self.format.starts_with("TZF") {
            return Err(TinyAsrConfigError::Invalid(format!(
                "unsupported model format '{}'",
                self.format
            )));
        }
        if self.quantization.mode != "affine" {
            return Err(TinyAsrConfigError::Invalid(format!(
                "unsupported quantization mode '{}'",
                self.quantization.mode
            )));
        }
        if self.quantization.group_size != 64 {
            return Err(TinyAsrConfigError::Invalid(format!(
                "expected quantization group_size 64, got {}",
                self.quantization.group_size
            )));
        }
        if !matches!(self.quantization.bits, 4 | 5 | 6 | 8) {
            return Err(TinyAsrConfigError::Invalid(format!(
                "unsupported quantization bits {}",
                self.quantization.bits
            )));
        }

        let stacks = self.positive("n_stacks")? as usize;
        if stacks == 0 {
            return Err(TinyAsrConfigError::Invalid(
                "n_stacks must be greater than zero".to_owned(),
            ));
        }
        for key in [
            "shared",
            "lang_size",
            "n_langs",
            "vocab",
            "pos_dim",
            "decoder_dim",
            "joiner_dim",
            "context",
            "chunk",
        ] {
            self.positive(key)?;
        }
        self.non_negative("blank")?;
        self.non_negative("left_context")?;
        for stack in 0..stacks {
            for prefix in [
                "num_encoder_layers",
                "downsampling_factor",
                "feedforward_dim",
                "num_heads",
                "encoder_dim",
                "query_head_dim",
                "value_head_dim",
                "pos_head_dim",
                "cnn_module_kernel",
            ] {
                self.positive(&format!("{prefix}.{stack}"))?;
            }
        }

        let languages = self.positive("n_langs")? as usize;
        for index in 0..languages {
            let key = format!("lang.{index}");
            let language = self.text_config.get(&key).ok_or_else(|| {
                TinyAsrConfigError::Invalid(format!("missing text_config entry '{key}'"))
            })?;
            if language.is_empty() {
                return Err(TinyAsrConfigError::Invalid(format!(
                    "text_config entry '{key}' is empty"
                )));
            }
        }
        Ok(())
    }

    pub fn vocabulary_size(&self) -> Result<usize, TinyAsrConfigError> {
        Ok(self.positive("vocab")? as usize)
    }

    pub fn language_count(&self) -> Result<usize, TinyAsrConfigError> {
        Ok(self.positive("n_langs")? as usize)
    }

    fn positive(&self, key: &str) -> Result<i64, TinyAsrConfigError> {
        let value = self.runtime_value(key)?;
        if value <= 0 {
            return Err(TinyAsrConfigError::Invalid(format!(
                "runtime_config '{key}' must be greater than zero, got {value}"
            )));
        }
        Ok(value)
    }

    fn non_negative(&self, key: &str) -> Result<i64, TinyAsrConfigError> {
        let value = self.runtime_value(key)?;
        if value < 0 {
            return Err(TinyAsrConfigError::Invalid(format!(
                "runtime_config '{key}' must not be negative, got {value}"
            )));
        }
        Ok(value)
    }

    fn runtime_value(&self, key: &str) -> Result<i64, TinyAsrConfigError> {
        self.runtime_config.get(key).copied().ok_or_else(|| {
            TinyAsrConfigError::Invalid(format!("missing runtime_config entry '{key}'"))
        })
    }
}

impl std::str::FromStr for TinyAsrConfig {
    type Err = TinyAsrConfigError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let config: Self = serde_json::from_str(raw).map_err(|err| TinyAsrConfigError::Json {
            path: "config.json".to_owned(),
            reason: err.to_string(),
        })?;
        config.validate()?;
        Ok(config)
    }
}

pub fn is_tinyasr_directory(dir: &Path) -> bool {
    TinyAsrConfig::from_dir(dir).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    const VALID_CONFIG: &str = r#"{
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
    fn parses_valid_config() {
        let config = VALID_CONFIG.parse::<TinyAsrConfig>().unwrap();
        assert_eq!(config.architecture, TinyAsrArchitecture::Zipformer);
        assert_eq!(config.vocabulary_size().unwrap(), 4);
        assert_eq!(config.language_count().unwrap(), 1);
    }

    #[test]
    fn rejects_wrong_model_type() {
        let raw = VALID_CONFIG.replace("tinyasr", "other");
        assert!(raw.parse::<TinyAsrConfig>().is_err());
    }

    #[test]
    fn rejects_missing_language() {
        let raw = VALID_CONFIG.replace("\"n_langs\": 1", "\"n_langs\": 2");
        assert!(raw.parse::<TinyAsrConfig>().is_err());
    }

    #[test]
    fn rejects_unsupported_quantization() {
        let raw = VALID_CONFIG.replace("\"bits\": 8", "\"bits\": 3");
        assert!(raw.parse::<TinyAsrConfig>().is_err());
    }
}
