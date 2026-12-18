#![forbid(unsafe_code)]

//! Configuration schema and strict validation for `clover_moe` (`CloverMoeModelLM`).

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

/// Canonical Hugging Face `model_type` for Clover MoE checkpoints.
pub const MODEL_TYPE: &str = "clover_moe";

/// Recognized Hugging Face `architectures` entries for Clover MoE checkpoints.
pub const ARCHITECTURES: &[&str] = &["CloverMoeModelLM"];

/// Supported affine quantization mode string.
pub const QUANT_MODE: &str = "affine";

/// Native affine group size for GPU linear kernels.
pub const QUANT_GROUP_64: usize = 64;

/// Affine group size expanded 2x at load time into [`QUANT_GROUP_64`].
pub const QUANT_GROUP_128: usize = 128;

/// Default Clover block size (`32`).
pub const DEFAULT_BLOCK_SIZE: usize = 32;

/// Default Clover mask placeholder token ID.
pub const DEFAULT_MASK_TOKEN_ID: u32 = 151_669;

/// Default Clover `</think>` token ID.
pub const DEFAULT_THINK_END_TOKEN_ID: u32 = 248_069;

/// Default Clover LowConfidence denoising threshold.
pub const DEFAULT_DENOISING_THRESHOLD: f32 = 0.95;

/// Default Clover block-level MoE coreset cumulative probability cutoff.
pub const DEFAULT_CORESET_TOP_P: f32 = 0.9;

/// Supported affine quantization bit widths.
const SUPPORTED_BITS: &[u32] = &[4, 5, 6, 8];

/// Supported affine quantization group sizes.
const SUPPORTED_GROUP_SIZES: &[usize] = &[QUANT_GROUP_64, QUANT_GROUP_128];

/// Validation and parsing errors for Clover configuration files.
#[derive(Debug)]
pub enum CloverConfigError {
    /// Failed reading a configuration file from disk.
    Io {
        path: String,
        source: std::io::Error,
    },
    /// Failed deserializing configuration JSON.
    Parse { path: String, reason: String },
    /// Required configuration field was absent or null.
    MissingField { field: String },
    /// Field value violated an architectural or numerical invariant.
    Invalid { field: String, reason: String },
}

impl fmt::Display for CloverConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "failed to read config '{path}': {source}"),
            Self::Parse { path, reason } => write!(f, "failed to parse config '{path}': {reason}"),
            Self::MissingField { field } => write!(f, "missing required config field '{field}'"),
            Self::Invalid { field, reason } => {
                write!(f, "invalid config field '{field}': {reason}")
            }
        }
    }
}

impl std::error::Error for CloverConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Decoder layer attention mechanism.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CloverLayerType {
    /// Bidirectional/causal Gated DeltaNet (`BD-GDN`) layer.
    LinearAttention,
    /// Grouped-query full-attention layer (`GQA` with output gate).
    FullAttention,
}

impl CloverLayerType {
    /// Parse a Hugging Face `layer_types` entry.
    pub fn parse(raw: &str) -> Result<Self, CloverConfigError> {
        match raw {
            "linear_attention" => Ok(Self::LinearAttention),
            "full_attention" => Ok(Self::FullAttention),
            other => Err(CloverConfigError::Invalid {
                field: "layer_types".to_owned(),
                reason: format!("unsupported layer type '{other}'"),
            }),
        }
    }
}

/// Block denoising configuration parsed from `denoising_config`.
#[derive(Debug, Clone, PartialEq)]
pub struct CloverDenoisingConfig {
    pub algorithm: String,
    pub threshold: f32,
}

impl Default for CloverDenoisingConfig {
    fn default() -> Self {
        Self {
            algorithm: "low_confidence".to_owned(),
            threshold: DEFAULT_DENOISING_THRESHOLD,
        }
    }
}

impl CloverDenoisingConfig {
    fn validate(&self) -> Result<(), CloverConfigError> {
        if !self.threshold.is_finite() || !(0.0..=1.0).contains(&self.threshold) {
            return Err(CloverConfigError::Invalid {
                field: "denoising_config.threshold".to_owned(),
                reason: format!(
                    "expected finite threshold in [0.0, 1.0], got {}",
                    self.threshold
                ),
            });
        }
        Ok(())
    }
}

/// Partial rotary position embedding parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct CloverRopeConfig {
    pub rope_type: String,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
}

impl Default for CloverRopeConfig {
    fn default() -> Self {
        Self {
            rope_type: "default".to_owned(),
            rope_theta: 10_000_000.0,
            partial_rotary_factor: 0.25,
        }
    }
}

impl CloverRopeConfig {
    /// Rotary dimension (`head_dim * partial_rotary_factor`) validated to be positive and even.
    pub fn rotary_dim(&self, head_dim: usize) -> Result<usize, CloverConfigError> {
        let raw = (head_dim as f64) * self.partial_rotary_factor;
        let dim = raw.round() as usize;
        if dim == 0 || dim > head_dim || !dim.is_multiple_of(2) || (raw - dim as f64).abs() > 1e-6 {
            return Err(CloverConfigError::Invalid {
                field: "rope_parameters.partial_rotary_factor".to_owned(),
                reason: format!(
                    "partial_rotary_factor {} on head_dim {head_dim} does not yield a valid even rotary_dim",
                    self.partial_rotary_factor
                ),
            });
        }
        Ok(dim)
    }

    fn from_root(obj: &serde_json::Map<String, Value>) -> Result<Self, CloverConfigError> {
        let rope_obj = obj.get("rope_parameters").and_then(Value::as_object);
        let rope_type = rope_obj
            .and_then(|r| r.get("rope_type").or_else(|| r.get("type")))
            .and_then(Value::as_str)
            .unwrap_or("default")
            .to_owned();
        let rope_theta = rope_obj
            .and_then(|r| r.get("rope_theta"))
            .or_else(|| obj.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(10_000_000.0);
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(CloverConfigError::Invalid {
                field: "rope_parameters.rope_theta".to_owned(),
                reason: format!("expected positive finite rope_theta, got {rope_theta}"),
            });
        }
        let partial_rotary_factor = rope_obj
            .and_then(|r| r.get("partial_rotary_factor"))
            .or_else(|| obj.get("partial_rotary_factor"))
            .and_then(Value::as_f64)
            .unwrap_or(0.25);
        if !partial_rotary_factor.is_finite()
            || partial_rotary_factor <= 0.0
            || partial_rotary_factor > 1.0
        {
            return Err(CloverConfigError::Invalid {
                field: "rope_parameters.partial_rotary_factor".to_owned(),
                reason: format!("expected value in (0, 1], got {partial_rotary_factor}"),
            });
        }
        Ok(Self {
            rope_type,
            rope_theta,
            partial_rotary_factor,
        })
    }
}

/// Per-module affine quantization override entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloverModuleQuantization {
    pub bits: u32,
    pub group_size: usize,
    pub mode: String,
}

impl CloverModuleQuantization {
    fn validate(&self, field: &str) -> Result<(), CloverConfigError> {
        if self.mode != QUANT_MODE {
            return Err(CloverConfigError::Invalid {
                field: format!("{field}.mode"),
                reason: format!(
                    "unsupported quantization mode '{}', expected '{QUANT_MODE}'",
                    self.mode
                ),
            });
        }
        if !SUPPORTED_BITS.contains(&self.bits) {
            return Err(CloverConfigError::Invalid {
                field: format!("{field}.bits"),
                reason: format!(
                    "unsupported bit width {}, expected one of {SUPPORTED_BITS:?}",
                    self.bits
                ),
            });
        }
        if !SUPPORTED_GROUP_SIZES.contains(&self.group_size) {
            return Err(CloverConfigError::Invalid {
                field: format!("{field}.group_size"),
                reason: format!(
                    "unsupported group_size {}, expected one of {SUPPORTED_GROUP_SIZES:?}",
                    self.group_size
                ),
            });
        }
        Ok(())
    }
}

/// Checkpoint quantization defaults plus per-module overrides.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CloverQuantizationConfig {
    pub mode: String,
    pub bits: u32,
    pub group_size: usize,
    /// Map from module key prefix to `Some(override)` or `None` (unquantized / `false`).
    pub overrides: BTreeMap<String, Option<CloverModuleQuantization>>,
}

impl CloverQuantizationConfig {
    /// Parse a JSON `quantization` / `quantization_config` object.
    pub fn from_value(value: &Value) -> Result<Self, CloverConfigError> {
        let obj = value
            .as_object()
            .ok_or_else(|| CloverConfigError::Invalid {
                field: "quantization".to_owned(),
                reason: "must be a JSON object".to_owned(),
            })?;
        if let Some(method) = obj.get("quant_method").and_then(Value::as_str) {
            if method != QUANT_MODE {
                return Err(CloverConfigError::Invalid {
                    field: "quantization.quant_method".to_owned(),
                    reason: format!("unsupported quant_method '{method}', expected '{QUANT_MODE}'"),
                });
            }
        }
        let mode = match obj.get("mode") {
            None | Some(Value::Null) => QUANT_MODE.to_owned(),
            Some(v) => v
                .as_str()
                .ok_or_else(|| CloverConfigError::Invalid {
                    field: "quantization.mode".to_owned(),
                    reason: "must be a string".to_owned(),
                })?
                .to_owned(),
        };
        let bits_u64 = obj.get("bits").and_then(Value::as_u64).ok_or_else(|| {
            CloverConfigError::MissingField {
                field: "quantization.bits".to_owned(),
            }
        })?;
        let bits = u32::try_from(bits_u64).map_err(|_| CloverConfigError::Invalid {
            field: "quantization.bits".to_owned(),
            reason: format!("value {bits_u64} out of u32 range"),
        })?;
        let group_u64 = obj
            .get("group_size")
            .and_then(Value::as_u64)
            .ok_or_else(|| CloverConfigError::MissingField {
                field: "quantization.group_size".to_owned(),
            })?;
        let group_size = usize::try_from(group_u64).map_err(|_| CloverConfigError::Invalid {
            field: "quantization.group_size".to_owned(),
            reason: format!("value {group_u64} out of usize range"),
        })?;

        let default_spec = CloverModuleQuantization {
            bits,
            group_size,
            mode: mode.clone(),
        };
        default_spec.validate("quantization")?;

        let mut overrides = BTreeMap::new();
        for (key, entry) in obj {
            if matches!(
                key.as_str(),
                "bits" | "group_size" | "mode" | "quant_method" | "modules_to_not_convert"
            ) {
                continue;
            }
            if !key.contains('.') {
                return Err(CloverConfigError::Invalid {
                    field: format!("quantization.{key}"),
                    reason:
                        "unknown quantization key; expected a module path or a recognized field"
                            .to_owned(),
                });
            }
            match entry {
                Value::Bool(false) | Value::Null => {
                    overrides.insert(key.clone(), None);
                }
                Value::Bool(true) => {
                    overrides.insert(key.clone(), Some(default_spec.clone()));
                }
                Value::Object(sub) => {
                    let sub_mode = match sub.get("mode") {
                        None | Some(Value::Null) => mode.clone(),
                        Some(v) => v
                            .as_str()
                            .ok_or_else(|| CloverConfigError::Invalid {
                                field: format!("quantization.{key}.mode"),
                                reason: "must be a string".to_owned(),
                            })?
                            .to_owned(),
                    };
                    let sub_bits = match sub.get("bits") {
                        None | Some(Value::Null) => bits,
                        Some(v) => {
                            let raw = v.as_u64().ok_or_else(|| CloverConfigError::Invalid {
                                field: format!("quantization.{key}.bits"),
                                reason: "must be an integer".to_owned(),
                            })?;
                            u32::try_from(raw).map_err(|_| CloverConfigError::Invalid {
                                field: format!("quantization.{key}.bits"),
                                reason: format!("value {raw} out of u32 range"),
                            })?
                        }
                    };
                    let sub_group = match sub.get("group_size") {
                        None | Some(Value::Null) => group_size,
                        Some(v) => {
                            let raw = v.as_u64().ok_or_else(|| CloverConfigError::Invalid {
                                field: format!("quantization.{key}.group_size"),
                                reason: "must be an integer".to_owned(),
                            })?;
                            usize::try_from(raw).map_err(|_| CloverConfigError::Invalid {
                                field: format!("quantization.{key}.group_size"),
                                reason: format!("value {raw} out of usize range"),
                            })?
                        }
                    };
                    let spec = CloverModuleQuantization {
                        bits: sub_bits,
                        group_size: sub_group,
                        mode: sub_mode,
                    };
                    spec.validate(&format!("quantization.{key}"))?;
                    overrides.insert(key.clone(), Some(spec));
                }
                other => {
                    return Err(CloverConfigError::Invalid {
                        field: format!("quantization.{key}"),
                        reason: format!("expected object, bool, or null, got {other}"),
                    });
                }
            }
        }

        Ok(Self {
            mode,
            bits,
            group_size,
            overrides,
        })
    }

    /// Resolve quantization parameters for a module key.
    /// Returns `None` when the module is explicitly marked unquantized (`false`/`null`).
    pub fn resolve_module(&self, module_key: &str) -> Option<CloverModuleQuantization> {
        let stripped = strip_known_prefix(module_key);
        for candidate in candidate_module_keys(module_key, stripped) {
            if let Some(entry) = self.overrides.get(&candidate) {
                return entry.clone();
            }
        }
        Some(CloverModuleQuantization {
            bits: self.bits,
            group_size: self.group_size,
            mode: self.mode.clone(),
        })
    }
}

fn strip_known_prefix(key: &str) -> &str {
    for prefix in [
        "model.language_model.",
        "language_model.model.",
        "language_model.",
        "model.",
    ] {
        if let Some(rest) = key.strip_prefix(prefix) {
            return rest;
        }
    }
    key
}

fn candidate_module_keys(raw: &str, stripped: &str) -> Vec<String> {
    let mut keys = Vec::with_capacity(6);
    keys.push(raw.to_owned());
    for candidate in [
        format!("model.language_model.{stripped}"),
        format!("language_model.model.{stripped}"),
        format!("language_model.{stripped}"),
        format!("model.{stripped}"),
        stripped.to_owned(),
    ] {
        if !keys.contains(&candidate) {
            keys.push(candidate);
        }
    }
    keys
}

/// Top-level model configuration for `clover_moe` (`CloverMoeModelLM`).
#[derive(Debug, Clone, PartialEq)]
pub struct CloverMoeConfig {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub full_attention_interval: usize,
    pub layer_types: Vec<CloverLayerType>,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub num_shared_experts: usize,
    pub attn_output_gate: bool,
    pub attention_bias: bool,
    pub hidden_act: String,
    pub tie_word_embeddings: bool,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub moe_block_coreset_enabled: bool,
    pub moe_block_coreset_top_p: f32,
    pub denoising_config: CloverDenoisingConfig,
    pub rope_parameters: CloverRopeConfig,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: Option<u32>,
    pub norm_weight_centering: Option<String>,
    pub quantization: Option<CloverQuantizationConfig>,
}

impl CloverMoeConfig {
    /// Load and validate `config.json` from `dir`.
    pub fn from_dir(dir: &Path) -> Result<Self, CloverConfigError> {
        let path = dir.join("config.json");
        let raw = fs::read_to_string(&path).map_err(|source| CloverConfigError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_json_str(&raw)
    }

    /// Parse and validate `config.json` contents directly.
    pub fn from_json_str(raw: &str) -> Result<Self, CloverConfigError> {
        let root: Value = serde_json::from_str(raw).map_err(|err| CloverConfigError::Parse {
            path: "config.json".to_owned(),
            reason: err.to_string(),
        })?;
        let obj = root.as_object().ok_or_else(|| CloverConfigError::Invalid {
            field: "config.json".to_owned(),
            reason: "root JSON value must be an object".to_owned(),
        })?;

        let raw_cfg: RawCloverMoeConfig =
            serde_json::from_value(root.clone()).map_err(|err| CloverConfigError::Parse {
                path: "config.json".to_owned(),
                reason: err.to_string(),
            })?;

        if raw_cfg.model_type != MODEL_TYPE {
            return Err(CloverConfigError::Invalid {
                field: "model_type".to_owned(),
                reason: format!("expected '{MODEL_TYPE}', got '{}'", raw_cfg.model_type),
            });
        }

        if raw_cfg.architectures.is_empty() {
            return Err(CloverConfigError::MissingField {
                field: "architectures".to_owned(),
            });
        }
        if !raw_cfg
            .architectures
            .iter()
            .any(|arch| ARCHITECTURES.contains(&arch.as_str()))
        {
            return Err(CloverConfigError::Invalid {
                field: "architectures".to_owned(),
                reason: format!(
                    "expected architectures to contain one of {ARCHITECTURES:?}, got {:?}",
                    raw_cfg.architectures
                ),
            });
        }

        if raw_cfg.hidden_size == 0
            || raw_cfg.num_hidden_layers == 0
            || raw_cfg.num_attention_heads == 0
            || raw_cfg.num_key_value_heads == 0
            || raw_cfg.vocab_size == 0
            || raw_cfg.max_position_embeddings == 0
        {
            return Err(CloverConfigError::Invalid {
                field: "config.json".to_owned(),
                reason: "core model dimensions must be non-zero".to_owned(),
            });
        }

        if !raw_cfg
            .num_attention_heads
            .is_multiple_of(raw_cfg.num_key_value_heads)
        {
            return Err(CloverConfigError::Invalid {
                field: "num_attention_heads".to_owned(),
                reason: format!(
                    "num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                    raw_cfg.num_attention_heads, raw_cfg.num_key_value_heads
                ),
            });
        }

        let head_dim = raw_cfg
            .head_dim
            .unwrap_or(raw_cfg.hidden_size / raw_cfg.num_attention_heads);
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(CloverConfigError::Invalid {
                field: "head_dim".to_owned(),
                reason: format!("expected positive even head_dim, got {head_dim}"),
            });
        }

        if !raw_cfg.rms_norm_eps.is_finite() || raw_cfg.rms_norm_eps <= 0.0 {
            return Err(CloverConfigError::Invalid {
                field: "rms_norm_eps".to_owned(),
                reason: format!(
                    "expected positive finite rms_norm_eps, got {}",
                    raw_cfg.rms_norm_eps
                ),
            });
        }

        if raw_cfg.full_attention_interval == 0 {
            return Err(CloverConfigError::Invalid {
                field: "full_attention_interval".to_owned(),
                reason: "must be >= 1".to_owned(),
            });
        }

        let layer_types = match raw_cfg.layer_types {
            Some(list) => {
                if list.len() != raw_cfg.num_hidden_layers {
                    return Err(CloverConfigError::Invalid {
                        field: "layer_types".to_owned(),
                        reason: format!(
                            "length {} does not match num_hidden_layers {}",
                            list.len(),
                            raw_cfg.num_hidden_layers
                        ),
                    });
                }
                list.iter()
                    .map(|s| CloverLayerType::parse(s))
                    .collect::<Result<Vec<_>, _>>()?
            }
            None => (0..raw_cfg.num_hidden_layers)
                .map(|i| {
                    if (i + 1).is_multiple_of(raw_cfg.full_attention_interval) {
                        CloverLayerType::FullAttention
                    } else {
                        CloverLayerType::LinearAttention
                    }
                })
                .collect(),
        };

        if raw_cfg.linear_num_key_heads == 0
            || raw_cfg.linear_num_value_heads == 0
            || raw_cfg.linear_key_head_dim == 0
            || raw_cfg.linear_value_head_dim == 0
        {
            return Err(CloverConfigError::Invalid {
                field: "linear_attention".to_owned(),
                reason: "GDN head counts and dimensions must be non-zero".to_owned(),
            });
        }
        if !raw_cfg
            .linear_num_value_heads
            .is_multiple_of(raw_cfg.linear_num_key_heads)
        {
            return Err(CloverConfigError::Invalid {
                field: "linear_num_value_heads".to_owned(),
                reason: format!(
                    "linear_num_value_heads ({}) must be divisible by linear_num_key_heads ({})",
                    raw_cfg.linear_num_value_heads, raw_cfg.linear_num_key_heads
                ),
            });
        }
        if raw_cfg.linear_conv_kernel_dim < 2 {
            return Err(CloverConfigError::Invalid {
                field: "linear_conv_kernel_dim".to_owned(),
                reason: format!(
                    "expected linear_conv_kernel_dim >= 2, got {}",
                    raw_cfg.linear_conv_kernel_dim
                ),
            });
        }

        if raw_cfg.num_experts == 0
            || raw_cfg.num_experts_per_tok == 0
            || raw_cfg.num_experts_per_tok > raw_cfg.num_experts
        {
            return Err(CloverConfigError::Invalid {
                field: "num_experts_per_tok".to_owned(),
                reason: format!(
                    "expected 1 <= num_experts_per_tok ({}) <= num_experts ({})",
                    raw_cfg.num_experts_per_tok, raw_cfg.num_experts
                ),
            });
        }
        if raw_cfg.moe_intermediate_size == 0 {
            return Err(CloverConfigError::Invalid {
                field: "moe_intermediate_size".to_owned(),
                reason: "must be non-zero".to_owned(),
            });
        }
        if raw_cfg.num_shared_experts > 0 && raw_cfg.shared_expert_intermediate_size == 0 {
            return Err(CloverConfigError::Invalid {
                field: "shared_expert_intermediate_size".to_owned(),
                reason: "must be non-zero when num_shared_experts > 0".to_owned(),
            });
        }

        if raw_cfg.block_size == 0 || !DEFAULT_BLOCK_SIZE.is_multiple_of(raw_cfg.block_size) {
            return Err(CloverConfigError::Invalid {
                field: "block_size".to_owned(),
                reason: format!(
                    "block_size ({}) must be > 0 and divide {DEFAULT_BLOCK_SIZE}",
                    raw_cfg.block_size
                ),
            });
        }

        if (raw_cfg.mask_token_id as usize) >= raw_cfg.vocab_size {
            return Err(CloverConfigError::Invalid {
                field: "mask_token_id".to_owned(),
                reason: format!(
                    "mask_token_id ({}) must be < vocab_size ({})",
                    raw_cfg.mask_token_id, raw_cfg.vocab_size
                ),
            });
        }

        if !raw_cfg.moe_block_coreset_top_p.is_finite()
            || raw_cfg.moe_block_coreset_top_p <= 0.0
            || raw_cfg.moe_block_coreset_top_p > 1.0
        {
            return Err(CloverConfigError::Invalid {
                field: "moe_block_coreset_top_p".to_owned(),
                reason: format!(
                    "expected finite value in (0.0, 1.0], got {}",
                    raw_cfg.moe_block_coreset_top_p
                ),
            });
        }

        let denoising_config = match raw_cfg.denoising_config {
            Some(dc) => CloverDenoisingConfig {
                algorithm: dc.algorithm.unwrap_or_else(|| "low_confidence".to_owned()),
                threshold: dc.threshold.unwrap_or(DEFAULT_DENOISING_THRESHOLD),
            },
            None => CloverDenoisingConfig {
                algorithm: "low_confidence".to_owned(),
                threshold: raw_cfg.threshold.unwrap_or(DEFAULT_DENOISING_THRESHOLD),
            },
        };
        denoising_config.validate()?;

        let rope_parameters = CloverRopeConfig::from_root(obj)?;
        let _ = rope_parameters.rotary_dim(head_dim)?;

        let eos_token_ids = parse_eos_value(obj.get("eos_token_id"), "eos_token_id")?;
        for &id in &eos_token_ids {
            if (id as usize) >= raw_cfg.vocab_size {
                return Err(CloverConfigError::Invalid {
                    field: "eos_token_id".to_owned(),
                    reason: format!("eos_token_id {id} >= vocab_size {}", raw_cfg.vocab_size),
                });
            }
        }
        if let Some(bos) = raw_cfg.bos_token_id {
            if (bos as usize) >= raw_cfg.vocab_size {
                return Err(CloverConfigError::Invalid {
                    field: "bos_token_id".to_owned(),
                    reason: format!("bos_token_id {bos} >= vocab_size {}", raw_cfg.vocab_size),
                });
            }
        }
        if let Some(pad) = raw_cfg.pad_token_id {
            if (pad as usize) >= raw_cfg.vocab_size {
                return Err(CloverConfigError::Invalid {
                    field: "pad_token_id".to_owned(),
                    reason: format!("pad_token_id {pad} >= vocab_size {}", raw_cfg.vocab_size),
                });
            }
        }

        let quant_val = obj
            .get("quantization")
            .filter(|v| !v.is_null())
            .or_else(|| obj.get("quantization_config").filter(|v| !v.is_null()));
        let quantization = match quant_val {
            Some(v) => Some(CloverQuantizationConfig::from_value(v)?),
            None => None,
        };

        Ok(Self {
            model_type: raw_cfg.model_type,
            architectures: raw_cfg.architectures,
            hidden_size: raw_cfg.hidden_size,
            num_hidden_layers: raw_cfg.num_hidden_layers,
            num_attention_heads: raw_cfg.num_attention_heads,
            num_key_value_heads: raw_cfg.num_key_value_heads,
            head_dim,
            vocab_size: raw_cfg.vocab_size,
            max_position_embeddings: raw_cfg.max_position_embeddings,
            rms_norm_eps: raw_cfg.rms_norm_eps,
            full_attention_interval: raw_cfg.full_attention_interval,
            layer_types,
            linear_num_key_heads: raw_cfg.linear_num_key_heads,
            linear_num_value_heads: raw_cfg.linear_num_value_heads,
            linear_key_head_dim: raw_cfg.linear_key_head_dim,
            linear_value_head_dim: raw_cfg.linear_value_head_dim,
            linear_conv_kernel_dim: raw_cfg.linear_conv_kernel_dim,
            num_experts: raw_cfg.num_experts,
            num_experts_per_tok: raw_cfg.num_experts_per_tok,
            moe_intermediate_size: raw_cfg.moe_intermediate_size,
            shared_expert_intermediate_size: raw_cfg.shared_expert_intermediate_size,
            num_shared_experts: raw_cfg.num_shared_experts,
            attn_output_gate: raw_cfg.attn_output_gate,
            attention_bias: raw_cfg.attention_bias,
            hidden_act: raw_cfg.hidden_act,
            tie_word_embeddings: raw_cfg.tie_word_embeddings,
            block_size: raw_cfg.block_size,
            mask_token_id: raw_cfg.mask_token_id,
            moe_block_coreset_enabled: raw_cfg.moe_block_coreset_enabled,
            moe_block_coreset_top_p: raw_cfg.moe_block_coreset_top_p,
            denoising_config,
            rope_parameters,
            bos_token_id: raw_cfg.bos_token_id,
            eos_token_ids,
            pad_token_id: raw_cfg.pad_token_id,
            norm_weight_centering: raw_cfg.norm_weight_centering,
            quantization,
        })
    }

    /// Total GDN key projection width (`linear_num_key_heads * linear_key_head_dim`).
    pub const fn gdn_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    /// Total GDN value projection width (`linear_num_value_heads * linear_value_head_dim`).
    pub const fn gdn_value_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// Total GDN short-conv channel width (`2 * gdn_key_dim + gdn_value_dim`).
    pub const fn gdn_conv_dim(&self) -> usize {
        2 * self.gdn_key_dim() + self.gdn_value_dim()
    }

    /// Bidirectional right-context convolution width (`linear_conv_kernel_dim - 1`).
    pub const fn gdn_right_conv_width(&self) -> usize {
        self.linear_conv_kernel_dim.saturating_sub(1)
    }

    /// Partial rotary dimension (`head_dim * partial_rotary_factor`), validated at parse time.
    pub fn rotary_dim(&self) -> usize {
        let dim =
            ((self.head_dim as f64) * self.rope_parameters.partial_rotary_factor).round() as usize;
        debug_assert!(dim > 0 && dim <= self.head_dim && dim.is_multiple_of(2));
        dim
    }

    /// Denoising confidence threshold (`denoising_config.threshold`).
    pub const fn threshold(&self) -> f32 {
        self.denoising_config.threshold
    }

    /// Whether 0-indexed layer `layer_idx` uses `BD-GDN` linear attention.
    pub fn is_linear_attention_layer(&self, layer_idx: usize) -> bool {
        self.layer_types.get(layer_idx) == Some(&CloverLayerType::LinearAttention)
    }

    /// Whether 0-indexed layer `layer_idx` uses GQA full attention.
    pub fn is_full_attention_layer(&self, layer_idx: usize) -> bool {
        self.layer_types.get(layer_idx) == Some(&CloverLayerType::FullAttention)
    }
}

/// Optional Clover `generation_config.json` defaults and penalty parameters.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(default)]
pub struct CloverGenerationConfig {
    pub max_new_tokens: Option<usize>,
    pub do_sample: bool,
    pub temperature: f32,
    pub top_k: Option<usize>,
    pub top_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub dllm_length_penalty: f32,
    pub dllm_length_penalty_start: usize,
    pub dllm_length_penalty_window: usize,
    pub dllm_think_end_bias: f32,
    #[serde(alias = "dllm_think_end_bias_start")]
    pub dllm_think_end_start: usize,
    #[serde(alias = "dllm_think_end_bias_window")]
    pub dllm_think_end_window: usize,
    pub dllm_think_end_token_id: Option<u32>,
    #[serde(rename = "eos_token_id", deserialize_with = "deserialize_eos_list")]
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: Option<u32>,
    pub bos_token_id: Option<u32>,
    pub stop_token_ids: Vec<u32>,
    pub threshold: Option<f32>,
}

impl Default for CloverGenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: None,
            do_sample: false,
            temperature: 1.0,
            top_k: None,
            top_p: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            dllm_length_penalty: 0.0,
            dllm_length_penalty_start: 8192,
            dllm_length_penalty_window: 8192,
            dllm_think_end_bias: 0.0,
            dllm_think_end_start: 4096,
            dllm_think_end_window: 4096,
            dllm_think_end_token_id: None,
            eos_token_ids: Vec::new(),
            pad_token_id: None,
            bos_token_id: None,
            stop_token_ids: Vec::new(),
            threshold: None,
        }
    }
}

impl CloverGenerationConfig {
    /// Official `Diffuspace/Clover-35B-A3B-Preview` `generation_config.json` recipe.
    pub fn clover_defaults() -> Self {
        Self {
            max_new_tokens: Some(24_576),
            do_sample: false,
            temperature: 1.0,
            top_k: None,
            top_p: 1.0,
            presence_penalty: 0.9,
            frequency_penalty: 0.0,
            repetition_penalty: 1.05,
            dllm_length_penalty: 10.0,
            dllm_length_penalty_start: 8192,
            dllm_length_penalty_window: 8192,
            dllm_think_end_bias: 10.0,
            dllm_think_end_start: 4096,
            dllm_think_end_window: 4096,
            dllm_think_end_token_id: Some(DEFAULT_THINK_END_TOKEN_ID),
            eos_token_ids: vec![248_046, 248_044],
            pad_token_id: Some(248_044),
            bos_token_id: Some(248_044),
            stop_token_ids: Vec::new(),
            threshold: Some(DEFAULT_DENOISING_THRESHOLD),
        }
    }

    /// Read optional `generation_config.json` from `dir` (`Ok(None)` when absent).
    pub fn from_dir(dir: &Path) -> Result<Option<Self>, CloverConfigError> {
        let path = dir.join("generation_config.json");
        if !path.is_file() {
            return Ok(None);
        }
        let raw = fs::read_to_string(&path).map_err(|source| CloverConfigError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_json_str(&raw).map(Some)
    }

    /// Read `generation_config.json` from `dir`, falling back to [`Self::default`] when absent.
    pub fn from_dir_or_default(dir: &Path) -> Result<Self, CloverConfigError> {
        Ok(Self::from_dir(dir)?.unwrap_or_default())
    }

    /// Parse `generation_config.json` contents directly.
    pub fn from_json_str(raw: &str) -> Result<Self, CloverConfigError> {
        serde_json::from_str(raw).map_err(|err| CloverConfigError::Parse {
            path: "generation_config.json".to_owned(),
            reason: err.to_string(),
        })
    }

    /// Strictly validate generation and penalty bounds against `vocab_size`.
    pub fn validate(&self, vocab_size: usize) -> Result<(), CloverConfigError> {
        if vocab_size == 0 {
            return Err(CloverConfigError::Invalid {
                field: "vocab_size".to_owned(),
                reason: "must be non-zero".to_owned(),
            });
        }
        if !self.temperature.is_finite()
            || self.temperature < 0.0
            || (self.do_sample && self.temperature <= 0.0)
        {
            return Err(CloverConfigError::Invalid {
                field: "generation_config.temperature".to_owned(),
                reason: format!("invalid temperature {}", self.temperature),
            });
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(CloverConfigError::Invalid {
                field: "generation_config.top_p".to_owned(),
                reason: format!("expected finite top_p in (0.0, 1.0], got {}", self.top_p),
            });
        }
        if let Some(t) = self.threshold {
            if !t.is_finite() || !(0.0..=1.0).contains(&t) {
                return Err(CloverConfigError::Invalid {
                    field: "generation_config.threshold".to_owned(),
                    reason: format!("expected finite threshold in [0.0, 1.0], got {t}"),
                });
            }
        }
        if !self.presence_penalty.is_finite() || !(-2.0..=2.0).contains(&self.presence_penalty) {
            return Err(CloverConfigError::Invalid {
                field: "generation_config.presence_penalty".to_owned(),
                reason: format!(
                    "expected finite presence_penalty in [-2.0, 2.0], got {}",
                    self.presence_penalty
                ),
            });
        }
        if !self.frequency_penalty.is_finite() || !(-2.0..=2.0).contains(&self.frequency_penalty) {
            return Err(CloverConfigError::Invalid {
                field: "generation_config.frequency_penalty".to_owned(),
                reason: format!(
                    "expected finite frequency_penalty in [-2.0, 2.0], got {}",
                    self.frequency_penalty
                ),
            });
        }
        if !self.repetition_penalty.is_finite()
            || self.repetition_penalty <= 0.0
            || self.repetition_penalty > 2.0
        {
            return Err(CloverConfigError::Invalid {
                field: "generation_config.repetition_penalty".to_owned(),
                reason: format!(
                    "expected finite repetition_penalty in (0.0, 2.0], got {}",
                    self.repetition_penalty
                ),
            });
        }
        if !self.dllm_length_penalty.is_finite() || self.dllm_length_penalty < 0.0 {
            return Err(CloverConfigError::Invalid {
                field: "generation_config.dllm_length_penalty".to_owned(),
                reason: format!(
                    "expected finite non-negative dllm_length_penalty, got {}",
                    self.dllm_length_penalty
                ),
            });
        }
        if self.dllm_length_penalty_window == 0 {
            return Err(CloverConfigError::Invalid {
                field: "generation_config.dllm_length_penalty_window".to_owned(),
                reason: "window must be >= 1".to_owned(),
            });
        }
        if !self.dllm_think_end_bias.is_finite() || self.dllm_think_end_bias < 0.0 {
            return Err(CloverConfigError::Invalid {
                field: "generation_config.dllm_think_end_bias".to_owned(),
                reason: format!(
                    "expected finite non-negative dllm_think_end_bias, got {}",
                    self.dllm_think_end_bias
                ),
            });
        }
        if self.dllm_think_end_window == 0 {
            return Err(CloverConfigError::Invalid {
                field: "generation_config.dllm_think_end_window".to_owned(),
                reason: "window must be >= 1".to_owned(),
            });
        }
        if let Some(close_id) = self.dllm_think_end_token_id {
            if (close_id as usize) >= vocab_size {
                return Err(CloverConfigError::Invalid {
                    field: "generation_config.dllm_think_end_token_id".to_owned(),
                    reason: format!("token id {close_id} >= vocab_size {vocab_size}"),
                });
            }
        } else if self.dllm_think_end_bias > 0.0 {
            return Err(CloverConfigError::Invalid {
                field: "generation_config.dllm_think_end_token_id".to_owned(),
                reason: "dllm_think_end_bias > 0 requires dllm_think_end_token_id".to_owned(),
            });
        }

        for (field, ids) in [
            ("generation_config.eos_token_id", &self.eos_token_ids),
            ("generation_config.stop_token_ids", &self.stop_token_ids),
        ] {
            for &id in ids {
                if (id as usize) >= vocab_size {
                    return Err(CloverConfigError::Invalid {
                        field: field.to_owned(),
                        reason: format!("token id {id} >= vocab_size {vocab_size}"),
                    });
                }
            }
        }
        if let Some(pad) = self.pad_token_id {
            if (pad as usize) >= vocab_size {
                return Err(CloverConfigError::Invalid {
                    field: "generation_config.pad_token_id".to_owned(),
                    reason: format!("token id {pad} >= vocab_size {vocab_size}"),
                });
            }
        }
        if let Some(bos) = self.bos_token_id {
            if (bos as usize) >= vocab_size {
                return Err(CloverConfigError::Invalid {
                    field: "generation_config.bos_token_id".to_owned(),
                    reason: format!("token id {bos} >= vocab_size {vocab_size}"),
                });
            }
        }
        Ok(())
    }
}

/// Fast architecture probe used by engine/CLI auto-detection.
pub fn is_clover_directory(path: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(path.join("config.json")) else {
        return false;
    };
    let Ok(root) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    root.get("model_type")
        .and_then(Value::as_str)
        .is_some_and(|mt| mt == MODEL_TYPE)
}

fn parse_eos_value(value: Option<&Value>, field: &str) -> Result<Vec<u32>, CloverConfigError> {
    match value {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Number(n)) => {
            let id = n
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| CloverConfigError::Invalid {
                    field: field.to_owned(),
                    reason: format!("invalid token id '{n}'"),
                })?;
            Ok(vec![id])
        }
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let id = item
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| CloverConfigError::Invalid {
                        field: field.to_owned(),
                        reason: format!("invalid token id entry '{item}'"),
                    })?;
                if !out.contains(&id) {
                    out.push(id);
                }
            }
            Ok(out)
        }
        Some(other) => Err(CloverConfigError::Invalid {
            field: field.to_owned(),
            reason: format!("expected integer or array of integers, got {other}"),
        }),
    }
}

fn deserialize_eos_list<'de, D>(deserializer: D) -> Result<Vec<u32>, D::Error>
where
    D: Deserializer<'de>,
{
    let val = Option::<Value>::deserialize(deserializer)?;
    parse_eos_value(val.as_ref(), "eos_token_id").map_err(serde::de::Error::custom)
}

fn default_full_attention_interval() -> usize {
    4
}
fn default_block_size() -> usize {
    DEFAULT_BLOCK_SIZE
}
fn default_mask_token_id() -> u32 {
    DEFAULT_MASK_TOKEN_ID
}
fn default_hidden_act() -> String {
    "silu".to_owned()
}
fn default_true() -> bool {
    true
}
fn default_num_shared_experts() -> usize {
    1
}
fn default_coreset_top_p() -> f32 {
    DEFAULT_CORESET_TOP_P
}

#[derive(Debug, Deserialize)]
struct RawDenoisingConfig {
    algorithm: Option<String>,
    threshold: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct RawCloverMoeConfig {
    model_type: String,
    #[serde(default)]
    architectures: Vec<String>,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: Option<usize>,
    vocab_size: usize,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    #[serde(default = "default_full_attention_interval")]
    full_attention_interval: usize,
    layer_types: Option<Vec<String>>,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize,
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    #[serde(default)]
    shared_expert_intermediate_size: usize,
    #[serde(default = "default_num_shared_experts")]
    num_shared_experts: usize,
    #[serde(default = "default_true")]
    attn_output_gate: bool,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default = "default_hidden_act")]
    hidden_act: String,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default = "default_block_size")]
    block_size: usize,
    #[serde(default = "default_mask_token_id")]
    mask_token_id: u32,
    #[serde(default = "default_true")]
    moe_block_coreset_enabled: bool,
    #[serde(default = "default_coreset_top_p")]
    moe_block_coreset_top_p: f32,
    denoising_config: Option<RawDenoisingConfig>,
    threshold: Option<f32>,
    bos_token_id: Option<u32>,
    pad_token_id: Option<u32>,
    norm_weight_centering: Option<String>,
}
