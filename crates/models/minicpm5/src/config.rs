#![forbid(unsafe_code)]

//! Configuration and generation-parameter parsing for `minicpm5_moe`
//! (`MiniCPM5MoEForCausalLM`).

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use serde::Deserialize;
use serde_json::Value;

/// Expected Hugging Face `model_type`.
pub const MODEL_TYPE: &str = "minicpm5_moe";

/// Accepted Hugging Face `architectures` entry.
pub const ARCHITECTURES: &[&str] = &["MiniCPM5MoEForCausalLM"];

/// Required affine quantization mode.
pub const QUANT_MODE: &str = "affine";

/// Native affine quantization group size for Genie Metal kernels.
pub const QUANT_GROUP: usize = 64;

/// Affine quantization group sizes accepted by the MiniCPM5 loader (`128` is
/// expanded 2x along the group axis to native `64` with zero weight repacking).
pub const SUPPORTED_QUANT_GROUPS: &[usize] = &[64, 128];

/// Default BOS token ID (`<s>`).
pub const DEFAULT_BOS_TOKEN_ID: u32 = 0;

/// Default EOS token IDs (`</s>`, `<|im_end|>`).
pub const DEFAULT_EOS_TOKEN_IDS: &[u32] = &[1, 130_073];

/// Default PAD token ID (`</s>`).
pub const DEFAULT_PAD_TOKEN_ID: u32 = 1;

/// Default `<|im_start|>` token ID.
pub const DEFAULT_IM_START_TOKEN_ID: u32 = 130_072;

/// Default `<|im_end|>` token ID.
pub const DEFAULT_IM_END_TOKEN_ID: u32 = 130_073;

/// Default `<think>` token ID.
pub const DEFAULT_THINK_START_TOKEN_ID: u32 = 8;

/// Default `</think>` token ID.
pub const DEFAULT_THINK_END_TOKEN_ID: u32 = 9;

/// Errors returned while loading or validating MiniCPM5 configuration files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MiniCpm5ConfigError {
    Io { path: String, reason: String },
    Json { path: String, reason: String },
    UnsupportedArchitecture { found: String },
    InvalidField { field: &'static str, detail: String },
    UnsupportedQuantization { detail: String },
}

impl fmt::Display for MiniCpm5ConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, reason } => write!(formatter, "cannot read {path}: {reason}"),
            Self::Json { path, reason } => write!(formatter, "invalid JSON in {path}: {reason}"),
            Self::UnsupportedArchitecture { found } => write!(
                formatter,
                "unsupported architecture '{found}'; expected model_type '{MODEL_TYPE}' or architecture 'MiniCPM5MoEForCausalLM'"
            ),
            Self::InvalidField { field, detail } => {
                write!(formatter, "invalid config field '{field}': {detail}")
            }
            Self::UnsupportedQuantization { detail } => {
                write!(formatter, "unsupported quantization: {detail}")
            }
        }
    }
}

impl std::error::Error for MiniCpm5ConfigError {}

/// Single or multiple stop token IDs declared in `config.json` / `generation_config.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeclaredStops {
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: Option<u32>,
}

/// Per-module quantization override in `config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MiniCpm5ModuleQuantization {
    /// Explicitly kept unquantized (dense `BF16` or `F32`).
    Unquantized,
    /// Affine quantized with explicit `(bits, group_size)`.
    Affine { bits: u8, group_size: usize },
}

/// Top-level quantization block parsed from `config.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MiniCpm5QuantizationConfig {
    pub bits: u8,
    pub group_size: usize,
    pub mode: String,
    pub overrides: BTreeMap<String, MiniCpm5ModuleQuantization>,
}

impl MiniCpm5QuantizationConfig {
    /// Validate quantization contract (`mode == "affine"`, `bits in {4,5,6,8}`, `group_size in {64,128}`).
    pub fn validate(&self) -> Result<(), MiniCpm5ConfigError> {
        if self.mode != QUANT_MODE {
            return Err(MiniCpm5ConfigError::UnsupportedQuantization {
                detail: format!(
                    "mode '{}' is unsupported; expected '{QUANT_MODE}'",
                    self.mode
                ),
            });
        }
        if !matches!(self.bits, 4 | 5 | 6 | 8) {
            return Err(MiniCpm5ConfigError::UnsupportedQuantization {
                detail: format!(
                    "bits={} is unsupported; expected one of 4, 5, 6, or 8",
                    self.bits
                ),
            });
        }
        if !SUPPORTED_QUANT_GROUPS.contains(&self.group_size) {
            return Err(MiniCpm5ConfigError::UnsupportedQuantization {
                detail: format!(
                    "group_size={} is unsupported; Genie supports group_size=64 natively and group_size=128 via loader-side 2x metadata expansion (or convert BF16 via tools/convert)",
                    self.group_size
                ),
            });
        }
        for (module, ov) in &self.overrides {
            if let MiniCpm5ModuleQuantization::Affine { bits, group_size } = ov {
                if !matches!(bits, 4 | 5 | 6 | 8) {
                    return Err(MiniCpm5ConfigError::UnsupportedQuantization {
                        detail: format!(
                            "override for '{module}' has unsupported bits={bits}; expected 4, 5, 6, or 8"
                        ),
                    });
                }
                if !SUPPORTED_QUANT_GROUPS.contains(group_size) {
                    return Err(MiniCpm5ConfigError::UnsupportedQuantization {
                        detail: format!(
                            "override for '{module}' has unsupported group_size={group_size}; Genie supports group_size in {{64, 128}}"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Resolve quantization setting for a module base name (without `.weight`).
    pub fn for_module(&self, module: &str) -> MiniCpm5ModuleQuantization {
        if let Some(&ov) = self.overrides.get(module) {
            return ov;
        }
        MiniCpm5ModuleQuantization::Affine {
            bits: self.bits,
            group_size: self.group_size,
        }
    }
}

/// Per-layer feed-forward kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MiniCpm5MlpKind {
    Dense,
    Moe,
}

/// Validated `minicpm5_moe` configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct MiniCpm5Config {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub first_k_dense_replace: usize,
    pub routed_scaling_factor: f32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub max_position_embeddings: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub norm_topk_prob: bool,
    pub attention_bias: bool,
    pub mlp_bias: bool,
    pub use_gated_attention: bool,
    pub tie_word_embeddings: bool,
    pub hidden_act: String,
    pub stops: DeclaredStops,
    pub quantization: Option<MiniCpm5QuantizationConfig>,
}

impl MiniCpm5Config {
    /// Load and validate `config.json` from a model directory or file path.
    pub fn load(path: &Path) -> Result<Self, MiniCpm5ConfigError> {
        let target = if path.is_dir() {
            path.join("config.json")
        } else {
            path.to_path_buf()
        };
        let raw = std::fs::read_to_string(&target).map_err(|error| MiniCpm5ConfigError::Io {
            path: target.display().to_string(),
            reason: error.to_string(),
        })?;
        let doc: Value = serde_json::from_str(&raw).map_err(|error| MiniCpm5ConfigError::Json {
            path: target.display().to_string(),
            reason: error.to_string(),
        })?;
        Self::from_json(&doc)
    }

    /// Quick directory predicate checking `config.json` for `minicpm5_moe`.
    pub fn is_minicpm5_json(doc: &Value) -> bool {
        let by_model_type = doc
            .get("model_type")
            .and_then(Value::as_str)
            .is_some_and(|mt| mt == MODEL_TYPE);
        let by_arch = doc
            .get("architectures")
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .any(|a| ARCHITECTURES.contains(&a))
            });
        by_model_type || by_arch
    }

    /// Parse and validate from a parsed `serde_json::Value`.
    pub fn from_json(doc: &Value) -> Result<Self, MiniCpm5ConfigError> {
        let obj = doc
            .as_object()
            .ok_or_else(|| MiniCpm5ConfigError::InvalidField {
                field: "root",
                detail: "config.json must be a JSON object".into(),
            })?;
        if !Self::is_minicpm5_json(doc) {
            let found = obj
                .get("model_type")
                .and_then(Value::as_str)
                .unwrap_or("<missing>")
                .to_string();
            return Err(MiniCpm5ConfigError::UnsupportedArchitecture { found });
        }

        let model_type = obj
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or(MODEL_TYPE)
            .to_string();
        if model_type != MODEL_TYPE {
            return Err(MiniCpm5ConfigError::UnsupportedArchitecture { found: model_type });
        }
        let architectures = obj
            .get("architectures")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(ToOwned::to_owned)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_else(|| vec![ARCHITECTURES[0].to_string()]);

        let vocab_size = require_usize(obj, "vocab_size")?;
        let hidden_size = require_usize(obj, "hidden_size")?;
        let intermediate_size = require_usize(obj, "intermediate_size")?;
        let num_hidden_layers = require_usize(obj, "num_hidden_layers")?;
        let num_attention_heads = require_usize(obj, "num_attention_heads")?;
        let num_key_value_heads = require_usize(obj, "num_key_value_heads")?;
        let head_dim = match obj.get("head_dim").and_then(Value::as_u64) {
            Some(v) => v as usize,
            None => hidden_size / num_attention_heads.max(1),
        };
        let moe_intermediate_size = require_usize(obj, "moe_intermediate_size")?;
        let n_routed_experts = require_usize(obj, "n_routed_experts")?;
        let n_shared_experts = optional_usize(obj, "n_shared_experts", 0)?;
        let num_experts_per_tok = require_usize(obj, "num_experts_per_tok")?;
        let first_k_dense_replace = optional_usize(obj, "first_k_dense_replace", 0)?;
        let routed_scaling_factor = optional_f32(obj, "routed_scaling_factor", 1.0)?;
        let rms_norm_eps = optional_f32(obj, "rms_norm_eps", 1e-6)?;
        let max_position_embeddings = optional_usize(obj, "max_position_embeddings", 32_768)?;
        let n_group = optional_usize(obj, "n_group", 1)?;
        let topk_group = optional_usize(obj, "topk_group", 1)?;
        let norm_topk_prob = optional_bool(obj, "norm_topk_prob", true)?;
        let attention_bias = optional_bool(obj, "attention_bias", false)?;
        let mlp_bias = optional_bool(obj, "mlp_bias", false)?;
        let use_gated_attention = optional_bool(obj, "use_gated_attention", false)?;
        let tie_word_embeddings = optional_bool(obj, "tie_word_embeddings", false)?;
        let hidden_act = obj
            .get("hidden_act")
            .and_then(Value::as_str)
            .unwrap_or("silu")
            .to_string();

        // Parse rope_theta and validate rope_parameters / rope_scaling.
        let mut rope_theta = optional_f32(obj, "rope_theta", 10_000.0)?;
        for key in ["rope_parameters", "rope_scaling"] {
            if let Some(val) = obj.get(key) {
                if !val.is_null() {
                    let map = val
                        .as_object()
                        .ok_or_else(|| MiniCpm5ConfigError::InvalidField {
                            field: if key == "rope_parameters" {
                                "rope_parameters"
                            } else {
                                "rope_scaling"
                            },
                            detail: "must be null or an object".into(),
                        })?;
                    let rope_type = map
                        .get("rope_type")
                        .or_else(|| map.get("type"))
                        .and_then(Value::as_str)
                        .unwrap_or("default");
                    if rope_type != "default" {
                        return Err(MiniCpm5ConfigError::InvalidField {
                            field: "rope_scaling",
                            detail: format!(
                                "MiniCPM5 MoE requires default full-head RoPE without scaling, got rope_type='{rope_type}'"
                            ),
                        });
                    }
                    if let Some(theta) = map.get("rope_theta").and_then(Value::as_f64) {
                        rope_theta = theta as f32;
                    }
                }
            }
        }

        let bos_token_id = match obj.get("bos_token_id") {
            Some(Value::Number(n)) => n.as_u64().and_then(|v| u32::try_from(v).ok()),
            Some(Value::Null) => None,
            None => Some(DEFAULT_BOS_TOKEN_ID),
            _ => {
                return Err(MiniCpm5ConfigError::InvalidField {
                    field: "bos_token_id",
                    detail: "must be an integer or null".into(),
                })
            }
        };
        let pad_token_id = match obj.get("pad_token_id") {
            Some(Value::Number(n)) => n.as_u64().and_then(|v| u32::try_from(v).ok()),
            Some(Value::Null) => None,
            None => Some(DEFAULT_PAD_TOKEN_ID),
            _ => {
                return Err(MiniCpm5ConfigError::InvalidField {
                    field: "pad_token_id",
                    detail: "must be an integer or null".into(),
                })
            }
        };
        let eos_token_ids = parse_eos_token_ids(obj.get("eos_token_id"))?;
        let stops = DeclaredStops {
            bos_token_id,
            eos_token_ids: if eos_token_ids.is_empty() {
                DEFAULT_EOS_TOKEN_IDS.to_vec()
            } else {
                eos_token_ids
            },
            pad_token_id,
        };

        let quantization = parse_quantization(obj)?;

        let cfg = Self {
            model_type,
            architectures,
            vocab_size,
            hidden_size,
            intermediate_size,
            moe_intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            n_routed_experts,
            n_shared_experts,
            num_experts_per_tok,
            first_k_dense_replace,
            routed_scaling_factor,
            rms_norm_eps,
            rope_theta,
            max_position_embeddings,
            n_group,
            topk_group,
            norm_topk_prob,
            attention_bias,
            mlp_bias,
            use_gated_attention,
            tie_word_embeddings,
            hidden_act,
            stops,
            quantization,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate all structural invariants of this configuration.
    pub fn validate(&self) -> Result<(), MiniCpm5ConfigError> {
        if self.vocab_size == 0 {
            return Err(MiniCpm5ConfigError::InvalidField {
                field: "vocab_size",
                detail: "must be non-zero".into(),
            });
        }
        if self.hidden_size == 0 {
            return Err(MiniCpm5ConfigError::InvalidField {
                field: "hidden_size",
                detail: "must be non-zero".into(),
            });
        }
        if self.num_hidden_layers == 0 {
            return Err(MiniCpm5ConfigError::InvalidField {
                field: "num_hidden_layers",
                detail: "must be non-zero".into(),
            });
        }
        if self.num_attention_heads == 0 || self.num_key_value_heads == 0 {
            return Err(MiniCpm5ConfigError::InvalidField {
                field: "num_attention_heads",
                detail: "attention and KV head counts must be non-zero".into(),
            });
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(MiniCpm5ConfigError::InvalidField {
                field: "num_attention_heads",
                detail: format!(
                    "num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                    self.num_attention_heads, self.num_key_value_heads
                ),
            });
        }
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(2) {
            return Err(MiniCpm5ConfigError::InvalidField {
                field: "head_dim",
                detail: format!(
                    "head_dim ({}) must be a positive even integer",
                    self.head_dim
                ),
            });
        }
        if self.first_k_dense_replace > self.num_hidden_layers {
            return Err(MiniCpm5ConfigError::InvalidField {
                field: "first_k_dense_replace",
                detail: format!(
                    "first_k_dense_replace ({}) exceeds num_hidden_layers ({})",
                    self.first_k_dense_replace, self.num_hidden_layers
                ),
            });
        }
        if self.first_k_dense_replace > 0 && self.intermediate_size == 0 {
            return Err(MiniCpm5ConfigError::InvalidField {
                field: "intermediate_size",
                detail: "must be non-zero when dense layers exist".into(),
            });
        }
        if self.first_k_dense_replace < self.num_hidden_layers {
            if self.moe_intermediate_size == 0 {
                return Err(MiniCpm5ConfigError::InvalidField {
                    field: "moe_intermediate_size",
                    detail: "must be non-zero when MoE layers exist".into(),
                });
            }
            if self.n_routed_experts == 0 || self.num_experts_per_tok == 0 {
                return Err(MiniCpm5ConfigError::InvalidField {
                    field: "n_routed_experts",
                    detail: "n_routed_experts and num_experts_per_tok must be non-zero".into(),
                });
            }
            if self.num_experts_per_tok > self.n_routed_experts {
                return Err(MiniCpm5ConfigError::InvalidField {
                    field: "num_experts_per_tok",
                    detail: format!(
                        "num_experts_per_tok ({}) exceeds n_routed_experts ({})",
                        self.num_experts_per_tok, self.n_routed_experts
                    ),
                });
            }
            if self.n_group == 0
                || self.topk_group == 0
                || self.topk_group > self.n_group
                || !self.n_routed_experts.is_multiple_of(self.n_group)
            {
                return Err(MiniCpm5ConfigError::InvalidField {
                    field: "n_group",
                    detail: format!(
                        "invalid expert grouping n_group={}, topk_group={} for n_routed_experts={}",
                        self.n_group, self.topk_group, self.n_routed_experts
                    ),
                });
            }
        }
        if !self.routed_scaling_factor.is_finite() || self.routed_scaling_factor <= 0.0 {
            return Err(MiniCpm5ConfigError::InvalidField {
                field: "routed_scaling_factor",
                detail: "must be finite and strictly positive".into(),
            });
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(MiniCpm5ConfigError::InvalidField {
                field: "rms_norm_eps",
                detail: "must be finite and strictly positive".into(),
            });
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(MiniCpm5ConfigError::InvalidField {
                field: "rope_theta",
                detail: "must be finite and strictly positive".into(),
            });
        }
        if self.hidden_act != "silu" {
            return Err(MiniCpm5ConfigError::InvalidField {
                field: "hidden_act",
                detail: format!(
                    "MiniCPM5 MoE requires hidden_act='silu', got '{}'",
                    self.hidden_act
                ),
            });
        }
        if self.attention_bias {
            return Err(MiniCpm5ConfigError::InvalidField {
                field: "attention_bias",
                detail: "attention_bias=true is unsupported".into(),
            });
        }
        if self.mlp_bias {
            return Err(MiniCpm5ConfigError::InvalidField {
                field: "mlp_bias",
                detail: "mlp_bias=true is unsupported".into(),
            });
        }
        if let Some(q) = &self.quantization {
            q.validate()?;
        }
        Ok(())
    }

    /// Return whether `layer_idx` uses a dense MLP or sparse MoE.
    pub const fn layer_mlp_kind(&self, layer_idx: usize) -> MiniCpm5MlpKind {
        if layer_idx < self.first_k_dense_replace {
            MiniCpm5MlpKind::Dense
        } else {
            MiniCpm5MlpKind::Moe
        }
    }

    /// Output dimension of `self_attn.q_proj` (`2 * num_attention_heads * head_dim` when gated).
    pub const fn q_proj_out_features(&self) -> usize {
        let base = self.num_attention_heads * self.head_dim;
        if self.use_gated_attention {
            base * 2
        } else {
            base
        }
    }

    /// Output dimension of `self_attn.k_proj` and `self_attn.v_proj`.
    pub const fn kv_proj_out_features(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    /// Intermediate dimension of `shared_experts` (`0` when `n_shared_experts == 0`).
    pub const fn shared_intermediate_size(&self) -> usize {
        self.moe_intermediate_size * self.n_shared_experts
    }

    /// Number of MoE layers in the model.
    pub const fn moe_layer_count(&self) -> usize {
        self.num_hidden_layers
            .saturating_sub(self.first_k_dense_replace)
    }
}

/// Optional `generation_config.json` defaults.
#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
pub struct MiniCpm5GenerationConfig {
    #[serde(default)]
    pub do_sample: Option<bool>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
    #[serde(default)]
    pub eos_token_id: Option<Value>,
}

impl MiniCpm5GenerationConfig {
    /// Load `generation_config.json` from a model directory if present.
    pub fn load_optional(dir: &Path) -> Result<Option<Self>, MiniCpm5ConfigError> {
        let path = dir.join("generation_config.json");
        if !path.is_file() {
            return Ok(None);
        }
        let raw = std::fs::read_to_string(&path).map_err(|error| MiniCpm5ConfigError::Io {
            path: path.display().to_string(),
            reason: error.to_string(),
        })?;
        let parsed: Self =
            serde_json::from_str(&raw).map_err(|error| MiniCpm5ConfigError::Json {
                path: path.display().to_string(),
                reason: error.to_string(),
            })?;
        Ok(Some(parsed))
    }

    /// Extract EOS token IDs declared in `generation_config.json`.
    pub fn eos_token_ids(&self) -> Result<Vec<u32>, MiniCpm5ConfigError> {
        parse_eos_token_ids(self.eos_token_id.as_ref())
    }
}

fn require_usize(
    obj: &serde_json::Map<String, Value>,
    field: &'static str,
) -> Result<usize, MiniCpm5ConfigError> {
    let val = obj
        .get(field)
        .ok_or_else(|| MiniCpm5ConfigError::InvalidField {
            field,
            detail: "missing required integer field".into(),
        })?;
    val.as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| MiniCpm5ConfigError::InvalidField {
            field,
            detail: format!("expected non-negative integer, got {val}"),
        })
}

fn optional_usize(
    obj: &serde_json::Map<String, Value>,
    field: &'static str,
    default: usize,
) -> Result<usize, MiniCpm5ConfigError> {
    match obj.get(field) {
        None | Some(Value::Null) => Ok(default),
        Some(val) => val
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| MiniCpm5ConfigError::InvalidField {
                field,
                detail: format!("expected non-negative integer, got {val}"),
            }),
    }
}

fn optional_f32(
    obj: &serde_json::Map<String, Value>,
    field: &'static str,
    default: f32,
) -> Result<f32, MiniCpm5ConfigError> {
    match obj.get(field) {
        None | Some(Value::Null) => Ok(default),
        Some(val) => {
            val.as_f64()
                .map(|v| v as f32)
                .ok_or_else(|| MiniCpm5ConfigError::InvalidField {
                    field,
                    detail: format!("expected number, got {val}"),
                })
        }
    }
}

fn optional_bool(
    obj: &serde_json::Map<String, Value>,
    field: &'static str,
    default: bool,
) -> Result<bool, MiniCpm5ConfigError> {
    match obj.get(field) {
        None | Some(Value::Null) => Ok(default),
        Some(val) => val
            .as_bool()
            .ok_or_else(|| MiniCpm5ConfigError::InvalidField {
                field,
                detail: format!("expected boolean, got {val}"),
            }),
    }
}

fn parse_eos_token_ids(value: Option<&Value>) -> Result<Vec<u32>, MiniCpm5ConfigError> {
    match value {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Number(n)) => {
            let id = n
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| MiniCpm5ConfigError::InvalidField {
                    field: "eos_token_id",
                    detail: format!("invalid token ID {n}"),
                })?;
            Ok(vec![id])
        }
        Some(Value::Array(arr)) => {
            let mut ids = Vec::with_capacity(arr.len());
            for item in arr {
                let id = item
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| MiniCpm5ConfigError::InvalidField {
                        field: "eos_token_id",
                        detail: format!("invalid token ID entry {item}"),
                    })?;
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            Ok(ids)
        }
        Some(other) => Err(MiniCpm5ConfigError::InvalidField {
            field: "eos_token_id",
            detail: format!("expected integer or array of integers, got {other}"),
        }),
    }
}

fn parse_quantization(
    obj: &serde_json::Map<String, Value>,
) -> Result<Option<MiniCpm5QuantizationConfig>, MiniCpm5ConfigError> {
    let raw = match obj
        .get("quantization")
        .or_else(|| obj.get("quantization_config"))
    {
        None | Some(Value::Null) => return Ok(None),
        Some(v) => v,
    };
    let qobj = raw
        .as_object()
        .ok_or_else(|| MiniCpm5ConfigError::UnsupportedQuantization {
            detail: "quantization field must be a JSON object".into(),
        })?;
    let bits = qobj
        .get("bits")
        .and_then(Value::as_u64)
        .and_then(|v| u8::try_from(v).ok())
        .ok_or_else(|| MiniCpm5ConfigError::UnsupportedQuantization {
            detail: "quantization.bits must be an integer".into(),
        })?;
    let group_size = qobj
        .get("group_size")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| MiniCpm5ConfigError::UnsupportedQuantization {
            detail: "quantization.group_size must be an integer".into(),
        })?;
    let mode = qobj
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or(QUANT_MODE)
        .to_string();

    let mut overrides = BTreeMap::new();
    for (key, val) in qobj {
        if matches!(
            key.as_str(),
            "bits" | "group_size" | "mode" | "quant_method"
        ) {
            continue;
        }
        match val {
            Value::Bool(false) => {
                overrides.insert(key.clone(), MiniCpm5ModuleQuantization::Unquantized);
            }
            Value::Object(ov_map) => {
                let ov_bits = ov_map
                    .get("bits")
                    .and_then(Value::as_u64)
                    .and_then(|v| u8::try_from(v).ok())
                    .unwrap_or(bits);
                let ov_gs = ov_map
                    .get("group_size")
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
                    .unwrap_or(group_size);
                overrides.insert(
                    key.clone(),
                    MiniCpm5ModuleQuantization::Affine {
                        bits: ov_bits,
                        group_size: ov_gs,
                    },
                );
            }
            _ => {}
        }
    }

    Ok(Some(MiniCpm5QuantizationConfig {
        bits,
        group_size,
        mode,
        overrides,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_real_config() -> Value {
        json!({
            "architectures": ["MiniCPM5MoEForCausalLM"],
            "model_type": "minicpm5_moe",
            "bos_token_id": 0,
            "eos_token_id": [1, 130073],
            "pad_token_id": 1,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "max_position_embeddings": 524288,
            "num_attention_heads": 32,
            "num_hidden_layers": 28,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_scaling": null,
            "rope_theta": 5000000,
            "tie_word_embeddings": false,
            "vocab_size": 130560,
            "head_dim": 128,
            "moe_intermediate_size": 512,
            "n_routed_experts": 160,
            "n_shared_experts": 1,
            "num_experts_per_tok": 16,
            "first_k_dense_replace": 1,
            "routed_scaling_factor": 3.66,
            "use_gated_attention": true
        })
    }

    #[test]
    fn parses_real_minicpm5_config_and_g64_quantization() {
        let mut doc = sample_real_config();
        doc["quantization"] = json!({
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            "model.embed_tokens": false,
            "lm_head": false,
            "model.layers.0.mlp.gate_proj": {"bits": 6, "group_size": 64}
        });
        let cfg = MiniCpm5Config::from_json(&doc).unwrap();
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.num_hidden_layers, 28);
        assert_eq!(cfg.q_proj_out_features(), 8192);
        assert_eq!(cfg.kv_proj_out_features(), 256);
        assert_eq!(cfg.layer_mlp_kind(0), MiniCpm5MlpKind::Dense);
        assert_eq!(cfg.layer_mlp_kind(1), MiniCpm5MlpKind::Moe);
        assert_eq!(cfg.stops.eos_token_ids, vec![1, 130073]);
        let q = cfg.quantization.as_ref().unwrap();
        assert_eq!(
            q.for_module("model.embed_tokens"),
            MiniCpm5ModuleQuantization::Unquantized
        );
        assert_eq!(
            q.for_module("model.layers.0.mlp.gate_proj"),
            MiniCpm5ModuleQuantization::Affine {
                bits: 6,
                group_size: 64
            }
        );
    }

    #[test]
    fn accepts_group_size_128_and_rejects_unsupported_group_size_and_architectures() {
        let mut g128 = sample_real_config();
        g128["quantization"] = json!({"bits": 4, "group_size": 128, "mode": "affine"});
        let parsed_g128 = MiniCpm5Config::from_json(&g128).unwrap();
        assert_eq!(parsed_g128.quantization.as_ref().unwrap().group_size, 128);

        let mut g32 = sample_real_config();
        g32["quantization"] = json!({"bits": 4, "group_size": 32, "mode": "affine"});
        let err = MiniCpm5Config::from_json(&g32).unwrap_err();
        assert!(matches!(
            err,
            MiniCpm5ConfigError::UnsupportedQuantization { .. }
        ));
        assert!(err.to_string().contains("group_size=32"));

        let mut bad_rope = sample_real_config();
        bad_rope["rope_scaling"] = json!({"rope_type": "yarn", "factor": 4.0});
        assert!(matches!(
            MiniCpm5Config::from_json(&bad_rope),
            Err(MiniCpm5ConfigError::InvalidField {
                field: "rope_scaling",
                ..
            })
        ));

        let wrong_arch = json!({"model_type": "qwen3_5", "architectures": ["Qwen3_5ForCausalLM"]});
        assert!(matches!(
            MiniCpm5Config::from_json(&wrong_arch),
            Err(MiniCpm5ConfigError::UnsupportedArchitecture { .. })
        ));
    }
}
