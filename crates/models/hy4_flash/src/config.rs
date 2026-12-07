#![forbid(unsafe_code)]

//! Strict configuration, generation, DFly2 speculator, Vision, and Engram
//! store manifest parsers for `hy_v4_flash` (`Hy4-flash`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Deserializer};

/// Supported Hugging Face `architectures` declarations for `Hy4-flash`.
pub const ARCHITECTURES: &[&str] = &["HYV4FlashForConditionalGeneration", "HYV4FlashForCausalLM"];

/// Expected `model_type` for `Hy4-flash` checkpoints.
pub const MODEL_TYPE: &str = "hy_v4_flash";

/// Expected `model_type` for bundled `DFly2` drafter checkpoints.
pub const DFLY2_MODEL_TYPE: &str = "hy_v4_flash_dfly";

/// Expected affine quantization mode name.
pub const QUANT_MODE: &str = "affine";

/// Expected affine quantization group size.
pub const QUANT_GROUP: usize = 64;

/// Default `generation_config.json` BOS token ID for `Hy4-flash`.
pub const DEFAULT_BOS_TOKEN_ID: u32 = 120_000;

/// Default `generation_config.json` EOS token ID for `Hy4-flash`.
pub const DEFAULT_EOS_TOKEN_ID: u32 = 120_025;

/// Default `generation_config.json` PAD token ID for `Hy4-flash`.
pub const DEFAULT_PAD_TOKEN_ID: u32 = 120_002;

/// Default `DFly2` mask token ID (`<｜hy_place▁holder▁no▁120009｜>`).
pub const DEFAULT_DFLY2_MASK_TOKEN_ID: u32 = 120_009;

/// Maximum supported `DFly2` drafter hidden layers.
pub const MAX_DFLY_LAYERS: usize = 16;

/// Errors returned when reading or validating `Hy4-flash` configuration files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Hy4ConfigError {
    /// A configuration file could not be read from disk.
    Io { path: PathBuf, reason: String },
    /// A configuration file contained invalid JSON or mismatched field types.
    Json { path: PathBuf, reason: String },
    /// A required field was missing or empty.
    MissingField { field: String },
    /// A declared value failed architectural or schema validation.
    Invalid { field: String, reason: String },
}

impl fmt::Display for Hy4ConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, reason } => {
                write!(formatter, "cannot read {}: {reason}", path.display())
            }
            Self::Json { path, reason } => {
                write!(formatter, "invalid JSON in {}: {reason}", path.display())
            }
            Self::MissingField { field } => {
                write!(formatter, "missing required config field '{field}'")
            }
            Self::Invalid { field, reason } => {
                write!(formatter, "invalid config field '{field}': {reason}")
            }
        }
    }
}

impl std::error::Error for Hy4ConfigError {}

/// Stop token identifier(s) declared in `config.json` / `generation_config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum DeclaredStops {
    /// Single stop token ID.
    One(u32),
    /// Multiple stop token IDs.
    Many(Vec<u32>),
}

impl DeclaredStops {
    /// Convert declared stop IDs into a deduplicated ordered set.
    pub fn to_set(&self) -> BTreeSet<u32> {
        match self {
            Self::One(id) => BTreeSet::from([*id]),
            Self::Many(ids) => ids.iter().copied().collect(),
        }
    }
}

/// Per-module affine quantization override.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Hy4ModuleQuantization {
    #[serde(default = "default_quant_mode")]
    pub mode: String,
    pub bits: u32,
    pub group_size: usize,
}

fn default_quant_mode() -> String {
    QUANT_MODE.to_string()
}

/// Checkpoint quantization defaults and per-module overrides.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hy4QuantizationConfig {
    pub mode: String,
    pub bits: u32,
    pub group_size: usize,
    pub overrides: BTreeMap<String, Option<Hy4ModuleQuantization>>,
}

impl Hy4QuantizationConfig {
    /// Parse a quantization JSON object (`config.json["quantization"]` or
    /// `config.json["quantization_config"]`).
    pub fn from_value(value: &serde_json::Value) -> Result<Self, Hy4ConfigError> {
        let obj = value.as_object().ok_or_else(|| Hy4ConfigError::Invalid {
            field: "quantization".to_string(),
            reason: "must be a JSON object".to_string(),
        })?;

        if let Some(method) = obj.get("quant_method").and_then(serde_json::Value::as_str) {
            if method != QUANT_MODE {
                return Err(Hy4ConfigError::Invalid {
                    field: "quantization.quant_method".to_string(),
                    reason: format!("unsupported quant_method '{method}', expected '{QUANT_MODE}'"),
                });
            }
        }

        let mode = match obj.get("mode") {
            None | Some(serde_json::Value::Null) => QUANT_MODE.to_string(),
            Some(v) => v
                .as_str()
                .ok_or_else(|| Hy4ConfigError::Invalid {
                    field: "quantization.mode".to_string(),
                    reason: "must be a string".to_string(),
                })?
                .to_string(),
        };
        let bits_u64 = obj
            .get("bits")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| Hy4ConfigError::MissingField {
                field: "quantization.bits".to_string(),
            })?;
        let bits = u32::try_from(bits_u64).map_err(|_| Hy4ConfigError::Invalid {
            field: "quantization.bits".to_string(),
            reason: format!("value {bits_u64} out of u32 range"),
        })?;
        let group_size_u64 = obj
            .get("group_size")
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| Hy4ConfigError::MissingField {
                field: "quantization.group_size".to_string(),
            })?;
        let group_size = usize::try_from(group_size_u64).map_err(|_| Hy4ConfigError::Invalid {
            field: "quantization.group_size".to_string(),
            reason: format!("value {group_size_u64} out of usize range"),
        })?;

        validate_quant_tuple("quantization", &mode, bits, group_size)?;

        let mut overrides = BTreeMap::new();
        for (key, entry) in obj {
            if matches!(
                key.as_str(),
                "mode" | "bits" | "group_size" | "quant_method"
            ) {
                continue;
            }
            match entry {
                serde_json::Value::Bool(false) => {
                    overrides.insert(key.clone(), None);
                }
                serde_json::Value::Bool(true) => {
                    return Err(Hy4ConfigError::Invalid {
                        field: format!("quantization.{key}"),
                        reason: "boolean override must be false".to_string(),
                    });
                }
                serde_json::Value::Object(ov) => {
                    let ov_mode = match ov.get("mode") {
                        None | Some(serde_json::Value::Null) => mode.clone(),
                        Some(v) => v
                            .as_str()
                            .ok_or_else(|| Hy4ConfigError::Invalid {
                                field: format!("quantization.{key}.mode"),
                                reason: "must be a string".to_string(),
                            })?
                            .to_string(),
                    };
                    let ov_bits = match ov.get("bits") {
                        None => bits,
                        Some(v) => {
                            let raw = v.as_u64().ok_or_else(|| Hy4ConfigError::Invalid {
                                field: format!("quantization.{key}.bits"),
                                reason: "must be an integer".to_string(),
                            })?;
                            u32::try_from(raw).map_err(|_| Hy4ConfigError::Invalid {
                                field: format!("quantization.{key}.bits"),
                                reason: format!("value {raw} out of u32 range"),
                            })?
                        }
                    };
                    let ov_group = match ov.get("group_size") {
                        None => group_size,
                        Some(v) => {
                            let raw = v.as_u64().ok_or_else(|| Hy4ConfigError::Invalid {
                                field: format!("quantization.{key}.group_size"),
                                reason: "must be an integer".to_string(),
                            })?;
                            usize::try_from(raw).map_err(|_| Hy4ConfigError::Invalid {
                                field: format!("quantization.{key}.group_size"),
                                reason: format!("value {raw} out of usize range"),
                            })?
                        }
                    };
                    validate_quant_tuple(
                        &format!("quantization.{key}"),
                        &ov_mode,
                        ov_bits,
                        ov_group,
                    )?;
                    overrides.insert(
                        key.clone(),
                        Some(Hy4ModuleQuantization {
                            mode: ov_mode,
                            bits: ov_bits,
                            group_size: ov_group,
                        }),
                    );
                }
                other => {
                    return Err(Hy4ConfigError::Invalid {
                        field: format!("quantization.{key}"),
                        reason: format!("expected false or object, got {other}"),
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
}

fn validate_quant_tuple(
    field: &str,
    mode: &str,
    bits: u32,
    group_size: usize,
) -> Result<(), Hy4ConfigError> {
    if mode != QUANT_MODE {
        return Err(Hy4ConfigError::Invalid {
            field: format!("{field}.mode"),
            reason: format!("unsupported mode '{mode}', expected '{QUANT_MODE}'"),
        });
    }
    if !matches!(bits, 4 | 5 | 6 | 8) {
        return Err(Hy4ConfigError::Invalid {
            field: format!("{field}.bits"),
            reason: format!("unsupported bits {bits}, expected one of 4, 5, 6, 8"),
        });
    }
    if group_size != QUANT_GROUP {
        return Err(Hy4ConfigError::Invalid {
            field: format!("{field}.group_size"),
            reason: format!("unsupported group_size {group_size}, expected {QUANT_GROUP}"),
        });
    }
    Ok(())
}

/// Rotary position embedding parameters per attention schedule.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Hy4RopeParams {
    pub rope_theta: f64,
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
    #[serde(default)]
    pub mrope_interleaved: bool,
    pub mrope_section: [usize; 3],
}

fn default_rope_type() -> String {
    "default".to_string()
}

/// Speculative decoding metadata embedded in `config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Hy4SpeculativeConfig {
    pub method: String,
    pub model: String,
    #[serde(default)]
    pub num_speculative_tokens: Option<usize>,
    #[serde(default)]
    pub draft_sample_method: Option<String>,
}

/// External Engram storage reference inside `text_config`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Hy4EngramStorageRef {
    pub manifest: String,
    #[serde(default)]
    pub cache_rows: usize,
}

/// Per-layer attention variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hy4LayerAttentionKind {
    /// Sliding-window absorbed MLA (`"sliding_attention"`).
    Swa,
    /// DeepSeek sparse absorbed MLA with Compressed IndexPool (`"deepseek_sparse_attention"`).
    Dsa,
    /// Full causal absorbed MLA (`"full_attention"`).
    Full,
}

/// Per-layer MLP variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hy4MlpKind {
    /// Dense SwiGLU MLP (Layer 0).
    Dense,
    /// 512-expert LatentMoE + shared expert (Layers 1..41).
    Sparse,
}

fn default_rms_norm_eps() -> f32 {
    1e-5
}

fn default_hc_eps() -> f32 {
    1e-6
}

fn default_hc_magnitude() -> f32 {
    2.0
}

fn default_routed_scaling_factor() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

/// Language-model backbone configuration (`text_config`).
#[derive(Debug, Clone, Deserialize)]
pub struct Hy4TextConfig {
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub architectures: Vec<String>,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub routed_expert_hidden_size: Option<usize>,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub swa_num_attention_heads: Option<usize>,
    pub head_dim: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    #[serde(default)]
    pub qk_head_dim: Option<usize>,
    pub v_head_dim: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub sliding_window: usize,
    pub max_position_embeddings: usize,
    pub vocab_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,

    pub swa_pattern: Vec<u8>,
    pub layer_types: Vec<String>,
    pub mlp_layer_types: Vec<String>,
    #[serde(default)]
    pub first_k_dense_replace: Option<usize>,
    pub rope_parameters: BTreeMap<String, Hy4RopeParams>,

    #[serde(default)]
    pub use_mla: bool,
    #[serde(default)]
    pub use_dsa: bool,
    #[serde(default)]
    pub gated_mla: bool,
    #[serde(default)]
    pub learnable_sink: bool,
    #[serde(default)]
    pub sandwich_norm: bool,
    #[serde(default)]
    pub qk_norm: bool,

    #[serde(default)]
    pub use_compressed_indexer: bool,
    #[serde(default)]
    pub index_n_heads: Option<usize>,
    #[serde(default)]
    pub compressed_indexer_num_attention_heads: Option<usize>,
    #[serde(default)]
    pub index_head_dim: Option<usize>,
    #[serde(default)]
    pub compressed_indexer_head_dim: Option<usize>,
    #[serde(default)]
    pub index_topk: Option<usize>,
    #[serde(default)]
    pub compressed_indexer_candidate_topk: Option<usize>,
    #[serde(default)]
    pub compressed_indexer_compress_ratio: Option<usize>,
    #[serde(default)]
    pub compressed_indexer_group_topk: Option<usize>,

    #[serde(default)]
    pub enable_ihc: bool,
    #[serde(default)]
    pub hc_mult: usize,
    #[serde(default = "default_hc_eps")]
    pub hc_eps: f32,
    #[serde(default = "default_hc_magnitude")]
    pub hc_magnitude: f32,

    #[serde(default)]
    pub engram_layer_ids: Vec<usize>,
    #[serde(default)]
    pub engram_max_ngram_size: Option<usize>,
    #[serde(default)]
    pub engram_n_embed_per_ngram: Option<usize>,
    #[serde(default)]
    pub engram_n_head_per_ngram: Option<usize>,
    #[serde(default)]
    pub engram_pad_id: Option<u32>,
    #[serde(default)]
    pub engram_seed: Option<u64>,
    #[serde(default)]
    pub engram_embed_random_seed: Option<u64>,
    #[serde(default)]
    pub engram_vocab_size: Vec<usize>,
    #[serde(default)]
    pub engram_layer_head_vocab_sizes: BTreeMap<String, Vec<Vec<usize>>>,
    #[serde(default)]
    pub engram_storage: Option<Hy4EngramStorageRef>,

    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub n_shared_experts: usize,
    #[serde(default)]
    pub swiglu_limit: Option<f32>,
    #[serde(default = "default_routed_scaling_factor")]
    pub routed_scaling_factor: f32,
    #[serde(default)]
    pub norm_topk_prob: bool,
    #[serde(default)]
    pub moe_router_use_sigmoid: bool,
    #[serde(default)]
    pub moe_router_enable_expert_bias: bool,
    #[serde(default)]
    pub n_group: Option<usize>,
    #[serde(default)]
    pub topk_group: Option<usize>,

    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub eos_token_id: Option<DeclaredStops>,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    #[serde(default)]
    pub speculative_config: Option<Hy4SpeculativeConfig>,
    #[serde(default)]
    pub dfly_block_size: Option<usize>,
    #[serde(default)]
    pub dfly_num_hidden_layers: Option<usize>,
    #[serde(default)]
    pub dfly_target_kv_layers: Option<Vec<usize>>,
    #[serde(default)]
    pub dfly_target_index_layer: Option<Vec<usize>>,
    #[serde(default)]
    pub dfly_target_index_topk: Option<usize>,
    #[serde(default)]
    pub dfly_mask_token_id: Option<u32>,
    #[serde(default)]
    pub dfly_mtp_fusion: Option<String>,
    #[serde(default)]
    pub dfly_enable_hidden_correction: Option<bool>,
    #[serde(default)]
    pub dfly_context_local_window: Option<usize>,
}

impl Hy4TextConfig {
    /// Latent expert intermediate input/output dimension (`routed_expert_hidden_size`,
    /// falling back to `moe_intermediate_size`).
    pub fn latent_expert_dim(&self) -> usize {
        self.routed_expert_hidden_size
            .unwrap_or(self.moe_intermediate_size)
    }

    /// Number of attention heads for layer `layer_idx`.
    pub fn layer_num_heads(&self, layer_idx: usize) -> usize {
        if self.is_swa_layer(layer_idx) {
            self.swa_num_attention_heads
                .unwrap_or(self.num_attention_heads)
        } else {
            self.num_attention_heads
        }
    }

    /// Whether `layer_idx` uses sliding-window attention (`swa_pattern[layer_idx] == 1`).
    pub fn is_swa_layer(&self, layer_idx: usize) -> bool {
        self.swa_pattern.get(layer_idx).copied().unwrap_or(0) == 1
    }

    /// Resolved attention kind for `layer_idx`.
    pub fn layer_attention_kind(&self, layer_idx: usize) -> Option<Hy4LayerAttentionKind> {
        match self.layer_types.get(layer_idx).map(String::as_str) {
            Some("sliding_attention") => Some(Hy4LayerAttentionKind::Swa),
            Some("deepseek_sparse_attention") => Some(Hy4LayerAttentionKind::Dsa),
            Some("full_attention") => Some(Hy4LayerAttentionKind::Full),
            _ => None,
        }
    }

    /// Resolved MLP kind for `layer_idx`.
    pub fn layer_mlp_kind(&self, layer_idx: usize) -> Option<Hy4MlpKind> {
        match self.mlp_layer_types.get(layer_idx).map(String::as_str) {
            Some("dense") => Some(Hy4MlpKind::Dense),
            Some("sparse" | "moe") => Some(Hy4MlpKind::Sparse),
            _ => None,
        }
    }

    /// Resolved DSA Compressed Indexer head count (`16`).
    pub fn indexer_num_heads(&self) -> usize {
        self.index_n_heads
            .or(self.compressed_indexer_num_attention_heads)
            .unwrap_or(16)
    }

    /// Resolved DSA Compressed Indexer head dimension (`128`).
    pub fn indexer_head_dim(&self) -> usize {
        self.index_head_dim
            .or(self.compressed_indexer_head_dim)
            .unwrap_or(128)
    }

    /// Resolved DSA Compressed Indexer group compression ratio (`4`).
    pub fn indexer_compress_ratio(&self) -> usize {
        self.compressed_indexer_compress_ratio.unwrap_or(4)
    }

    /// Resolved DSA Compressed Indexer candidate top-k (`2048`).
    pub fn indexer_topk(&self) -> usize {
        self.index_topk
            .or(self.compressed_indexer_candidate_topk)
            .unwrap_or(2048)
    }

    /// Number of active N-gram orders (`engram_max_ngram_size - 1`, i.e. `2` for 2-gram + 3-gram).
    pub fn engram_num_orders(&self) -> usize {
        self.engram_max_ngram_size.unwrap_or(3).saturating_sub(1)
    }

    /// Validate all structural invariants of [`Hy4TextConfig`].
    pub fn validate(&self) -> Result<(), Hy4ConfigError> {
        if !self.model_type.is_empty() && self.model_type != MODEL_TYPE {
            return Err(Hy4ConfigError::Invalid {
                field: "text_config.model_type".to_string(),
                reason: format!("expected '{MODEL_TYPE}', got '{}'", self.model_type),
            });
        }
        for (field, val) in [
            ("text_config.hidden_size", self.hidden_size),
            ("text_config.intermediate_size", self.intermediate_size),
            (
                "text_config.moe_intermediate_size",
                self.moe_intermediate_size,
            ),
            ("text_config.num_hidden_layers", self.num_hidden_layers),
            ("text_config.num_attention_heads", self.num_attention_heads),
            ("text_config.num_key_value_heads", self.num_key_value_heads),
            ("text_config.head_dim", self.head_dim),
            ("text_config.qk_nope_head_dim", self.qk_nope_head_dim),
            ("text_config.qk_rope_head_dim", self.qk_rope_head_dim),
            ("text_config.v_head_dim", self.v_head_dim),
            ("text_config.q_lora_rank", self.q_lora_rank),
            ("text_config.kv_lora_rank", self.kv_lora_rank),
            ("text_config.sliding_window", self.sliding_window),
            (
                "text_config.max_position_embeddings",
                self.max_position_embeddings,
            ),
            ("text_config.vocab_size", self.vocab_size),
            ("text_config.n_routed_experts", self.n_routed_experts),
            ("text_config.num_experts_per_tok", self.num_experts_per_tok),
        ] {
            if val == 0 {
                return Err(Hy4ConfigError::Invalid {
                    field: field.to_string(),
                    reason: "must be non-zero".to_string(),
                });
            }
        }
        if let Some(swa_heads) = self.swa_num_attention_heads {
            if swa_heads == 0 {
                return Err(Hy4ConfigError::Invalid {
                    field: "text_config.swa_num_attention_heads".to_string(),
                    reason: "must be non-zero when present".to_string(),
                });
            }
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(Hy4ConfigError::Invalid {
                field: "text_config.rms_norm_eps".to_string(),
                reason: "must be finite and > 0".to_string(),
            });
        }
        if let Some(qk_dim) = self.qk_head_dim {
            if qk_dim != self.qk_nope_head_dim + self.qk_rope_head_dim {
                return Err(Hy4ConfigError::Invalid {
                    field: "text_config.qk_head_dim".to_string(),
                    reason: format!(
                        "{qk_dim} != qk_nope_head_dim ({}) + qk_rope_head_dim ({})",
                        self.qk_nope_head_dim, self.qk_rope_head_dim
                    ),
                });
            }
        }
        if self.num_experts_per_tok > self.n_routed_experts {
            return Err(Hy4ConfigError::Invalid {
                field: "text_config.num_experts_per_tok".to_string(),
                reason: format!(
                    "{} exceeds n_routed_experts {}",
                    self.num_experts_per_tok, self.n_routed_experts
                ),
            });
        }
        if let Some(limit) = self.swiglu_limit {
            if !limit.is_finite() || limit <= 0.0 {
                return Err(Hy4ConfigError::Invalid {
                    field: "text_config.swiglu_limit".to_string(),
                    reason: "must be finite and > 0".to_string(),
                });
            }
        }
        if !self.routed_scaling_factor.is_finite() || self.routed_scaling_factor <= 0.0 {
            return Err(Hy4ConfigError::Invalid {
                field: "text_config.routed_scaling_factor".to_string(),
                reason: "must be finite and > 0".to_string(),
            });
        }
        if self.enable_ihc && self.hc_mult == 0 {
            return Err(Hy4ConfigError::Invalid {
                field: "text_config.hc_mult".to_string(),
                reason: "must be non-zero when enable_ihc is true".to_string(),
            });
        }
        if self.swa_pattern.len() != self.num_hidden_layers {
            return Err(Hy4ConfigError::Invalid {
                field: "text_config.swa_pattern".to_string(),
                reason: format!(
                    "length {} disagrees with num_hidden_layers {}",
                    self.swa_pattern.len(),
                    self.num_hidden_layers
                ),
            });
        }
        if self.layer_types.len() != self.num_hidden_layers {
            return Err(Hy4ConfigError::Invalid {
                field: "text_config.layer_types".to_string(),
                reason: format!(
                    "length {} disagrees with num_hidden_layers {}",
                    self.layer_types.len(),
                    self.num_hidden_layers
                ),
            });
        }
        if self.mlp_layer_types.len() != self.num_hidden_layers {
            return Err(Hy4ConfigError::Invalid {
                field: "text_config.mlp_layer_types".to_string(),
                reason: format!(
                    "length {} disagrees with num_hidden_layers {}",
                    self.mlp_layer_types.len(),
                    self.num_hidden_layers
                ),
            });
        }
        for i in 0..self.num_hidden_layers {
            let swa = self.swa_pattern[i];
            if swa > 1 {
                return Err(Hy4ConfigError::Invalid {
                    field: format!("text_config.swa_pattern[{i}]"),
                    reason: format!("must be 0 or 1, got {swa}"),
                });
            }
            let attn_kind =
                self.layer_attention_kind(i)
                    .ok_or_else(|| Hy4ConfigError::Invalid {
                        field: format!("text_config.layer_types[{i}]"),
                        reason: format!("unsupported layer type '{}'", self.layer_types[i]),
                    })?;
            let expected_swa = matches!(attn_kind, Hy4LayerAttentionKind::Swa);
            if (swa == 1) != expected_swa {
                return Err(Hy4ConfigError::Invalid {
                    field: format!("text_config.swa_pattern[{i}]"),
                    reason: format!(
                        "swa_pattern={swa} disagrees with layer_types[{i}]='{}'",
                        self.layer_types[i]
                    ),
                });
            }
            if self.layer_mlp_kind(i).is_none() {
                return Err(Hy4ConfigError::Invalid {
                    field: format!("text_config.mlp_layer_types[{i}]"),
                    reason: format!("unsupported MLP layer type '{}'", self.mlp_layer_types[i]),
                });
            }
        }
        if self.rope_parameters.is_empty() {
            return Err(Hy4ConfigError::MissingField {
                field: "text_config.rope_parameters".to_string(),
            });
        }
        for (name, rope) in &self.rope_parameters {
            if !rope.rope_theta.is_finite() || rope.rope_theta <= 0.0 {
                return Err(Hy4ConfigError::Invalid {
                    field: format!("text_config.rope_parameters.{name}.rope_theta"),
                    reason: "must be finite and > 0".to_string(),
                });
            }
            let section_dims: usize = rope.mrope_section.iter().sum::<usize>() * 2;
            if section_dims != self.qk_rope_head_dim {
                return Err(Hy4ConfigError::Invalid {
                    field: format!("text_config.rope_parameters.{name}.mrope_section"),
                    reason: format!(
                        "2 * sum(mrope_section) = {section_dims} disagrees with qk_rope_head_dim {}",
                        self.qk_rope_head_dim
                    ),
                });
            }
        }

        let mut seen_engram = BTreeSet::new();
        for &layer_id in &self.engram_layer_ids {
            if layer_id >= self.num_hidden_layers {
                return Err(Hy4ConfigError::Invalid {
                    field: "text_config.engram_layer_ids".to_string(),
                    reason: format!(
                        "engram layer id {layer_id} exceeds num_hidden_layers {}",
                        self.num_hidden_layers
                    ),
                });
            }
            if !seen_engram.insert(layer_id) {
                return Err(Hy4ConfigError::Invalid {
                    field: "text_config.engram_layer_ids".to_string(),
                    reason: format!("duplicate engram layer id {layer_id}"),
                });
            }
        }
        if !self.engram_layer_ids.is_empty() {
            let max_ngram = self.engram_max_ngram_size.unwrap_or(0);
            if max_ngram < 2 {
                return Err(Hy4ConfigError::Invalid {
                    field: "text_config.engram_max_ngram_size".to_string(),
                    reason: format!(
                        "must be >= 2 when engram_layer_ids is non-empty, got {max_ngram}"
                    ),
                });
            }
            if self.engram_n_embed_per_ngram.unwrap_or(0) == 0
                || self.engram_n_head_per_ngram.unwrap_or(0) == 0
            {
                return Err(Hy4ConfigError::Invalid {
                    field: "text_config.engram".to_string(),
                    reason: "engram_n_embed_per_ngram and engram_n_head_per_ngram must be > 0"
                        .to_string(),
                });
            }
        }
        if let Some(storage) = &self.engram_storage {
            if !is_safe_relative_path(&storage.manifest) {
                return Err(Hy4ConfigError::Invalid {
                    field: "text_config.engram_storage.manifest".to_string(),
                    reason: format!(
                        "manifest '{}' must be a safe relative path",
                        storage.manifest
                    ),
                });
            }
        }
        Ok(())
    }
}

/// SigLIP2-400M + Perceive vision encoder configuration (`vision_config`).
#[derive(Debug, Clone, Deserialize)]
pub struct Hy4VisionConfig {
    #[serde(default)]
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    #[serde(default = "default_num_channels")]
    pub num_channels: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub out_hidden_size: usize,
    pub interpolate_mode: String,
    pub rope_2d_theta: f64,
    #[serde(default = "default_rope_2d_percent")]
    pub rope_2d_percent: f64,
    pub perceive_pre_norm: bool,
    #[serde(default)]
    pub perceive_post_norm: bool,
    #[serde(default = "default_true")]
    pub add_patchemb_bias: bool,
    pub min_image_size: usize,
    pub max_image_size: usize,
    #[serde(default)]
    pub max_vit_seq_len: Option<usize>,
    #[serde(default)]
    pub img_max_token_num: Option<usize>,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_vision_hidden_act")]
    pub hidden_act: String,
    #[serde(default)]
    pub projector_type: Option<String>,
}

fn default_num_channels() -> usize {
    3
}

fn default_rope_2d_percent() -> f64 {
    1.0
}

fn default_vision_hidden_act() -> String {
    "gelu".to_string()
}

impl Hy4VisionConfig {
    /// Per-head attention width (`hidden_size / num_attention_heads`, `72` for SigLIP2-400M).
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// Merged patch hidden dimension fed into `perceive.proj` (`hidden_size * merge^2`).
    pub fn merged_hidden_size(&self) -> usize {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }

    /// Validate all structural fields of [`Hy4VisionConfig`].
    pub fn validate(&self, expected_text_hidden: usize) -> Result<(), Hy4ConfigError> {
        if !self.model_type.is_empty() && self.model_type != MODEL_TYPE {
            return Err(Hy4ConfigError::Invalid {
                field: "vision_config.model_type".to_string(),
                reason: format!("expected '{MODEL_TYPE}', got '{}'", self.model_type),
            });
        }
        for (field, val) in [
            ("vision_config.hidden_size", self.hidden_size),
            ("vision_config.intermediate_size", self.intermediate_size),
            ("vision_config.num_hidden_layers", self.num_hidden_layers),
            (
                "vision_config.num_attention_heads",
                self.num_attention_heads,
            ),
            ("vision_config.num_channels", self.num_channels),
            ("vision_config.patch_size", self.patch_size),
            ("vision_config.spatial_merge_size", self.spatial_merge_size),
            ("vision_config.out_hidden_size", self.out_hidden_size),
            ("vision_config.min_image_size", self.min_image_size),
            ("vision_config.max_image_size", self.max_image_size),
        ] {
            if val == 0 {
                return Err(Hy4ConfigError::Invalid {
                    field: field.to_string(),
                    reason: "must be non-zero".to_string(),
                });
            }
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(Hy4ConfigError::Invalid {
                field: "vision_config.hidden_size".to_string(),
                reason: format!(
                    "{} is not divisible by num_attention_heads {}",
                    self.hidden_size, self.num_attention_heads
                ),
            });
        }
        if self.min_image_size > self.max_image_size {
            return Err(Hy4ConfigError::Invalid {
                field: "vision_config.min_image_size".to_string(),
                reason: format!(
                    "{} exceeds max_image_size {}",
                    self.min_image_size, self.max_image_size
                ),
            });
        }
        if self.out_hidden_size != expected_text_hidden {
            return Err(Hy4ConfigError::Invalid {
                field: "vision_config.out_hidden_size".to_string(),
                reason: format!(
                    "{} disagrees with text_config.hidden_size {expected_text_hidden}",
                    self.out_hidden_size
                ),
            });
        }
        if self.interpolate_mode != "bilinear" {
            return Err(Hy4ConfigError::Invalid {
                field: "vision_config.interpolate_mode".to_string(),
                reason: format!(
                    "unsupported interpolate_mode '{}', expected 'bilinear'",
                    self.interpolate_mode
                ),
            });
        }
        if !self.rope_2d_theta.is_finite() || self.rope_2d_theta <= 0.0 {
            return Err(Hy4ConfigError::Invalid {
                field: "vision_config.rope_2d_theta".to_string(),
                reason: "must be finite and > 0".to_string(),
            });
        }
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
struct RawHy4Config {
    #[serde(default)]
    architectures: Vec<String>,
    model_type: String,
    #[serde(default)]
    text_config: Option<Hy4TextConfig>,
    #[serde(default)]
    vision_config: Option<Hy4VisionConfig>,
    #[serde(default)]
    quantization: Option<serde_json::Value>,
    #[serde(default)]
    quantization_config: Option<serde_json::Value>,
    #[serde(default)]
    speculative_config: Option<Hy4SpeculativeConfig>,
    #[serde(default)]
    dfly_num_hidden_layers: Option<usize>,
    #[serde(default)]
    dfly_target_kv_layers: Option<Vec<usize>>,
    #[serde(default)]
    dfly_target_index_layer: Option<Vec<usize>>,
    #[serde(default)]
    dfly_target_index_topk: Option<usize>,
    #[serde(default)]
    dfly_mask_token_id: Option<u32>,
    #[serde(default)]
    dfly_mtp_fusion: Option<String>,
    #[serde(default)]
    dfly_enable_hidden_correction: Option<bool>,
    #[serde(default)]
    dfly_context_local_window: Option<usize>,
    #[serde(default)]
    image_start_token_id: Option<u32>,
    #[serde(default)]
    image_token_id: Option<u32>,
    #[serde(default)]
    image_end_token_id: Option<u32>,
    #[serde(default)]
    image_newline_token_id: Option<u32>,
    #[serde(default)]
    video_start_token_id: Option<u32>,
    #[serde(default)]
    video_token_id: Option<u32>,
    #[serde(default)]
    video_end_token_id: Option<u32>,
    #[serde(default)]
    spatial_merge_size: Option<usize>,
    #[serde(default)]
    eos_token_id: Option<DeclaredStops>,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
}

/// Top-level `Hy4-flash` checkpoint configuration (`config.json`).
#[derive(Debug, Clone)]
pub struct Hy4Config {
    pub architectures: Vec<String>,
    pub model_type: String,
    pub text: Hy4TextConfig,
    pub vision: Option<Hy4VisionConfig>,
    pub quantization: Option<Hy4QuantizationConfig>,
    pub speculative_config: Option<Hy4SpeculativeConfig>,
    pub dfly_num_hidden_layers: Option<usize>,
    pub dfly_target_kv_layers: Option<Vec<usize>>,
    pub dfly_target_index_layer: Option<Vec<usize>>,
    pub dfly_target_index_topk: Option<usize>,
    pub dfly_mask_token_id: Option<u32>,
    pub dfly_mtp_fusion: Option<String>,
    pub dfly_enable_hidden_correction: Option<bool>,
    pub dfly_context_local_window: Option<usize>,
    pub image_start_token_id: Option<u32>,
    pub image_token_id: Option<u32>,
    pub image_end_token_id: Option<u32>,
    pub image_newline_token_id: Option<u32>,
    pub video_start_token_id: Option<u32>,
    pub video_token_id: Option<u32>,
    pub video_end_token_id: Option<u32>,
    pub spatial_merge_size: Option<usize>,
    pub eos_token_id: Option<DeclaredStops>,
    pub tie_word_embeddings: bool,
}

impl Hy4Config {
    /// Parse and validate `config.json` from a JSON string.
    pub fn from_json(json: &str) -> Result<Self, Hy4ConfigError> {
        let raw: RawHy4Config = serde_json::from_str(json).map_err(|err| Hy4ConfigError::Json {
            path: PathBuf::from("config.json"),
            reason: err.to_string(),
        })?;
        Self::from_raw(raw, json)
    }

    /// Load and validate `config.json` from disk.
    pub fn from_file(path: &Path) -> Result<Self, Hy4ConfigError> {
        let raw_text = std::fs::read_to_string(path).map_err(|err| Hy4ConfigError::Io {
            path: path.to_path_buf(),
            reason: err.to_string(),
        })?;
        let raw: RawHy4Config =
            serde_json::from_str(&raw_text).map_err(|err| Hy4ConfigError::Json {
                path: path.to_path_buf(),
                reason: err.to_string(),
            })?;
        Self::from_raw(raw, &raw_text)
    }

    fn from_raw(raw: RawHy4Config, raw_text: &str) -> Result<Self, Hy4ConfigError> {
        if raw.model_type != MODEL_TYPE {
            return Err(Hy4ConfigError::Invalid {
                field: "model_type".to_string(),
                reason: format!("expected '{MODEL_TYPE}', got '{}'", raw.model_type),
            });
        }
        if raw.architectures.is_empty()
            || !raw
                .architectures
                .iter()
                .any(|arch| ARCHITECTURES.contains(&arch.as_str()))
        {
            return Err(Hy4ConfigError::Invalid {
                field: "architectures".to_string(),
                reason: format!(
                    "unsupported architectures {:?}; expected one of {:?}",
                    raw.architectures, ARCHITECTURES
                ),
            });
        }

        let text = match raw.text_config {
            Some(t) => t,
            None => serde_json::from_str::<Hy4TextConfig>(raw_text).map_err(|err| {
                Hy4ConfigError::MissingField {
                    field: format!("text_config ({err})"),
                }
            })?,
        };
        text.validate()?;

        let is_vlm = raw
            .architectures
            .iter()
            .any(|a| a == "HYV4FlashForConditionalGeneration");
        if is_vlm && raw.vision_config.is_none() {
            return Err(Hy4ConfigError::MissingField {
                field: "vision_config".to_string(),
            });
        }
        if let Some(vision) = &raw.vision_config {
            vision.validate(text.hidden_size)?;
        }

        let quantization = match raw.quantization.or(raw.quantization_config) {
            Some(v) if !v.is_null() => Some(Hy4QuantizationConfig::from_value(&v)?),
            _ => None,
        };

        let speculative_config = raw
            .speculative_config
            .or_else(|| text.speculative_config.clone());
        let dfly_num_hidden_layers = raw.dfly_num_hidden_layers.or(text.dfly_num_hidden_layers);
        let dfly_target_kv_layers = raw
            .dfly_target_kv_layers
            .or_else(|| text.dfly_target_kv_layers.clone());
        let dfly_target_index_layer = raw
            .dfly_target_index_layer
            .or_else(|| text.dfly_target_index_layer.clone());
        let dfly_target_index_topk = raw.dfly_target_index_topk.or(text.dfly_target_index_topk);
        let dfly_mask_token_id = raw.dfly_mask_token_id.or(text.dfly_mask_token_id);
        let dfly_mtp_fusion = raw.dfly_mtp_fusion.or_else(|| text.dfly_mtp_fusion.clone());
        let dfly_enable_hidden_correction = raw
            .dfly_enable_hidden_correction
            .or(text.dfly_enable_hidden_correction);
        let dfly_context_local_window = raw
            .dfly_context_local_window
            .or(text.dfly_context_local_window);
        let tie_word_embeddings = raw.tie_word_embeddings.unwrap_or(text.tie_word_embeddings);
        let eos_token_id = raw.eos_token_id.or_else(|| text.eos_token_id.clone());

        Ok(Self {
            architectures: raw.architectures,
            model_type: raw.model_type,
            text,
            vision: raw.vision_config,
            quantization,
            speculative_config,
            dfly_num_hidden_layers,
            dfly_target_kv_layers,
            dfly_target_index_layer,
            dfly_target_index_topk,
            dfly_mask_token_id,
            dfly_mtp_fusion,
            dfly_enable_hidden_correction,
            dfly_context_local_window,
            image_start_token_id: raw.image_start_token_id,
            image_token_id: raw.image_token_id,
            image_end_token_id: raw.image_end_token_id,
            image_newline_token_id: raw.image_newline_token_id,
            video_start_token_id: raw.video_start_token_id,
            video_token_id: raw.video_token_id,
            video_end_token_id: raw.video_end_token_id,
            spatial_merge_size: raw.spatial_merge_size,
            eos_token_id,
            tie_word_embeddings,
        })
    }

    /// Collect all declared stop token IDs across top-level and `text_config`.
    pub fn stop_token_ids(&self) -> BTreeSet<u32> {
        let mut out = BTreeSet::new();
        if let Some(stops) = &self.eos_token_id {
            out.extend(stops.to_set());
        }
        if let Some(stops) = &self.text.eos_token_id {
            out.extend(stops.to_set());
        }
        out
    }
}

fn default_true_sampling() -> bool {
    true
}

fn default_temperature() -> f32 {
    0.9
}

fn default_top_k() -> i32 {
    -1
}

fn default_top_p() -> f32 {
    1.0
}

fn deserialize_top_p<'de, D>(deserializer: D) -> Result<f32, D::Error>
where
    D: Deserializer<'de>,
{
    let v = serde_json::Value::deserialize(deserializer)?;
    match v {
        serde_json::Value::Number(n) => n
            .as_f64()
            .map(|f| f as f32)
            .ok_or_else(|| serde::de::Error::custom("top_p must be a finite number")),
        other => Err(serde::de::Error::custom(format!(
            "top_p must be numeric, got {other}"
        ))),
    }
}

/// Generation defaults parsed from `generation_config.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Hy4GenerationConfig {
    pub bos_token_id: u32,
    pub eos_token_id: DeclaredStops,
    pub pad_token_id: u32,
    #[serde(default = "default_true_sampling")]
    pub do_sample: bool,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_k")]
    pub top_k: i32,
    #[serde(default = "default_top_p", deserialize_with = "deserialize_top_p")]
    pub top_p: f32,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
}

impl Hy4GenerationConfig {
    /// Parse and validate `generation_config.json` from JSON text.
    pub fn from_json(json: &str) -> Result<Self, Hy4ConfigError> {
        let cfg: Self = serde_json::from_str(json).map_err(|err| Hy4ConfigError::Json {
            path: PathBuf::from("generation_config.json"),
            reason: err.to_string(),
        })?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Load and validate `generation_config.json` from disk.
    pub fn from_file(path: &Path) -> Result<Self, Hy4ConfigError> {
        let raw = std::fs::read_to_string(path).map_err(|err| Hy4ConfigError::Io {
            path: path.to_path_buf(),
            reason: err.to_string(),
        })?;
        let cfg: Self = serde_json::from_str(&raw).map_err(|err| Hy4ConfigError::Json {
            path: path.to_path_buf(),
            reason: err.to_string(),
        })?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate sampling bounds and required stop identifiers.
    pub fn validate(&self) -> Result<(), Hy4ConfigError> {
        if self.eos_token_id.to_set().is_empty() {
            return Err(Hy4ConfigError::Invalid {
                field: "generation_config.eos_token_id".to_string(),
                reason: "eos_token_id list must not be empty".to_string(),
            });
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(Hy4ConfigError::Invalid {
                field: "generation_config.temperature".to_string(),
                reason: format!("must be finite and >= 0, got {}", self.temperature),
            });
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(Hy4ConfigError::Invalid {
                field: "generation_config.top_p".to_string(),
                reason: format!("must be in (0.0, 1.0], got {}", self.top_p),
            });
        }
        if self.top_k != -1 && self.top_k <= 0 {
            return Err(Hy4ConfigError::Invalid {
                field: "generation_config.top_k".to_string(),
                reason: format!("must be -1 or > 0, got {}", self.top_k),
            });
        }
        if let Some(min_p) = self.min_p {
            if !min_p.is_finite() || !(0.0..=1.0).contains(&min_p) {
                return Err(Hy4ConfigError::Invalid {
                    field: "generation_config.min_p".to_string(),
                    reason: format!("must be in [0.0, 1.0], got {min_p}"),
                });
            }
        }
        if let Some(rep) = self.repetition_penalty {
            if !rep.is_finite() || rep <= 0.0 {
                return Err(Hy4ConfigError::Invalid {
                    field: "generation_config.repetition_penalty".to_string(),
                    reason: format!("must be finite and > 0, got {rep}"),
                });
            }
        }
        if let Some(presence) = self.presence_penalty {
            if !presence.is_finite() {
                return Err(Hy4ConfigError::Invalid {
                    field: "generation_config.presence_penalty".to_string(),
                    reason: format!("must be finite, got {presence}"),
                });
            }
        }
        if let Some(frequency) = self.frequency_penalty {
            if !frequency.is_finite() {
                return Err(Hy4ConfigError::Invalid {
                    field: "generation_config.frequency_penalty".to_string(),
                    reason: format!("must be finite, got {frequency}"),
                });
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize)]
struct Dfly2NestedText {
    #[serde(default)]
    v_head_dim: Option<usize>,
    #[serde(default)]
    vocab_size: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawDfly2QuantConfig {
    group_size: usize,
}

#[derive(Debug, Clone, Deserialize)]
struct RawDfly2Config {
    model_type: String,
    block_size: usize,
    num_hidden_layers: usize,
    num_target_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    #[serde(default)]
    v_head_dim: Option<usize>,
    #[serde(default)]
    vocab_size: Option<usize>,
    #[serde(default = "default_rms_norm_eps")]
    rms_norm_eps: f32,
    rope_theta: f64,
    #[serde(default)]
    mrope_interleaved: bool,
    mrope_section: [usize; 3],
    target_kv_layers: Vec<usize>,
    target_index_layer: Vec<usize>,
    target_layer_ids: Vec<usize>,
    target_index_topk: usize,
    index_compress_ratio: usize,
    index_group_topk: usize,
    index_head_dim: usize,
    index_num_heads: usize,
    mask_token_id: u32,
    mtp_fusion: String,
    enable_hidden_correction: bool,
    #[serde(default)]
    context_local_window: Option<usize>,
    #[serde(default)]
    final_hidden_layer_id: Option<usize>,
    #[serde(default)]
    quantization_config: Option<RawDfly2QuantConfig>,
    #[serde(default)]
    text_config: Option<Dfly2NestedText>,
}

/// Bundled `DFly2` (`hy_v4_flash_dfly`) speculative drafter configuration (`dfly/config.json`).
#[derive(Debug, Clone, PartialEq)]
pub struct Dfly2Config {
    pub model_type: String,
    pub block_size: usize,
    pub num_hidden_layers: usize,
    pub num_target_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub vocab_size: Option<usize>,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub mrope_interleaved: bool,
    pub mrope_section: [usize; 3],
    pub target_kv_layers: Vec<usize>,
    pub target_index_layer: Vec<usize>,
    pub target_layer_ids: Vec<usize>,
    pub target_index_topk: usize,
    pub index_compress_ratio: usize,
    pub index_group_topk: usize,
    pub index_head_dim: usize,
    pub index_num_heads: usize,
    pub mask_token_id: u32,
    pub mtp_fusion: String,
    pub enable_hidden_correction: bool,
    pub context_local_window: Option<usize>,
    pub final_hidden_layer_id: Option<usize>,
    pub quant_group_size: Option<usize>,
}

impl Dfly2Config {
    /// Parse and validate `dfly/config.json` from JSON text.
    pub fn from_json(json: &str) -> Result<Self, Hy4ConfigError> {
        let raw: RawDfly2Config =
            serde_json::from_str(json).map_err(|err| Hy4ConfigError::Json {
                path: PathBuf::from("dfly/config.json"),
                reason: err.to_string(),
            })?;
        Self::from_raw(raw)
    }

    /// Load and validate `dfly/config.json` from disk.
    pub fn from_file(path: &Path) -> Result<Self, Hy4ConfigError> {
        let text = std::fs::read_to_string(path).map_err(|err| Hy4ConfigError::Io {
            path: path.to_path_buf(),
            reason: err.to_string(),
        })?;
        let raw: RawDfly2Config =
            serde_json::from_str(&text).map_err(|err| Hy4ConfigError::Json {
                path: path.to_path_buf(),
                reason: err.to_string(),
            })?;
        Self::from_raw(raw)
    }

    fn from_raw(raw: RawDfly2Config) -> Result<Self, Hy4ConfigError> {
        let v_head_dim = raw
            .v_head_dim
            .or_else(|| raw.text_config.as_ref().and_then(|t| t.v_head_dim))
            .unwrap_or(raw.qk_nope_head_dim + raw.qk_rope_head_dim);
        let vocab_size = raw
            .vocab_size
            .or_else(|| raw.text_config.as_ref().and_then(|t| t.vocab_size));
        let cfg = Self {
            model_type: raw.model_type,
            block_size: raw.block_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_target_layers: raw.num_target_layers,
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_attention_heads: raw.num_attention_heads,
            q_lora_rank: raw.q_lora_rank,
            kv_lora_rank: raw.kv_lora_rank,
            qk_nope_head_dim: raw.qk_nope_head_dim,
            qk_rope_head_dim: raw.qk_rope_head_dim,
            v_head_dim,
            vocab_size,
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta: raw.rope_theta,
            mrope_interleaved: raw.mrope_interleaved,
            mrope_section: raw.mrope_section,
            target_kv_layers: raw.target_kv_layers,
            target_index_layer: raw.target_index_layer,
            target_layer_ids: raw.target_layer_ids,
            target_index_topk: raw.target_index_topk,
            index_compress_ratio: raw.index_compress_ratio,
            index_group_topk: raw.index_group_topk,
            index_head_dim: raw.index_head_dim,
            index_num_heads: raw.index_num_heads,
            mask_token_id: raw.mask_token_id,
            mtp_fusion: raw.mtp_fusion,
            enable_hidden_correction: raw.enable_hidden_correction,
            context_local_window: raw.context_local_window,
            final_hidden_layer_id: raw.final_hidden_layer_id,
            quant_group_size: raw.quantization_config.map(|q| q.group_size),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Synthesize a validated [`Dfly2Config`] directly from the target
    /// checkpoint's root `config.json` (`dfly_*` and `speculative_config`
    /// fields) when DFly2 weights live inline in `model.safetensors.index.json`
    /// (`model.dfly_layers.*`) or root `dfly.safetensors` without a separate
    /// `dfly/config.json`.
    pub fn from_target_config(target: &Hy4Config) -> Result<Option<Self>, Hy4ConfigError> {
        let tc = &target.text;
        let Some(num_hidden_layers) = tc.dfly_num_hidden_layers.filter(|&n| n > 0) else {
            return Ok(None);
        };
        let target_kv_layers = match &tc.dfly_target_kv_layers {
            Some(v) if !v.is_empty() => v.clone(),
            _ => return Ok(None),
        };
        let target_index_layer = match &tc.dfly_target_index_layer {
            Some(v) if !v.is_empty() => v.clone(),
            _ => target_kv_layers.clone(),
        };
        let block_size = tc
            .dfly_block_size
            .or_else(|| {
                tc.speculative_config
                    .as_ref()
                    .and_then(|s| s.num_speculative_tokens)
                    .map(|n| n + 1)
            })
            .unwrap_or(6);
        let rope_params = tc
            .rope_parameters
            .get("deepseek_sparse_attention")
            .or_else(|| tc.rope_parameters.get("full_attention"))
            .or_else(|| tc.rope_parameters.values().next());
        let rope_theta = rope_params.map_or(10_000_000.0, |r| r.rope_theta);
        let mrope_interleaved = rope_params.is_none_or(|r| r.mrope_interleaved);
        let mrope_section = rope_params.map_or([12, 10, 10], |r| r.mrope_section);

        let cfg = Self {
            model_type: DFLY2_MODEL_TYPE.to_string(),
            block_size,
            num_hidden_layers,
            num_target_layers: tc.num_hidden_layers,
            hidden_size: tc.hidden_size,
            intermediate_size: tc.intermediate_size,
            num_attention_heads: tc.num_attention_heads,
            q_lora_rank: tc.q_lora_rank,
            kv_lora_rank: tc.kv_lora_rank,
            qk_nope_head_dim: tc.qk_nope_head_dim,
            qk_rope_head_dim: tc.qk_rope_head_dim,
            v_head_dim: tc.v_head_dim,
            vocab_size: Some(tc.vocab_size),
            rms_norm_eps: tc.rms_norm_eps,
            rope_theta,
            mrope_interleaved,
            mrope_section,
            target_layer_ids: target_kv_layers.clone(),
            target_kv_layers,
            target_index_layer,
            target_index_topk: tc.dfly_target_index_topk.unwrap_or(2048),
            index_compress_ratio: tc.indexer_compress_ratio(),
            index_group_topk: tc.compressed_indexer_group_topk.unwrap_or(512),
            index_head_dim: tc.indexer_head_dim(),
            index_num_heads: tc.indexer_num_heads(),
            mask_token_id: tc.dfly_mask_token_id.unwrap_or(DEFAULT_DFLY2_MASK_TOKEN_ID),
            mtp_fusion: tc
                .dfly_mtp_fusion
                .clone()
                .unwrap_or_else(|| "slot0".to_string()),
            enable_hidden_correction: tc.dfly_enable_hidden_correction.unwrap_or(true),
            context_local_window: tc.dfly_context_local_window,
            final_hidden_layer_id: None,
            quant_group_size: None,
        };
        cfg.validate()?;
        cfg.validate_against_target(target)?;
        Ok(Some(cfg))
    }

    /// Validate structural invariants of [`Dfly2Config`].
    pub fn validate(&self) -> Result<(), Hy4ConfigError> {
        if self.model_type != DFLY2_MODEL_TYPE {
            return Err(Hy4ConfigError::Invalid {
                field: "dfly.model_type".to_string(),
                reason: format!("expected '{DFLY2_MODEL_TYPE}', got '{}'", self.model_type),
            });
        }
        if self.block_size < 2 {
            return Err(Hy4ConfigError::Invalid {
                field: "dfly.block_size".to_string(),
                reason: format!("must be >= 2, got {}", self.block_size),
            });
        }
        for (field, val) in [
            ("dfly.num_hidden_layers", self.num_hidden_layers),
            ("dfly.num_target_layers", self.num_target_layers),
            ("dfly.hidden_size", self.hidden_size),
            ("dfly.intermediate_size", self.intermediate_size),
            ("dfly.num_attention_heads", self.num_attention_heads),
            ("dfly.q_lora_rank", self.q_lora_rank),
            ("dfly.kv_lora_rank", self.kv_lora_rank),
            ("dfly.qk_nope_head_dim", self.qk_nope_head_dim),
            ("dfly.qk_rope_head_dim", self.qk_rope_head_dim),
            ("dfly.v_head_dim", self.v_head_dim),
            ("dfly.target_index_topk", self.target_index_topk),
        ] {
            if val == 0 {
                return Err(Hy4ConfigError::Invalid {
                    field: field.to_string(),
                    reason: "must be non-zero".to_string(),
                });
            }
        }
        if self.num_hidden_layers > MAX_DFLY_LAYERS {
            return Err(Hy4ConfigError::Invalid {
                field: "dfly.num_hidden_layers".to_string(),
                reason: format!(
                    "must be <= {MAX_DFLY_LAYERS}, got {}",
                    self.num_hidden_layers
                ),
            });
        }
        if self.mtp_fusion != "slot0" {
            return Err(Hy4ConfigError::Invalid {
                field: "dfly.mtp_fusion".to_string(),
                reason: format!(
                    "unsupported mtp_fusion '{}', expected 'slot0'",
                    self.mtp_fusion
                ),
            });
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(Hy4ConfigError::Invalid {
                field: "dfly.rms_norm_eps".to_string(),
                reason: "must be finite and > 0".to_string(),
            });
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(Hy4ConfigError::Invalid {
                field: "dfly.rope_theta".to_string(),
                reason: "must be finite and > 0".to_string(),
            });
        }
        if self.mrope_section.iter().sum::<usize>() * 2 != self.qk_rope_head_dim {
            return Err(Hy4ConfigError::Invalid {
                field: "dfly.mrope_section".to_string(),
                reason: format!(
                    "2 * sum(mrope_section) disagrees with qk_rope_head_dim {}",
                    self.qk_rope_head_dim
                ),
            });
        }
        if self.target_kv_layers.len() != self.num_hidden_layers {
            return Err(Hy4ConfigError::Invalid {
                field: "dfly.target_kv_layers".to_string(),
                reason: format!(
                    "length {} disagrees with num_hidden_layers {}",
                    self.target_kv_layers.len(),
                    self.num_hidden_layers
                ),
            });
        }
        if self.target_index_layer.len() != self.num_hidden_layers {
            return Err(Hy4ConfigError::Invalid {
                field: "dfly.target_index_layer".to_string(),
                reason: format!(
                    "length {} disagrees with num_hidden_layers {}",
                    self.target_index_layer.len(),
                    self.num_hidden_layers
                ),
            });
        }
        if self.target_layer_ids.is_empty() {
            return Err(Hy4ConfigError::Invalid {
                field: "dfly.target_layer_ids".to_string(),
                reason: "must not be empty".to_string(),
            });
        }
        for &id in &self.target_kv_layers {
            if id >= self.num_target_layers {
                return Err(Hy4ConfigError::Invalid {
                    field: "dfly.target_kv_layers".to_string(),
                    reason: format!("layer {id} >= num_target_layers {}", self.num_target_layers),
                });
            }
        }
        for &id in &self.target_index_layer {
            if id >= self.num_target_layers {
                return Err(Hy4ConfigError::Invalid {
                    field: "dfly.target_index_layer".to_string(),
                    reason: format!("layer {id} >= num_target_layers {}", self.num_target_layers),
                });
            }
        }
        for &id in &self.target_layer_ids {
            if id > self.num_target_layers {
                return Err(Hy4ConfigError::Invalid {
                    field: "dfly.target_layer_ids".to_string(),
                    reason: format!("layer {id} > num_target_layers {}", self.num_target_layers),
                });
            }
        }
        if let Some(group_size) = self.quant_group_size {
            if group_size != QUANT_GROUP {
                return Err(Hy4ConfigError::Invalid {
                    field: "dfly.quantization_config.group_size".to_string(),
                    reason: format!("expected {QUANT_GROUP}, got {group_size}"),
                });
            }
        }
        Ok(())
    }

    /// Validate that this drafter matches a loaded target [`Hy4Config`].
    pub fn validate_against_target(&self, target: &Hy4Config) -> Result<(), Hy4ConfigError> {
        if self.hidden_size != target.text.hidden_size {
            return Err(Hy4ConfigError::Invalid {
                field: "dfly.hidden_size".to_string(),
                reason: format!(
                    "{} disagrees with target hidden_size {}",
                    self.hidden_size, target.text.hidden_size
                ),
            });
        }
        if self.num_target_layers != target.text.num_hidden_layers {
            return Err(Hy4ConfigError::Invalid {
                field: "dfly.num_target_layers".to_string(),
                reason: format!(
                    "{} disagrees with target num_hidden_layers {}",
                    self.num_target_layers, target.text.num_hidden_layers
                ),
            });
        }
        if self.kv_lora_rank != target.text.kv_lora_rank
            || self.q_lora_rank != target.text.q_lora_rank
            || self.qk_nope_head_dim != target.text.qk_nope_head_dim
            || self.qk_rope_head_dim != target.text.qk_rope_head_dim
            || self.v_head_dim != target.text.v_head_dim
            || self.num_attention_heads != target.text.num_attention_heads
        {
            return Err(Hy4ConfigError::Invalid {
                field: "dfly.mla".to_string(),
                reason: "MLA head geometry disagrees with target text_config".to_string(),
            });
        }
        if let Some(vocab) = self.vocab_size {
            if vocab != target.text.vocab_size {
                return Err(Hy4ConfigError::Invalid {
                    field: "dfly.vocab_size".to_string(),
                    reason: format!(
                        "{vocab} disagrees with target vocab_size {}",
                        target.text.vocab_size
                    ),
                });
            }
        }
        if usize::try_from(self.mask_token_id)
            .ok()
            .is_none_or(|id| id >= target.text.vocab_size)
        {
            return Err(Hy4ConfigError::Invalid {
                field: "dfly.mask_token_id".to_string(),
                reason: format!(
                    "{} out of bounds for target vocab_size {}",
                    self.mask_token_id, target.text.vocab_size
                ),
            });
        }
        for &layer in &self.target_kv_layers {
            if target.text.is_swa_layer(layer) {
                return Err(Hy4ConfigError::Invalid {
                    field: "dfly.target_kv_layers".to_string(),
                    reason: format!("target layer {layer} is SWA; expected non-SWA MLA layer"),
                });
            }
        }
        Ok(())
    }
}

/// On-disk BF16 tensor slice metadata inside `engram-store.json`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct EngramTableWeight {
    pub file: String,
    pub offset: u64,
    pub dtype: String,
    pub shape: [usize; 2],
}

/// One external Engram lookup table entry in `engram-store.json`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct EngramTableEntry {
    pub layer: usize,
    pub dim: usize,
    pub weight: EngramTableWeight,
}

/// Manifest describing external NVMe-resident BF16 Engram tables (`engram-store.json`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct EngramStoreManifest {
    pub version: u32,
    pub source_root: String,
    #[serde(default)]
    pub cache_rows: usize,
    pub tables: Vec<EngramTableEntry>,
}

fn is_safe_relative_path(raw: &str) -> bool {
    if raw.is_empty() {
        return false;
    }
    let path = Path::new(raw);
    if path.is_absolute() {
        return false;
    }
    path.components()
        .all(|comp| matches!(comp, Component::Normal(_)))
}

impl EngramStoreManifest {
    /// Parse and validate `engram-store.json` from JSON text.
    pub fn from_json(json: &str) -> Result<Self, Hy4ConfigError> {
        let manifest: Self = serde_json::from_str(json).map_err(|err| Hy4ConfigError::Json {
            path: PathBuf::from("engram-store.json"),
            reason: err.to_string(),
        })?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Load and validate `engram-store.json` from disk.
    pub fn from_file(path: &Path) -> Result<Self, Hy4ConfigError> {
        let text = std::fs::read_to_string(path).map_err(|err| Hy4ConfigError::Io {
            path: path.to_path_buf(),
            reason: err.to_string(),
        })?;
        let manifest: Self = serde_json::from_str(&text).map_err(|err| Hy4ConfigError::Json {
            path: path.to_path_buf(),
            reason: err.to_string(),
        })?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Validate manifest schema, path safety, BF16 dtype, and non-zero table shapes.
    pub fn validate(&self) -> Result<(), Hy4ConfigError> {
        if self.version != 1 {
            return Err(Hy4ConfigError::Invalid {
                field: "engram_store.version".to_string(),
                reason: format!("unsupported version {}, expected 1", self.version),
            });
        }
        if !is_safe_relative_path(&self.source_root) {
            return Err(Hy4ConfigError::Invalid {
                field: "engram_store.source_root".to_string(),
                reason: format!(
                    "source_root '{}' must be a safe relative directory name",
                    self.source_root
                ),
            });
        }
        if self.tables.is_empty() {
            return Err(Hy4ConfigError::Invalid {
                field: "engram_store.tables".to_string(),
                reason: "tables list must not be empty".to_string(),
            });
        }
        let mut seen_layers = BTreeSet::new();
        for (idx, table) in self.tables.iter().enumerate() {
            if !seen_layers.insert(table.layer) {
                return Err(Hy4ConfigError::Invalid {
                    field: format!("engram_store.tables[{idx}].layer"),
                    reason: format!("duplicate engram layer {}", table.layer),
                });
            }
            if table.dim == 0 {
                return Err(Hy4ConfigError::Invalid {
                    field: format!("engram_store.tables[{idx}].dim"),
                    reason: "dim must be non-zero".to_string(),
                });
            }
            if table.weight.dtype != "BF16" {
                return Err(Hy4ConfigError::Invalid {
                    field: format!("engram_store.tables[{idx}].weight.dtype"),
                    reason: format!(
                        "unsupported dtype '{}', expected 'BF16'",
                        table.weight.dtype
                    ),
                });
            }
            if !is_safe_relative_path(&table.weight.file) {
                return Err(Hy4ConfigError::Invalid {
                    field: format!("engram_store.tables[{idx}].weight.file"),
                    reason: format!("unsafe or empty filename '{}'", table.weight.file),
                });
            }
            if table.weight.shape[0] == 0 {
                return Err(Hy4ConfigError::Invalid {
                    field: format!("engram_store.tables[{idx}].weight.shape[0]"),
                    reason: "table row count must be non-zero".to_string(),
                });
            }
            if table.weight.shape[1] != table.dim {
                return Err(Hy4ConfigError::Invalid {
                    field: format!("engram_store.tables[{idx}].weight.shape[1]"),
                    reason: format!(
                        "{} disagrees with table dim {}",
                        table.weight.shape[1], table.dim
                    ),
                });
            }
        }
        let _ = self.total_disk_bytes()?;
        Ok(())
    }

    /// Total external NVMe BF16 payload bytes across all declared tables.
    pub fn total_disk_bytes(&self) -> Result<u64, Hy4ConfigError> {
        let mut total = 0u64;
        for (idx, table) in self.tables.iter().enumerate() {
            let rows =
                u64::try_from(table.weight.shape[0]).map_err(|_| Hy4ConfigError::Invalid {
                    field: format!("engram_store.tables[{idx}].weight.shape[0]"),
                    reason: "row count overflows u64".to_string(),
                })?;
            let dim =
                u64::try_from(table.weight.shape[1]).map_err(|_| Hy4ConfigError::Invalid {
                    field: format!("engram_store.tables[{idx}].weight.shape[1]"),
                    reason: "dim overflows u64".to_string(),
                })?;
            let bytes = rows
                .checked_mul(dim)
                .and_then(|elems| elems.checked_mul(2))
                .ok_or_else(|| Hy4ConfigError::Invalid {
                    field: format!("engram_store.tables[{idx}].weight.shape"),
                    reason: "BF16 byte size overflows u64".to_string(),
                })?;
            total = total
                .checked_add(bytes)
                .ok_or_else(|| Hy4ConfigError::Invalid {
                    field: "engram_store.tables".to_string(),
                    reason: "total Engram disk bytes overflows u64".to_string(),
                })?;
        }
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    pub(crate) fn real_hy4_config_json() -> String {
        let mut swa_pattern = vec![1u8; 42];
        let mut layer_types = vec!["sliding_attention".to_string(); 42];
        for idx in [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41] {
            swa_pattern[idx] = 0;
            layer_types[idx] = "deepseek_sparse_attention".to_string();
        }
        let mut mlp_layer_types = vec!["sparse".to_string(); 42];
        mlp_layer_types[0] = "dense".to_string();

        let vision_cfg = json!({
            "model_type": "hy_v4_flash",
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "num_hidden_layers": 27,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "out_hidden_size": 3072,
            "interpolate_mode": "bilinear",
            "rope_2d_theta": 10000.0,
            "perceive_pre_norm": true,
            "perceive_post_norm": false,
            "min_image_size": 512,
            "max_image_size": 2048
        });

        let mut text_cfg = json!({
            "model_type": "hy_v4_flash",
            "architectures": ["HYV4FlashForCausalLM"],
            "hidden_size": 3072,
            "intermediate_size": 13824,
            "moe_intermediate_size": 1536,
            "routed_expert_hidden_size": 1536,
            "num_hidden_layers": 42,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "swa_num_attention_heads": 64,
            "head_dim": 64,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "qk_head_dim": 256,
            "v_head_dim": 256,
            "q_lora_rank": 1024,
            "kv_lora_rank": 512,
            "sliding_window": 512,
            "max_position_embeddings": 1048576,
            "vocab_size": 120832,
            "rms_norm_eps": 1e-5,
            "swa_pattern": swa_pattern,
            "layer_types": layer_types,
            "mlp_layer_types": mlp_layer_types,
            "rope_parameters": {
                "sliding_attention": {
                    "mrope_interleaved": true,
                    "mrope_section": [12, 10, 10],
                    "rope_theta": 10000,
                    "rope_type": "default"
                },
                "deepseek_sparse_attention": {
                    "mrope_interleaved": true,
                    "mrope_section": [12, 10, 10],
                    "rope_theta": 10000000,
                    "rope_type": "default"
                }
            }
        });
        let extra = text_cfg.as_object_mut().unwrap();
        extra.insert("use_mla".into(), json!(true));
        extra.insert("use_dsa".into(), json!(true));
        extra.insert("use_compressed_indexer".into(), json!(true));
        extra.insert("index_n_heads".into(), json!(16));
        extra.insert("index_head_dim".into(), json!(128));
        extra.insert("index_topk".into(), json!(2048));
        extra.insert("compressed_indexer_compress_ratio".into(), json!(4));
        extra.insert("gated_mla".into(), json!(true));
        extra.insert("learnable_sink".into(), json!(true));
        extra.insert("sandwich_norm".into(), json!(true));
        extra.insert("qk_norm".into(), json!(true));
        extra.insert("enable_ihc".into(), json!(true));
        extra.insert("hc_mult".into(), json!(4));
        extra.insert("engram_layer_ids".into(), json!([2, 12, 22, 32]));
        extra.insert("engram_max_ngram_size".into(), json!(3));
        extra.insert("engram_n_embed_per_ngram".into(), json!(768));
        extra.insert("engram_n_head_per_ngram".into(), json!(8));
        extra.insert("engram_pad_id".into(), json!(120002));
        extra.insert(
            "engram_storage".into(),
            json!({"manifest": "engram-store.json", "cache_rows": 0}),
        );
        extra.insert("n_routed_experts".into(), json!(512));
        extra.insert("num_experts_per_tok".into(), json!(16));
        extra.insert("n_shared_experts".into(), json!(1));
        extra.insert("swiglu_limit".into(), json!(10.0));
        extra.insert("routed_scaling_factor".into(), json!(3.998));
        extra.insert("norm_topk_prob".into(), json!(true));
        extra.insert("moe_router_use_sigmoid".into(), json!(true));
        extra.insert("moe_router_enable_expert_bias".into(), json!(true));

        json!({
            "architectures": ["HYV4FlashForConditionalGeneration"],
            "model_type": "hy_v4_flash",
            "eos_token_id": 120025,
            "image_start_token_id": 120118,
            "image_end_token_id": 120119,
            "image_token_id": 120120,
            "image_newline_token_id": 120121,
            "spatial_merge_size": 2,
            "tie_word_embeddings": false,
            "speculative_config": {
                "method": "dfly",
                "model": "dfly",
                "num_speculative_tokens": 5,
                "draft_sample_method": "probabilistic"
            },
            "dfly_num_hidden_layers": 5,
            "dfly_target_kv_layers": [25, 29, 33, 37, 41],
            "dfly_target_index_layer": [25, 29, 33, 37, 41],
            "dfly_target_index_topk": 2048,
            "dfly_mask_token_id": 120009,
            "dfly_mtp_fusion": "slot0",
            "dfly_enable_hidden_correction": true,
            "quantization": {
                "bits": 4,
                "group_size": 64,
                "mode": "affine",
                "vision_tower.layers.0.self_attn.q_proj": {
                    "bits": 8,
                    "group_size": 64,
                    "mode": "affine"
                },
                "language_model.model.layers.1.engram_layer.value_proj": {
                    "bits": 8,
                    "group_size": 64,
                    "mode": "affine"
                }
            },
            "vision_config": vision_cfg,
            "text_config": text_cfg
        })
        .to_string()
    }

    pub(crate) fn real_dfly_config_json() -> String {
        json!({
            "block_size": 6,
            "context_local_window": null,
            "enable_hidden_correction": true,
            "final_hidden_layer_id": 42,
            "hidden_size": 3072,
            "index_compress_ratio": 4,
            "index_group_topk": 512,
            "index_head_dim": 128,
            "index_num_heads": 16,
            "intermediate_size": 9216,
            "kv_lora_rank": 512,
            "mask_token_id": 120009,
            "model_type": "hy_v4_flash_dfly",
            "mrope_interleaved": true,
            "mrope_section": [12, 10, 10],
            "mtp_fusion": "slot0",
            "num_attention_heads": 32,
            "num_hidden_layers": 5,
            "num_target_layers": 42,
            "q_lora_rank": 1024,
            "qk_nope_head_dim": 192,
            "qk_rope_head_dim": 64,
            "quantization_config": {"group_size": 64},
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000000.0,
            "target_index_layer": [25, 29, 33, 37, 41],
            "target_index_topk": 2048,
            "target_kv_layers": [25, 29, 33, 37, 41],
            "target_layer_ids": [24, 28, 32, 36, 40, 42],
            "text_config": {"v_head_dim": 256, "vocab_size": 120832}
        })
        .to_string()
    }

    #[test]
    fn parses_real_hy4_config_generation_dfly_and_engram_store() {
        let cfg = Hy4Config::from_json(&real_hy4_config_json()).expect("real config parses");
        assert_eq!(cfg.text.num_hidden_layers, 42);
        assert_eq!(cfg.text.layer_num_heads(0), 32);
        assert_eq!(cfg.text.layer_num_heads(2), 64);
        assert_eq!(cfg.text.engram_num_orders(), 2);
        let vision = cfg.vision.as_ref().expect("vision config");
        assert_eq!(vision.head_dim(), 72);
        assert_eq!(vision.merged_hidden_size(), 4608);
        assert!(vision.perceive_pre_norm);

        let gen = Hy4GenerationConfig::from_json(
            r#"{"bos_token_id":120000,"do_sample":true,"eos_token_id":120025,"pad_token_id":120002,"temperature":0.9,"top_k":-1,"top_p":1,"repetition_penalty":1.05,"presence_penalty":0.4,"frequency_penalty":-0.2}"#,
        )
        .expect("real generation_config parses");
        assert_eq!(gen.bos_token_id, 120000);
        assert_eq!(gen.eos_token_id, DeclaredStops::One(120025));
        assert_eq!(gen.pad_token_id, 120002);
        assert_eq!(gen.repetition_penalty, Some(1.05));
        assert_eq!(gen.presence_penalty, Some(0.4));
        assert_eq!(gen.frequency_penalty, Some(-0.2));

        let dfly = Dfly2Config::from_json(&real_dfly_config_json()).expect("real dfly parses");
        assert_eq!(dfly.block_size, 6);
        assert_eq!(dfly.num_hidden_layers, 5);
        assert_eq!(dfly.v_head_dim, 256);
        dfly.validate_against_target(&cfg)
            .expect("dfly matches target");

        let engram_manifest = EngramStoreManifest::from_json(
            r#"{
                "version": 1,
                "source_root": "engrams",
                "cache_rows": 0,
                "tables": [
                    {"layer": 1, "dim": 96, "weight": {"file": "model-00002-of-00025.safetensors", "offset": 195, "dtype": "BF16", "shape": [164994380, 96]}},
                    {"layer": 11, "dim": 96, "weight": {"file": "model-00008-of-00025.safetensors", "offset": 196, "dtype": "BF16", "shape": [164999008, 96]}},
                    {"layer": 21, "dim": 96, "weight": {"file": "model-00014-of-00025.safetensors", "offset": 196, "dtype": "BF16", "shape": [165004086, 96]}},
                    {"layer": 31, "dim": 96, "weight": {"file": "model-00020-of-00025.safetensors", "offset": 196, "dtype": "BF16", "shape": [165008942, 96]}}
                ]
            }"#,
        )
        .expect("real engram-store parses");
        assert_eq!(engram_manifest.tables.len(), 4);
        assert_eq!(engram_manifest.total_disk_bytes().unwrap(), 126_721_231_872);
    }

    #[test]
    fn rejects_malformed_configs_and_manifests() {
        let bad_model = real_hy4_config_json().replace("\"hy_v4_flash\"", "\"qwen3_5\"");
        assert!(matches!(
            Hy4Config::from_json(&bad_model),
            Err(Hy4ConfigError::Invalid { field, .. }) if field == "model_type"
        ));

        let mut bad_swa: serde_json::Value = serde_json::from_str(&real_hy4_config_json()).unwrap();
        bad_swa["text_config"]["swa_pattern"][0] = json!(1);
        assert!(matches!(
            Hy4Config::from_json(&bad_swa.to_string()),
            Err(Hy4ConfigError::Invalid { .. })
        ));

        let mut bad_vision: serde_json::Value =
            serde_json::from_str(&real_hy4_config_json()).unwrap();
        bad_vision["vision_config"]["interpolate_mode"] = json!("bicubic");
        assert!(matches!(
            Hy4Config::from_json(&bad_vision.to_string()),
            Err(Hy4ConfigError::Invalid { field, .. }) if field == "vision_config.interpolate_mode"
        ));

        let mut bad_quant: serde_json::Value =
            serde_json::from_str(&real_hy4_config_json()).unwrap();
        bad_quant["quantization"]["bits"] = json!(3);
        assert!(matches!(
            Hy4Config::from_json(&bad_quant.to_string()),
            Err(Hy4ConfigError::Invalid { field, .. }) if field == "quantization.bits"
        ));

        assert!(Hy4GenerationConfig::from_json(
            r#"{"bos_token_id":120000,"eos_token_id":120025,"pad_token_id":120002,"top_p":1.5}"#
        )
        .is_err());

        let bad_dfly = real_dfly_config_json().replace("\"slot0\"", "\"slot1\"");
        assert!(matches!(
            Dfly2Config::from_json(&bad_dfly),
            Err(Hy4ConfigError::Invalid { field, .. }) if field == "dfly.mtp_fusion"
        ));

        let bad_engram = r#"{
            "version": 1,
            "source_root": "../escape",
            "cache_rows": 0,
            "tables": [{"layer": 1, "dim": 96, "weight": {"file": "a.safetensors", "offset": 0, "dtype": "BF16", "shape": [10, 96]}}]
        }"#;
        assert!(EngramStoreManifest::from_json(bad_engram).is_err());

        let mut bad_manifest: serde_json::Value =
            serde_json::from_str(&real_hy4_config_json()).unwrap();
        bad_manifest["text_config"]["engram_storage"] = json!({"manifest": "../escape.json"});
        assert!(matches!(
            Hy4Config::from_json(&bad_manifest.to_string()),
            Err(Hy4ConfigError::Invalid { field, .. })
                if field == "text_config.engram_storage.manifest"
        ));

        let mut bad_swa_heads: serde_json::Value =
            serde_json::from_str(&real_hy4_config_json()).unwrap();
        bad_swa_heads["text_config"]["swa_num_attention_heads"] = json!(0);
        assert!(matches!(
            Hy4Config::from_json(&bad_swa_heads.to_string()),
            Err(Hy4ConfigError::Invalid { field, .. })
                if field == "text_config.swa_num_attention_heads"
        ));

        let mut overflow_bits: serde_json::Value =
            serde_json::from_str(&real_hy4_config_json()).unwrap();
        overflow_bits["quantization"]["bits"] = json!(u64::from(u32::MAX) + 5);
        assert!(matches!(
            Hy4Config::from_json(&overflow_bits.to_string()),
            Err(Hy4ConfigError::Invalid { field, .. }) if field == "quantization.bits"
        ));

        let mut too_many_dfly: serde_json::Value =
            serde_json::from_str(&real_dfly_config_json()).unwrap();
        let over = MAX_DFLY_LAYERS + 1;
        too_many_dfly["num_hidden_layers"] = json!(over);
        too_many_dfly["target_kv_layers"] = json!(vec![0usize; over]);
        too_many_dfly["target_index_layer"] = json!(vec![0usize; over]);
        assert!(matches!(
            Dfly2Config::from_json(&too_many_dfly.to_string()),
            Err(Hy4ConfigError::Invalid { field, .. }) if field == "dfly.num_hidden_layers"
        ));
    }
}
