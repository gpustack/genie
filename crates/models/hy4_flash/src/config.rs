#![forbid(unsafe_code)]

//! Strict configuration, generation, DFly2 speculator, Vision, and Engram
//! store manifest parsers for `hy_v4_flash` (`Hy4-flash`).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Component, Path, PathBuf};

use blocks::engram::EngramModuleSpec;
use blocks::gguf::{
    DflyHeaderMetadata, GgufFile, GgufMetadataArray, GgufMetadataValue, GgufShardSet,
    MmprojHeaderMetadata,
};
use serde::{Deserialize, Deserializer};

/// Supported Hugging Face `architectures` declarations for `Hy4-flash`.
pub const ARCHITECTURES: &[&str] = &["HYV4FlashForConditionalGeneration", "HYV4FlashForCausalLM"];

/// Expected `model_type` for `Hy4-flash` checkpoints.
pub const MODEL_TYPE: &str = "hy_v4_flash";

/// Expected GGUF `general.architecture` for `Hy4.1-Flash` checkpoints.
pub const HY4_GGUF_ARCHITECTURE: &str = "hy_v4_flash";

/// Expected GGUF `general.architecture` for `DFly2.1` drafter checkpoints.
pub const HY4_DFLY_GGUF_ARCHITECTURE: &str = "hy_v4_next_dfly";

/// Expected GGUF `clip.projector_type` for `Hy4.1-Flash` `mmproj` checkpoints.
pub const HY4_MMPROJ_PROJECTOR_TYPE: &str = "hy_v4_flash";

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

/// Maximum supported `DFly2` / `DFly2.1` draft block size.
pub const MAX_DFLY2_BLOCK_SIZE: usize = 16;

/// Canonical per-head Engram row width in `Hy4.1-Flash` (`96` BF16 elements = `192` bytes).
pub const ENGRAM_ROW_DIM: usize = 96;

/// Default N-gram order ceiling for `Hy4.1-Flash` Engram (`3` = bigram + trigram).
pub const DEFAULT_ENGRAM_NGRAM_SIZE: usize = 3;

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

/// GGUF-native shared Engram table metadata parsed from `hy_v4_flash.ple.*` and
/// `hy_v4_flash.engram.*` KV entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hy4GgufEngramConfig {
    /// 0-based transformer layer indices carrying an Engram module (e.g. `[1, 11, 21, 31]`).
    pub layers_0based: Vec<usize>,
    /// Maximum N-gram size (`3` = bigram + trigram).
    pub ngram_size: usize,
    /// Hash heads per N-gram order (canonical `8` => `16` heads/module).
    pub heads_per_ngram: usize,
    /// Per-head BF16 vector width (canonical `96` => `192` bytes/row).
    pub row_dim: usize,
    /// Raw vocabulary ID used for start-of-sequence/dead-token padding.
    pub pad_token_id: i32,
    /// Compressed vocabulary lookup table (`len == vocab_size`, `< 0` marks dead tokens).
    pub token_map: Vec<i32>,
    /// Per-module rolling-XOR hash specifications targeting one shared Engram table.
    pub modules: Vec<EngramModuleSpec>,
    /// Minimum row count required in `per_layer_token_embd.weight` (`max(offset + prime)`).
    pub required_rows: u64,
    /// Optional safe single-component filename hint (`hy_v4_flash.ple.file`).
    pub default_engram_filename: Option<String>,
}

/// Top-level `Hy4-flash` checkpoint configuration (`config.json` or GGUF v3 header).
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
    pub gguf_engram: Option<Hy4GgufEngramConfig>,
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
            gguf_engram: None,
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

/// Input fusion schedule for `DFly2` / `DFly2.1` drafters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dfly2FusionMode {
    /// `schema_version = 1` (`"slot0"`): mutates slot `0` only; proposals from `1..W`.
    Slot0,
    /// `schema_version = 2` (`"fuse012"`): shared `eh_proj` gated into slots `0, 1, 2`;
    /// `sample_from_anchor = true` (`W = n_draft`, proposals from `0..W`).
    Fuse012,
}

/// Post-backbone correction head family for `DFly2` / `DFly2.1` drafters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dfly2CorrectionKind {
    None,
    /// `schema_version = 1`: `2H -> H -> H` residual added before `target.lm_head`.
    HiddenSpace,
    /// `schema_version = 2`: `2H -> H -> rank -> vocab_size` added in logit space.
    LogitSpace {
        rank: usize,
    },
}

/// Bundled `DFly2` (`hy_v4_flash_dfly`, `schema_version = 1`) and GGUF `DFly2.1`
/// (`hy_v4_next_dfly`, `schema_version = 2`) speculative drafter configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Dfly2Config {
    pub model_type: String,
    pub schema_version: u32,
    pub fusion_mode: Dfly2FusionMode,
    pub correction_kind: Dfly2CorrectionKind,
    pub has_confidence_head: bool,
    pub target_uses_final_norm_tap: bool,
    pub sample_from_anchor: bool,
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
        let correction_kind = if raw.enable_hidden_correction {
            Dfly2CorrectionKind::HiddenSpace
        } else {
            Dfly2CorrectionKind::None
        };
        let cfg = Self {
            model_type: raw.model_type,
            schema_version: 1,
            fusion_mode: Dfly2FusionMode::Slot0,
            correction_kind,
            has_confidence_head: false,
            target_uses_final_norm_tap: true,
            sample_from_anchor: false,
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

        let enable_hidden_correction = tc.dfly_enable_hidden_correction.unwrap_or(true);
        let correction_kind = if enable_hidden_correction {
            Dfly2CorrectionKind::HiddenSpace
        } else {
            Dfly2CorrectionKind::None
        };
        let cfg = Self {
            model_type: DFLY2_MODEL_TYPE.to_string(),
            schema_version: 1,
            fusion_mode: Dfly2FusionMode::Slot0,
            correction_kind,
            has_confidence_head: false,
            target_uses_final_norm_tap: true,
            sample_from_anchor: false,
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
            enable_hidden_correction,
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
        match self.schema_version {
            1 => {
                if self.model_type != DFLY2_MODEL_TYPE {
                    return Err(Hy4ConfigError::Invalid {
                        field: "dfly.model_type".to_string(),
                        reason: format!("expected '{DFLY2_MODEL_TYPE}', got '{}'", self.model_type),
                    });
                }
                if self.fusion_mode != Dfly2FusionMode::Slot0 || self.mtp_fusion != "slot0" {
                    return Err(Hy4ConfigError::Invalid {
                        field: "dfly.mtp_fusion".to_string(),
                        reason: format!(
                            "schema_version 1 requires mtp_fusion 'slot0', got '{}'",
                            self.mtp_fusion
                        ),
                    });
                }
                if self.sample_from_anchor {
                    return Err(Hy4ConfigError::Invalid {
                        field: "dfly.sample_from_anchor".to_string(),
                        reason: "schema_version 1 does not support sample_from_anchor".to_string(),
                    });
                }
                if matches!(self.correction_kind, Dfly2CorrectionKind::LogitSpace { .. }) {
                    return Err(Hy4ConfigError::Invalid {
                        field: "dfly.correction_kind".to_string(),
                        reason: "schema_version 1 does not support logit-space correction"
                            .to_string(),
                    });
                }
            }
            2 => {
                if self.model_type != HY4_DFLY_GGUF_ARCHITECTURE {
                    return Err(Hy4ConfigError::Invalid {
                        field: "dfly.model_type".to_string(),
                        reason: format!(
                            "schema_version 2 requires architecture '{HY4_DFLY_GGUF_ARCHITECTURE}', got '{}'",
                            self.model_type
                        ),
                    });
                }
                if self.fusion_mode != Dfly2FusionMode::Fuse012 || self.mtp_fusion != "fuse012" {
                    return Err(Hy4ConfigError::Invalid {
                        field: "dfly.mtp_fusion".to_string(),
                        reason: format!(
                            "schema_version 2 requires mtp_fusion 'fuse012', got '{}'",
                            self.mtp_fusion
                        ),
                    });
                }
                if !self.sample_from_anchor {
                    return Err(Hy4ConfigError::Invalid {
                        field: "dfly.sample_from_anchor".to_string(),
                        reason: "schema_version 2 requires sample_from_anchor = true".to_string(),
                    });
                }
                if !matches!(
                    self.correction_kind,
                    Dfly2CorrectionKind::LogitSpace { rank } if rank > 0
                ) {
                    return Err(Hy4ConfigError::Invalid {
                        field: "dfly.logit_correction_rank".to_string(),
                        reason: "schema_version 2 requires logit_correction_rank > 0".to_string(),
                    });
                }
                if !self.has_confidence_head {
                    return Err(Hy4ConfigError::Invalid {
                        field: "dfly.has_confidence_head".to_string(),
                        reason: "schema_version 2 requires has_confidence_head = true".to_string(),
                    });
                }
                if !self.target_uses_final_norm_tap {
                    return Err(Hy4ConfigError::Invalid {
                        field: "dfly.target_layer_ids".to_string(),
                        reason: "schema_version 2 requires target final-norm tap ([-1])"
                            .to_string(),
                    });
                }
            }
            other => {
                return Err(Hy4ConfigError::Invalid {
                    field: "dfly.schema_version".to_string(),
                    reason: format!("unsupported schema_version {other} (expected 1 or 2)"),
                });
            }
        }
        if self.block_size < 2 || self.block_size > MAX_DFLY2_BLOCK_SIZE {
            return Err(Hy4ConfigError::Invalid {
                field: "dfly.block_size".to_string(),
                reason: format!(
                    "must be in 2..={MAX_DFLY2_BLOCK_SIZE}, got {}",
                    self.block_size
                ),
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
        if self.mrope_section.contains(&0)
            || self.mrope_section.iter().sum::<usize>() * 2 != self.qk_rope_head_dim
        {
            return Err(Hy4ConfigError::Invalid {
                field: "dfly.mrope_section".to_string(),
                reason: format!(
                    "all sections must be > 0 and 2 * sum(mrope_section) must equal qk_rope_head_dim {}",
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
        if self.schema_version == 2 {
            for win in self.target_kv_layers.windows(2) {
                if win[0] >= win[1] {
                    return Err(Hy4ConfigError::Invalid {
                        field: "dfly.target_kv_layers".to_string(),
                        reason: format!(
                            "must be strictly increasing, got {:?}",
                            self.target_kv_layers
                        ),
                    });
                }
            }
            if self.target_index_layer != self.target_kv_layers {
                return Err(Hy4ConfigError::Invalid {
                    field: "dfly.target_index_layer".to_string(),
                    reason: format!(
                        "schema_version 2 requires target_index_layers {:?} == target_kv_layers {:?}",
                        self.target_index_layer, self.target_kv_layers
                    ),
                });
            }
        } else if self.target_layer_ids.is_empty() {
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
        if self.schema_version == 1 && self.num_target_layers != target.text.num_hidden_layers {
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
        if self.schema_version == 2 {
            let target_dsa_rope = target
                .text
                .rope_parameters
                .get("deepseek_sparse_attention")
                .or_else(|| target.text.rope_parameters.get("full_attention"))
                .or_else(|| target.text.rope_parameters.values().next());
            if let Some(rope) = target_dsa_rope {
                if self.mrope_section != rope.mrope_section {
                    return Err(Hy4ConfigError::Invalid {
                        field: "dfly.mrope_section".to_string(),
                        reason: format!(
                            "{:?} disagrees with target mrope_section {:?}",
                            self.mrope_section, rope.mrope_section
                        ),
                    });
                }
                if (self.rope_theta - rope.rope_theta).abs() > 1.0 {
                    return Err(Hy4ConfigError::Invalid {
                        field: "dfly.rope_theta".to_string(),
                        reason: format!(
                            "{} disagrees with target DSA rope_theta {}",
                            self.rope_theta, rope.rope_theta
                        ),
                    });
                }
            }
            if self.target_index_topk != target.text.indexer_topk() {
                return Err(Hy4ConfigError::Invalid {
                    field: "dfly.target_index_topk".to_string(),
                    reason: format!(
                        "{} disagrees with target index_topk {}",
                        self.target_index_topk,
                        target.text.indexer_topk()
                    ),
                });
            }
        }
        for &layer in &self.target_kv_layers {
            if layer >= target.text.num_hidden_layers {
                return Err(Hy4ConfigError::Invalid {
                    field: "dfly.target_kv_layers".to_string(),
                    reason: format!(
                        "target layer {layer} >= target num_hidden_layers {}",
                        target.text.num_hidden_layers
                    ),
                });
            }
            if target.text.is_swa_layer(layer)
                || target.text.layer_attention_kind(layer) != Some(Hy4LayerAttentionKind::Dsa)
            {
                return Err(Hy4ConfigError::Invalid {
                    field: "dfly.target_kv_layers".to_string(),
                    reason: format!("target layer {layer} is not a DSA layer"),
                });
            }
            if target.text.layer_num_heads(layer) != self.num_attention_heads {
                return Err(Hy4ConfigError::Invalid {
                    field: "dfly.target_kv_layers".to_string(),
                    reason: format!(
                        "target layer {layer} head count {} disagrees with dfly {}",
                        target.text.layer_num_heads(layer),
                        self.num_attention_heads
                    ),
                });
            }
        }
        for &layer in &self.target_index_layer {
            if layer >= target.text.num_hidden_layers {
                return Err(Hy4ConfigError::Invalid {
                    field: "dfly.target_index_layer".to_string(),
                    reason: format!(
                        "target layer {layer} >= target num_hidden_layers {}",
                        target.text.num_hidden_layers
                    ),
                });
            }
            if target.text.is_swa_layer(layer)
                || target.text.layer_attention_kind(layer) != Some(Hy4LayerAttentionKind::Dsa)
            {
                return Err(Hy4ConfigError::Invalid {
                    field: "dfly.target_index_layer".to_string(),
                    reason: format!("target layer {layer} is not a DSA layer"),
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

// ---------------------------------------------------------------------------
// GGUF v3 Metadata Parsers (`hy_v4_flash`, `mmproj`, `hy_v4_next_dfly`)
// ---------------------------------------------------------------------------

fn is_safe_single_filename(raw: &str) -> bool {
    if raw.is_empty() {
        return false;
    }
    let mut comps = Path::new(raw).components();
    matches!(comps.next(), Some(Component::Normal(_))) && comps.next().is_none()
}

fn gguf_req_str<'a>(file: &'a GgufFile, key: &str) -> Result<&'a str, Hy4ConfigError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Hy4ConfigError::MissingField {
            field: key.to_string(),
        })?;
    val.as_str().ok_or_else(|| Hy4ConfigError::Invalid {
        field: key.to_string(),
        reason: format!("expected String, got {:?}", val.value_type()),
    })
}

fn gguf_opt_str<'a>(file: &'a GgufFile, key: &str) -> Result<Option<&'a str>, Hy4ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    val.as_str()
        .map(Some)
        .ok_or_else(|| Hy4ConfigError::Invalid {
            field: key.to_string(),
            reason: format!("expected String, got {:?}", val.value_type()),
        })
}

fn gguf_val_to_u64(val: &GgufMetadataValue, key: &str) -> Result<u64, Hy4ConfigError> {
    let raw = match val {
        GgufMetadataValue::U8(v) => Some(u64::from(*v)),
        GgufMetadataValue::U16(v) => Some(u64::from(*v)),
        GgufMetadataValue::U32(v) => Some(u64::from(*v)),
        GgufMetadataValue::U64(v) => Some(*v),
        GgufMetadataValue::I8(v) => u64::try_from(*v).ok(),
        GgufMetadataValue::I16(v) => u64::try_from(*v).ok(),
        GgufMetadataValue::I32(v) => u64::try_from(*v).ok(),
        GgufMetadataValue::I64(v) => u64::try_from(*v).ok(),
        _ => None,
    };
    raw.ok_or_else(|| Hy4ConfigError::Invalid {
        field: key.to_string(),
        reason: format!("expected non-negative integer, got {:?}", val.value_type()),
    })
}

fn gguf_val_to_f64(val: &GgufMetadataValue, key: &str) -> Result<f64, Hy4ConfigError> {
    let raw = match val {
        GgufMetadataValue::F32(v) => Some(f64::from(*v)),
        GgufMetadataValue::F64(v) => Some(*v),
        _ => None,
    };
    raw.ok_or_else(|| Hy4ConfigError::Invalid {
        field: key.to_string(),
        reason: format!("expected float, got {:?}", val.value_type()),
    })
}

fn gguf_req_usize(file: &GgufFile, key: &str) -> Result<usize, Hy4ConfigError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Hy4ConfigError::MissingField {
            field: key.to_string(),
        })?;
    let raw = gguf_val_to_u64(val, key)?;
    usize::try_from(raw).map_err(|_| Hy4ConfigError::Invalid {
        field: key.to_string(),
        reason: format!("value {raw} exceeds usize"),
    })
}

fn gguf_opt_usize(file: &GgufFile, key: &str) -> Result<Option<usize>, Hy4ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    let raw = gguf_val_to_u64(val, key)?;
    usize::try_from(raw)
        .map(Some)
        .map_err(|_| Hy4ConfigError::Invalid {
            field: key.to_string(),
            reason: format!("value {raw} exceeds usize"),
        })
}

fn gguf_req_u32(file: &GgufFile, key: &str) -> Result<u32, Hy4ConfigError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Hy4ConfigError::MissingField {
            field: key.to_string(),
        })?;
    let raw = gguf_val_to_u64(val, key)?;
    u32::try_from(raw).map_err(|_| Hy4ConfigError::Invalid {
        field: key.to_string(),
        reason: format!("value {raw} exceeds u32"),
    })
}

fn gguf_opt_u32(file: &GgufFile, key: &str) -> Result<Option<u32>, Hy4ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    let raw = gguf_val_to_u64(val, key)?;
    u32::try_from(raw)
        .map(Some)
        .map_err(|_| Hy4ConfigError::Invalid {
            field: key.to_string(),
            reason: format!("value {raw} exceeds u32"),
        })
}

fn gguf_req_f32(file: &GgufFile, key: &str) -> Result<f32, Hy4ConfigError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Hy4ConfigError::MissingField {
            field: key.to_string(),
        })?;
    let f = gguf_val_to_f64(val, key)?;
    if !f.is_finite() {
        return Err(Hy4ConfigError::Invalid {
            field: key.to_string(),
            reason: "must be finite".to_string(),
        });
    }
    Ok(f as f32)
}

fn gguf_opt_f32(file: &GgufFile, key: &str) -> Result<Option<f32>, Hy4ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    let f = gguf_val_to_f64(val, key)?;
    if !f.is_finite() {
        return Err(Hy4ConfigError::Invalid {
            field: key.to_string(),
            reason: "must be finite".to_string(),
        });
    }
    Ok(Some(f as f32))
}

fn gguf_req_bool(file: &GgufFile, key: &str) -> Result<bool, Hy4ConfigError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Hy4ConfigError::MissingField {
            field: key.to_string(),
        })?;
    val.as_bool().ok_or_else(|| Hy4ConfigError::Invalid {
        field: key.to_string(),
        reason: format!("expected Bool, got {:?}", val.value_type()),
    })
}

fn gguf_opt_bool(file: &GgufFile, key: &str) -> Result<Option<bool>, Hy4ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    val.as_bool()
        .map(Some)
        .ok_or_else(|| Hy4ConfigError::Invalid {
            field: key.to_string(),
            reason: format!("expected Bool, got {:?}", val.value_type()),
        })
}

fn gguf_parse_usize_array(
    val: &GgufMetadataValue,
    key: &str,
) -> Result<Vec<usize>, Hy4ConfigError> {
    let arr = val.as_array().ok_or_else(|| Hy4ConfigError::Invalid {
        field: key.to_string(),
        reason: format!("expected integer array, got {:?}", val.value_type()),
    })?;
    let mut out = Vec::with_capacity(arr.len());
    match arr {
        GgufMetadataArray::U8(vs) => out.extend(vs.iter().map(|&v| usize::from(v))),
        GgufMetadataArray::U16(vs) => out.extend(vs.iter().map(|&v| usize::from(v))),
        GgufMetadataArray::U32(vs) => out.extend(vs.iter().map(|&v| v as usize)),
        GgufMetadataArray::U64(vs) => {
            for &v in vs {
                out.push(usize::try_from(v).map_err(|_| Hy4ConfigError::Invalid {
                    field: key.to_string(),
                    reason: format!("element {v} exceeds usize"),
                })?);
            }
        }
        GgufMetadataArray::I32(vs) => {
            for &v in vs {
                out.push(usize::try_from(v).map_err(|_| Hy4ConfigError::Invalid {
                    field: key.to_string(),
                    reason: format!("negative element {v}"),
                })?);
            }
        }
        GgufMetadataArray::I64(vs) => {
            for &v in vs {
                out.push(usize::try_from(v).map_err(|_| Hy4ConfigError::Invalid {
                    field: key.to_string(),
                    reason: format!("negative or oversized element {v}"),
                })?);
            }
        }
        other => {
            return Err(Hy4ConfigError::Invalid {
                field: key.to_string(),
                reason: format!("expected integer array, got {:?}", other.element_type()),
            });
        }
    }
    Ok(out)
}

fn gguf_req_usize_array(file: &GgufFile, key: &str) -> Result<Vec<usize>, Hy4ConfigError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Hy4ConfigError::MissingField {
            field: key.to_string(),
        })?;
    gguf_parse_usize_array(val, key)
}

fn gguf_req_u64_array(file: &GgufFile, key: &str) -> Result<Vec<u64>, Hy4ConfigError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Hy4ConfigError::MissingField {
            field: key.to_string(),
        })?;
    let arr = val.as_array().ok_or_else(|| Hy4ConfigError::Invalid {
        field: key.to_string(),
        reason: format!("expected integer array, got {:?}", val.value_type()),
    })?;
    let mut out = Vec::with_capacity(arr.len());
    match arr {
        GgufMetadataArray::U32(vs) => out.extend(vs.iter().map(|&v| u64::from(v))),
        GgufMetadataArray::U64(vs) => out.extend_from_slice(vs),
        GgufMetadataArray::I32(vs) => {
            for &v in vs {
                out.push(u64::try_from(v).map_err(|_| Hy4ConfigError::Invalid {
                    field: key.to_string(),
                    reason: format!("negative element {v}"),
                })?);
            }
        }
        GgufMetadataArray::I64(vs) => {
            for &v in vs {
                out.push(u64::try_from(v).map_err(|_| Hy4ConfigError::Invalid {
                    field: key.to_string(),
                    reason: format!("negative element {v}"),
                })?);
            }
        }
        other => {
            return Err(Hy4ConfigError::Invalid {
                field: key.to_string(),
                reason: format!("expected integer array, got {:?}", other.element_type()),
            });
        }
    }
    Ok(out)
}

fn gguf_req_i32_array(file: &GgufFile, key: &str) -> Result<Vec<i32>, Hy4ConfigError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Hy4ConfigError::MissingField {
            field: key.to_string(),
        })?;
    let arr = val.as_array().ok_or_else(|| Hy4ConfigError::Invalid {
        field: key.to_string(),
        reason: format!("expected i32 array, got {:?}", val.value_type()),
    })?;
    match arr {
        GgufMetadataArray::I32(vs) => Ok(vs.clone()),
        GgufMetadataArray::I64(vs) => {
            let mut out = Vec::with_capacity(vs.len());
            for &v in vs {
                out.push(i32::try_from(v).map_err(|_| Hy4ConfigError::Invalid {
                    field: key.to_string(),
                    reason: format!("element {v} out of i32 range"),
                })?);
            }
            Ok(out)
        }
        GgufMetadataArray::U32(vs) => {
            let mut out = Vec::with_capacity(vs.len());
            for &v in vs {
                out.push(i32::try_from(v).map_err(|_| Hy4ConfigError::Invalid {
                    field: key.to_string(),
                    reason: format!("element {v} out of i32 range"),
                })?);
            }
            Ok(out)
        }
        other => Err(Hy4ConfigError::Invalid {
            field: key.to_string(),
            reason: format!("expected integer array, got {:?}", other.element_type()),
        }),
    }
}

fn gguf_req_bool_vec(
    file: &GgufFile,
    key: &str,
    expected_len: usize,
) -> Result<Vec<bool>, Hy4ConfigError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Hy4ConfigError::MissingField {
            field: key.to_string(),
        })?;
    let arr = val.as_array().ok_or_else(|| Hy4ConfigError::Invalid {
        field: key.to_string(),
        reason: format!("expected bool/int array, got {:?}", val.value_type()),
    })?;
    let mut out = Vec::with_capacity(arr.len());
    match arr {
        GgufMetadataArray::Bool(vs) => out.extend_from_slice(vs),
        GgufMetadataArray::U8(vs) => {
            for &v in vs {
                match v {
                    0 => out.push(false),
                    1 => out.push(true),
                    _ => {
                        return Err(Hy4ConfigError::Invalid {
                            field: key.to_string(),
                            reason: format!("expected 0 or 1, got {v}"),
                        });
                    }
                }
            }
        }
        GgufMetadataArray::U32(vs) => {
            for &v in vs {
                match v {
                    0 => out.push(false),
                    1 => out.push(true),
                    _ => {
                        return Err(Hy4ConfigError::Invalid {
                            field: key.to_string(),
                            reason: format!("expected 0 or 1, got {v}"),
                        });
                    }
                }
            }
        }
        GgufMetadataArray::I32(vs) => {
            for &v in vs {
                match v {
                    0 => out.push(false),
                    1 => out.push(true),
                    _ => {
                        return Err(Hy4ConfigError::Invalid {
                            field: key.to_string(),
                            reason: format!("expected 0 or 1, got {v}"),
                        });
                    }
                }
            }
        }
        other => {
            return Err(Hy4ConfigError::Invalid {
                field: key.to_string(),
                reason: format!("expected bool/int array, got {:?}", other.element_type()),
            });
        }
    }
    if out.len() != expected_len {
        return Err(Hy4ConfigError::Invalid {
            field: key.to_string(),
            reason: format!("expected length {expected_len}, got {}", out.len()),
        });
    }
    Ok(out)
}

fn gguf_req_scalar_or_per_layer_usize(
    file: &GgufFile,
    key: &str,
    num_layers: usize,
) -> Result<Vec<usize>, Hy4ConfigError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Hy4ConfigError::MissingField {
            field: key.to_string(),
        })?;
    if val.as_array().is_some() {
        let arr = gguf_parse_usize_array(val, key)?;
        if arr.len() < num_layers {
            return Err(Hy4ConfigError::Invalid {
                field: key.to_string(),
                reason: format!("expected at least {num_layers} entries, got {}", arr.len()),
            });
        }
        Ok(arr[..num_layers].to_vec())
    } else {
        let v =
            usize::try_from(gguf_val_to_u64(val, key)?).map_err(|_| Hy4ConfigError::Invalid {
                field: key.to_string(),
                reason: "value exceeds usize".to_string(),
            })?;
        Ok(vec![v; num_layers])
    }
}

fn gguf_opt_swiglu_clamp(
    file: &GgufFile,
    key: &str,
    leading_dense: usize,
    num_layers: usize,
) -> Result<Option<f32>, Hy4ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    if let Some(arr) = val.as_array() {
        let floats: Vec<f32> = match arr {
            GgufMetadataArray::F32(vs) => vs.clone(),
            GgufMetadataArray::F64(vs) => vs.iter().map(|&v| v as f32).collect(),
            other => {
                return Err(Hy4ConfigError::Invalid {
                    field: key.to_string(),
                    reason: format!("expected float array, got {:?}", other.element_type()),
                });
            }
        };
        let mut active: Option<f32> = None;
        for (l, &v) in floats.iter().enumerate().take(num_layers) {
            if !v.is_finite() || v < 0.0 {
                return Err(Hy4ConfigError::Invalid {
                    field: key.to_string(),
                    reason: format!("layer {l} clamp {v} must be finite and >= 0"),
                });
            }
            if l >= leading_dense && v > 0.0 {
                if let Some(prev) = active {
                    if (prev - v).abs() > 1e-6 {
                        return Err(Hy4ConfigError::Invalid {
                            field: key.to_string(),
                            reason: format!(
                                "non-uniform MoE swiglu_clamp_exp across layers ({prev} vs {v})"
                            ),
                        });
                    }
                } else {
                    active = Some(v);
                }
            }
        }
        Ok(active)
    } else {
        let f = gguf_val_to_f64(val, key)? as f32;
        if !f.is_finite() || f < 0.0 {
            return Err(Hy4ConfigError::Invalid {
                field: key.to_string(),
                reason: format!("clamp {f} must be finite and >= 0"),
            });
        }
        Ok((f > 0.0).then_some(f))
    }
}

fn gguf_parse_mrope_sections(
    file: &GgufFile,
    key: &str,
    rope_dim: usize,
    allow_trailing_zero: bool,
) -> Result<[usize; 3], Hy4ConfigError> {
    let raw = gguf_req_i32_array(file, key)?;
    let trimmed: &[i32] = if allow_trailing_zero && raw.len() == 4 && raw[3] == 0 {
        &raw[..3]
    } else {
        &raw
    };
    if trimmed.len() != 3 {
        return Err(Hy4ConfigError::Invalid {
            field: key.to_string(),
            reason: format!("expected 3 MRoPE sections, got {raw:?}"),
        });
    }
    let mut out = [0usize; 3];
    for (i, &s) in trimmed.iter().enumerate() {
        if s <= 0 {
            return Err(Hy4ConfigError::Invalid {
                field: key.to_string(),
                reason: format!("section[{i}] must be > 0, got {s}"),
            });
        }
        out[i] = s as usize;
    }
    if 2 * out.iter().sum::<usize>() != rope_dim {
        return Err(Hy4ConfigError::Invalid {
            field: key.to_string(),
            reason: format!(
                "2 * sum({out:?}) = {} disagrees with rope.dimension_count {rope_dim}",
                2 * out.iter().sum::<usize>()
            ),
        });
    }
    Ok(out)
}

fn find_tokenizer_token_id(file: &GgufFile, piece: &str) -> Option<u32> {
    let arr = file.metadata("tokenizer.ggml.tokens")?.as_array()?;
    let GgufMetadataArray::String(tokens) = arr else {
        return None;
    };
    tokens
        .iter()
        .position(|t| t == piece)
        .and_then(|idx| u32::try_from(idx).ok())
}

impl Hy4VisionConfig {
    /// Construct and validate a [`Hy4VisionConfig`] from GGUF `mmproj` header metadata
    /// (`clip.projector_type == "hy_v4_flash"`).
    pub fn from_mmproj_metadata(
        meta: &MmprojHeaderMetadata,
        expected_out_hidden: usize,
    ) -> Result<Self, Hy4ConfigError> {
        if meta.projector_type != HY4_MMPROJ_PROJECTOR_TYPE {
            return Err(Hy4ConfigError::Invalid {
                field: "clip.projector_type".to_string(),
                reason: format!(
                    "expected '{HY4_MMPROJ_PROJECTOR_TYPE}', got '{}'",
                    meta.projector_type
                ),
            });
        }
        if !meta.has_vision_encoder {
            return Err(Hy4ConfigError::Invalid {
                field: "clip.has_vision_encoder".to_string(),
                reason: "Hy4.1-Flash mmproj requires has_vision_encoder == true".to_string(),
            });
        }
        if meta.use_silu {
            return Err(Hy4ConfigError::Invalid {
                field: "clip.use_silu".to_string(),
                reason: "Hy4.1-Flash mmproj expects GELU (use_silu == false)".to_string(),
            });
        }
        let spatial_merge_size = meta
            .spatial_merge_size
            .unwrap_or(meta.projector_scale_factor);
        if spatial_merge_size != 2 || meta.projector_scale_factor != spatial_merge_size {
            return Err(Hy4ConfigError::Invalid {
                field: "clip.vision.spatial_merge_size".to_string(),
                reason: format!(
                    "expected spatial_merge_size == 2 (scale_factor {}), got {spatial_merge_size}",
                    meta.projector_scale_factor
                ),
            });
        }
        if meta.projection_dim != expected_out_hidden {
            return Err(Hy4ConfigError::Invalid {
                field: "clip.vision.projection_dim".to_string(),
                reason: format!(
                    "{} disagrees with expected text hidden_size {expected_out_hidden}",
                    meta.projection_dim
                ),
            });
        }
        let min_pixels = meta
            .image_min_pixels
            .map_or_else(|| meta.effective_image_min_pixels(), |v| v as usize);
        let min_image_size = (min_pixels as f64).sqrt().round().max(1.0) as usize;
        let max_image_size = meta.image_size.max(min_image_size);

        let cfg = Self {
            model_type: MODEL_TYPE.to_string(),
            hidden_size: meta.embedding_length,
            intermediate_size: meta.feed_forward_length,
            num_hidden_layers: meta.block_count,
            num_attention_heads: meta.head_count,
            num_key_value_heads: Some(meta.head_count),
            num_channels: 3,
            patch_size: meta.patch_size,
            spatial_merge_size,
            out_hidden_size: meta.projection_dim,
            interpolate_mode: "bilinear".to_string(),
            rope_2d_theta: 10_000.0,
            rope_2d_percent: 1.0,
            perceive_pre_norm: true,
            perceive_post_norm: false,
            add_patchemb_bias: true,
            min_image_size,
            max_image_size,
            max_vit_seq_len: None,
            img_max_token_num: None,
            rms_norm_eps: meta.layer_norm_epsilon,
            hidden_act: "gelu".to_string(),
            projector_type: Some(meta.projector_type.clone()),
        };
        cfg.validate(expected_out_hidden)?;
        Ok(cfg)
    }

    /// Construct and validate a [`Hy4VisionConfig`] from both the raw [`GgufFile`]
    /// (also enforcing `clip.use_gelu != false`) and parsed [`MmprojHeaderMetadata`].
    pub fn from_mmproj_gguf(
        file: &GgufFile,
        meta: &MmprojHeaderMetadata,
        expected_out_hidden: usize,
    ) -> Result<Self, Hy4ConfigError> {
        if gguf_opt_bool(file, "clip.use_gelu")? == Some(false) {
            return Err(Hy4ConfigError::Invalid {
                field: "clip.use_gelu".to_string(),
                reason: "Hy4.1-Flash mmproj requires clip.use_gelu == true".to_string(),
            });
        }
        Self::from_mmproj_metadata(meta, expected_out_hidden)
    }
}

impl Hy4Config {
    /// Parse and validate a `hy_v4_flash` [`Hy4Config`] from a [`GgufShardSet`].
    pub fn from_gguf(shards: &GgufShardSet) -> Result<Self, Hy4ConfigError> {
        Self::from_gguf_file(shards.primary())
    }

    /// Parse and validate a `hy_v4_flash` [`Hy4Config`] from a single [`GgufFile`] header.
    pub fn from_gguf_file(file: &GgufFile) -> Result<Self, Hy4ConfigError> {
        let arch = gguf_req_str(file, "general.architecture")?;
        if arch != HY4_GGUF_ARCHITECTURE {
            return Err(Hy4ConfigError::Invalid {
                field: "general.architecture".to_string(),
                reason: format!("expected '{HY4_GGUF_ARCHITECTURE}', got '{arch}'"),
            });
        }
        if let Some(kind) = gguf_opt_str(file, "general.type")? {
            if kind == "mmproj" || kind == "ple" {
                return Err(Hy4ConfigError::Invalid {
                    field: "general.type".to_string(),
                    reason: format!("expected backbone model, got auxiliary GGUF type '{kind}'"),
                });
            }
        }

        let max_position_embeddings = gguf_req_usize(file, "hy_v4_flash.context_length")?;
        let hidden_size = gguf_req_usize(file, "hy_v4_flash.embedding_length")?;
        let num_hidden_layers = gguf_req_usize(file, "hy_v4_flash.block_count")?;
        if num_hidden_layers == 0 {
            return Err(Hy4ConfigError::Invalid {
                field: "hy_v4_flash.block_count".to_string(),
                reason: "must be non-zero".to_string(),
            });
        }
        let leading_dense =
            gguf_opt_usize(file, "hy_v4_flash.leading_dense_block_count")?.unwrap_or(0);
        if leading_dense > num_hidden_layers {
            return Err(Hy4ConfigError::Invalid {
                field: "hy_v4_flash.leading_dense_block_count".to_string(),
                reason: format!("{leading_dense} exceeds block_count {num_hidden_layers}"),
            });
        }

        let intermediate_size = gguf_req_usize(file, "hy_v4_flash.feed_forward_length")?;
        let moe_intermediate_arr = gguf_req_scalar_or_per_layer_usize(
            file,
            "hy_v4_flash.expert_feed_forward_length",
            num_hidden_layers,
        )?;
        let moe_intermediate_size = moe_intermediate_arr
            .iter()
            .skip(leading_dense)
            .copied()
            .find(|&v| v > 0)
            .or_else(|| moe_intermediate_arr.first().copied())
            .unwrap_or(0);
        let n_shared_experts =
            gguf_opt_usize(file, "hy_v4_flash.expert_shared_count")?.unwrap_or(0);
        if let Some(shared_ffn) =
            gguf_opt_usize(file, "hy_v4_flash.expert_shared_feed_forward_length")?
        {
            if n_shared_experts > 0 && shared_ffn != moe_intermediate_size * n_shared_experts {
                return Err(Hy4ConfigError::Invalid {
                    field: "hy_v4_flash.expert_shared_feed_forward_length".to_string(),
                    reason: format!(
                        "{shared_ffn} disagrees with expert_feed_forward_length ({moe_intermediate_size}) * expert_shared_count ({n_shared_experts})"
                    ),
                });
            }
        }
        let routed_expert_hidden_size =
            gguf_opt_usize(file, "hy_v4_flash.expert_latent_length")?.filter(|&v| v > 0);
        let n_routed_experts = gguf_req_usize(file, "hy_v4_flash.expert_count")?;
        let num_experts_per_tok = gguf_req_usize(file, "hy_v4_flash.expert_used_count")?;
        let gating_func = gguf_opt_u32(file, "hy_v4_flash.expert_gating_func")?.unwrap_or(2);
        if gating_func != 2 {
            return Err(Hy4ConfigError::Invalid {
                field: "hy_v4_flash.expert_gating_func".to_string(),
                reason: format!("expected 2 (sigmoid), got {gating_func}"),
            });
        }
        let norm_topk_prob =
            gguf_opt_bool(file, "hy_v4_flash.expert_weights_norm")?.unwrap_or(true);
        let routed_scaling_factor =
            gguf_opt_f32(file, "hy_v4_flash.expert_weights_scale")?.unwrap_or(1.0);
        let swiglu_limit = gguf_opt_swiglu_clamp(
            file,
            "hy_v4_flash.swiglu_clamp_exp",
            leading_dense,
            num_hidden_layers,
        )?;

        let swa_bools = gguf_req_bool_vec(
            file,
            "hy_v4_flash.attention.sliding_window_pattern",
            num_hidden_layers,
        )?;
        let swa_pattern: Vec<u8> = swa_bools.iter().map(|&b| u8::from(b)).collect();
        let has_dsa_layers = swa_bools.iter().any(|&b| !b);

        if file
            .metadata("hy_v4_flash.attention.indexer.types")
            .is_some()
        {
            let idx_types = gguf_req_bool_vec(
                file,
                "hy_v4_flash.attention.indexer.types",
                num_hidden_layers,
            )?;
            for (l, (&is_swa, &has_idx)) in swa_bools.iter().zip(idx_types.iter()).enumerate() {
                if is_swa && has_idx {
                    return Err(Hy4ConfigError::Invalid {
                        field: "hy_v4_flash.attention.indexer.types".to_string(),
                        reason: format!("layer {l} is SWA and cannot own a DSA indexer"),
                    });
                }
            }
        }

        let head_counts = gguf_req_scalar_or_per_layer_usize(
            file,
            "hy_v4_flash.attention.head_count",
            num_hidden_layers,
        )?;
        let head_counts_kv = gguf_req_scalar_or_per_layer_usize(
            file,
            "hy_v4_flash.attention.head_count_kv",
            num_hidden_layers,
        )?;
        if let Some((l, &kv_h)) = head_counts_kv.iter().enumerate().find(|(_, &h)| h != 1) {
            return Err(Hy4ConfigError::Invalid {
                field: "hy_v4_flash.attention.head_count_kv".to_string(),
                reason: format!("layer {l} expected MLA head_count_kv == 1, got {kv_h}"),
            });
        }

        let mut dsa_heads: Option<usize> = None;
        let mut swa_heads: Option<usize> = None;
        for (l, (&hc, &is_swa)) in head_counts.iter().zip(swa_bools.iter()).enumerate() {
            if hc == 0 {
                return Err(Hy4ConfigError::Invalid {
                    field: "hy_v4_flash.attention.head_count".to_string(),
                    reason: format!("layer {l} head_count must be > 0"),
                });
            }
            if is_swa {
                if let Some(prev) = swa_heads {
                    if prev != hc {
                        return Err(Hy4ConfigError::Invalid {
                            field: "hy_v4_flash.attention.head_count".to_string(),
                            reason: format!(
                                "SWA layer {l} head_count {hc} disagrees with earlier SWA head_count {prev}"
                            ),
                        });
                    }
                } else {
                    swa_heads = Some(hc);
                }
            } else if let Some(prev) = dsa_heads {
                if prev != hc {
                    return Err(Hy4ConfigError::Invalid {
                        field: "hy_v4_flash.attention.head_count".to_string(),
                        reason: format!(
                            "DSA layer {l} head_count {hc} disagrees with earlier DSA head_count {prev}"
                        ),
                    });
                }
            } else {
                dsa_heads = Some(hc);
            }
        }
        let num_attention_heads = dsa_heads.or(swa_heads).unwrap_or(0);

        let qk_rope_head_dim = gguf_req_usize(file, "hy_v4_flash.rope.dimension_count")?;
        let key_length_mla = gguf_req_usize(file, "hy_v4_flash.attention.key_length_mla")?;
        if key_length_mla <= qk_rope_head_dim {
            return Err(Hy4ConfigError::Invalid {
                field: "hy_v4_flash.attention.key_length_mla".to_string(),
                reason: format!(
                    "{key_length_mla} must be > rope.dimension_count ({qk_rope_head_dim})"
                ),
            });
        }
        let qk_nope_head_dim = key_length_mla - qk_rope_head_dim;
        let v_head_dim = gguf_req_usize(file, "hy_v4_flash.attention.value_length_mla")?;
        let q_lora_rank = gguf_req_usize(file, "hy_v4_flash.attention.q_lora_rank")?;
        let kv_lora_rank = gguf_req_usize(file, "hy_v4_flash.attention.kv_lora_rank")?;
        let rms_norm_eps = gguf_req_f32(file, "hy_v4_flash.attention.layer_norm_rms_epsilon")?;
        let sliding_window = gguf_req_usize(file, "hy_v4_flash.attention.sliding_window")?;

        let index_head_dim = gguf_opt_usize(file, "hy_v4_flash.attention.indexer.key_length")?.or(
            gguf_opt_usize(file, "hy_v4_flash.attention.indexer.head_size")?,
        );
        let index_n_heads = gguf_opt_usize(file, "hy_v4_flash.attention.indexer.head_count")?.or(
            gguf_opt_usize(file, "hy_v4_flash.attention.indexer.n_head")?,
        );
        let index_topk = gguf_opt_usize(file, "hy_v4_flash.attention.indexer.top_k")?;
        let index_kpool = gguf_opt_usize(file, "hy_v4_flash.attention.indexer.kpool")?;
        if has_dsa_layers {
            let hd = index_head_dim.ok_or_else(|| Hy4ConfigError::MissingField {
                field: "hy_v4_flash.attention.indexer.key_length".to_string(),
            })?;
            let nh = index_n_heads.ok_or_else(|| Hy4ConfigError::MissingField {
                field: "hy_v4_flash.attention.indexer.head_count".to_string(),
            })?;
            let topk = index_topk.ok_or_else(|| Hy4ConfigError::MissingField {
                field: "hy_v4_flash.attention.indexer.top_k".to_string(),
            })?;
            let kpool = index_kpool.ok_or_else(|| Hy4ConfigError::MissingField {
                field: "hy_v4_flash.attention.indexer.kpool".to_string(),
            })?;
            if hd <= qk_rope_head_dim || nh == 0 || kpool < 2 || !topk.is_multiple_of(kpool) {
                return Err(Hy4ConfigError::Invalid {
                    field: "hy_v4_flash.attention.indexer".to_string(),
                    reason: format!(
                        "invalid DSA indexer geometry (head_size={hd}, n_head={nh}, top_k={topk}, kpool={kpool}, rope_dim={qk_rope_head_dim})"
                    ),
                });
            }
            if let Some(select_tail) =
                gguf_opt_bool(file, "hy_v4_flash.attention.indexer.kpool_select_tail")?
            {
                if !select_tail {
                    return Err(Hy4ConfigError::Invalid {
                        field: "hy_v4_flash.attention.indexer.kpool_select_tail".to_string(),
                        reason: "Hy4.1-Flash DSA indexer requires kpool_select_tail == true"
                            .to_string(),
                    });
                }
            }
        }

        let mrope_section = if file
            .metadata("hy_v4_flash.rope.dimension_sections")
            .is_some()
        {
            gguf_parse_mrope_sections(
                file,
                "hy_v4_flash.rope.dimension_sections",
                qk_rope_head_dim,
                true,
            )?
        } else {
            let half = qk_rope_head_dim / 2;
            let s0 = half / 3 + (half % 3);
            let s1 = half / 3;
            let s2 = half / 3;
            [s0, s1, s2]
        };
        let freq_base = gguf_req_f32(file, "hy_v4_flash.rope.freq_base")?;
        let freq_base_swa =
            gguf_opt_f32(file, "hy_v4_flash.rope.freq_base_swa")?.unwrap_or(freq_base);

        let mut rope_parameters = BTreeMap::new();
        rope_parameters.insert(
            "deepseek_sparse_attention".to_string(),
            Hy4RopeParams {
                rope_type: "default".to_string(),
                rope_theta: f64::from(freq_base),
                mrope_interleaved: true,
                mrope_section,
            },
        );
        rope_parameters.insert(
            "sliding_attention".to_string(),
            Hy4RopeParams {
                rope_type: "default".to_string(),
                rope_theta: f64::from(freq_base_swa),
                mrope_interleaved: true,
                mrope_section,
            },
        );

        let hc_mult = gguf_opt_usize(file, "hy_v4_flash.hyper_connection.count")?
            .or(gguf_opt_usize(
                file,
                "hy_v4_flash.hyper_connection.n_streams",
            )?)
            .ok_or_else(|| Hy4ConfigError::MissingField {
                field: "hy_v4_flash.hyper_connection.count".to_string(),
            })?;
        let hc_eps = gguf_opt_f32(file, "hy_v4_flash.hyper_connection.epsilon")?
            .or(gguf_opt_f32(file, "hy_v4_flash.hyper_connection.eps")?)
            .unwrap_or(1e-20);
        let hc_magnitude =
            gguf_opt_f32(file, "hy_v4_flash.hyper_connection.magnitude")?.unwrap_or(2.0);

        let token_count_opt = file
            .metadata("tokenizer.ggml.tokens")
            .and_then(GgufMetadataValue::as_array)
            .map(GgufMetadataArray::len);
        let vocab_size = match (
            gguf_opt_usize(file, "hy_v4_flash.vocab_size")?,
            token_count_opt,
        ) {
            (Some(v), Some(t)) if v != t => {
                return Err(Hy4ConfigError::Invalid {
                    field: "hy_v4_flash.vocab_size".to_string(),
                    reason: format!("{v} disagrees with tokenizer.ggml.tokens length {t}"),
                });
            }
            (Some(v), _) | (None, Some(v)) => v,
            (None, None) => {
                return Err(Hy4ConfigError::MissingField {
                    field: "hy_v4_flash.vocab_size".to_string(),
                });
            }
        };

        // Optional shared-table GGUF Engram metadata (`hy_v4_flash.ple.*` + `hy_v4_flash.engram.*`).
        let gguf_engram = if let Some(raw_layers) = file.metadata("hy_v4_flash.ple.layers") {
            let layers_0based = gguf_parse_usize_array(raw_layers, "hy_v4_flash.ple.layers")?;
            if layers_0based.is_empty() {
                None
            } else {
                for (i, &l) in layers_0based.iter().enumerate() {
                    if l >= num_hidden_layers {
                        return Err(Hy4ConfigError::Invalid {
                            field: "hy_v4_flash.ple.layers".to_string(),
                            reason: format!(
                                "0-based Engram layer {l} >= block_count {num_hidden_layers}"
                            ),
                        });
                    }
                    if i > 0 && layers_0based[i - 1] >= l {
                        return Err(Hy4ConfigError::Invalid {
                            field: "hy_v4_flash.ple.layers".to_string(),
                            reason: format!(
                                "Engram layers must be strictly ascending, got {layers_0based:?}"
                            ),
                        });
                    }
                }
                let ngram_size = gguf_req_usize(file, "hy_v4_flash.ple.ngram_size")?;
                if ngram_size != DEFAULT_ENGRAM_NGRAM_SIZE {
                    return Err(Hy4ConfigError::Invalid {
                        field: "hy_v4_flash.ple.ngram_size".to_string(),
                        reason: format!(
                            "expected ngram_size == {DEFAULT_ENGRAM_NGRAM_SIZE}, got {ngram_size}"
                        ),
                    });
                }
                let heads_per_ngram = gguf_req_usize(file, "hy_v4_flash.ple.heads_per_ngram")?;
                if heads_per_ngram == 0 {
                    return Err(Hy4ConfigError::Invalid {
                        field: "hy_v4_flash.ple.heads_per_ngram".to_string(),
                        reason: "must be non-zero".to_string(),
                    });
                }
                let row_dim = gguf_req_usize(file, "hy_v4_flash.embedding_length_per_layer_input")?;
                if row_dim != ENGRAM_ROW_DIM {
                    return Err(Hy4ConfigError::Invalid {
                        field: "hy_v4_flash.embedding_length_per_layer_input".to_string(),
                        reason: format!("expected row_dim == {ENGRAM_ROW_DIM}, got {row_dim}"),
                    });
                }
                let n_e = layers_0based.len();
                let heads_per_module = heads_per_ngram * 2;
                let multipliers = gguf_req_u64_array(file, "hy_v4_flash.ple.layer_multipliers")?;
                if multipliers.len() != n_e * ngram_size {
                    return Err(Hy4ConfigError::Invalid {
                        field: "hy_v4_flash.ple.layer_multipliers".to_string(),
                        reason: format!(
                            "expected {} entries ({n_e} * {ngram_size}), got {}",
                            n_e * ngram_size,
                            multipliers.len()
                        ),
                    });
                }
                if let Some((idx, &m)) = multipliers.iter().enumerate().find(|(_, &m)| (m & 1) == 0)
                {
                    return Err(Hy4ConfigError::Invalid {
                        field: "hy_v4_flash.ple.layer_multipliers".to_string(),
                        reason: format!("multiplier[{idx}] = {m} must be odd"),
                    });
                }
                let head_vocab_sizes =
                    gguf_req_u64_array(file, "hy_v4_flash.ple.head_vocab_sizes")?;
                if head_vocab_sizes.len() != n_e * heads_per_module {
                    return Err(Hy4ConfigError::Invalid {
                        field: "hy_v4_flash.ple.head_vocab_sizes".to_string(),
                        reason: format!(
                            "expected {} entries, got {}",
                            n_e * heads_per_module,
                            head_vocab_sizes.len()
                        ),
                    });
                }
                let head_offsets = gguf_req_u64_array(file, "hy_v4_flash.ple.head_offsets")?;
                if head_offsets.len() != n_e * heads_per_module {
                    return Err(Hy4ConfigError::Invalid {
                        field: "hy_v4_flash.ple.head_offsets".to_string(),
                        reason: format!(
                            "expected {} entries, got {}",
                            n_e * heads_per_module,
                            head_offsets.len()
                        ),
                    });
                }

                let pad_raw = gguf_req_u32(file, "hy_v4_flash.engram.pad_token_id")?;
                let pad_token_id = i32::try_from(pad_raw).map_err(|_| Hy4ConfigError::Invalid {
                    field: "hy_v4_flash.engram.pad_token_id".to_string(),
                    reason: format!("pad_token_id {pad_raw} exceeds i32"),
                })?;
                let token_map = gguf_req_i32_array(file, "hy_v4_flash.engram.token_map")?;
                if token_map.len() != vocab_size {
                    return Err(Hy4ConfigError::Invalid {
                        field: "hy_v4_flash.engram.token_map".to_string(),
                        reason: format!(
                            "length {} disagrees with vocab_size {vocab_size}",
                            token_map.len()
                        ),
                    });
                }
                let pad_entry = token_map.get(pad_raw as usize).copied().ok_or_else(|| {
                    Hy4ConfigError::Invalid {
                        field: "hy_v4_flash.engram.pad_token_id".to_string(),
                        reason: format!("pad_token_id {pad_raw} >= vocab_size {vocab_size}"),
                    }
                })?;
                if pad_entry < 0 {
                    return Err(Hy4ConfigError::Invalid {
                        field: "hy_v4_flash.engram.token_map".to_string(),
                        reason: format!(
                            "token_map[pad_token_id={pad_raw}] = {pad_entry} must be >= 0"
                        ),
                    });
                }

                let mut modules = Vec::with_capacity(n_e);
                let mut required_rows = 0u64;
                for e in 0..n_e {
                    let m_base = e * ngram_size;
                    let h_base = e * heads_per_module;
                    let primes = head_vocab_sizes[h_base..h_base + heads_per_module].to_vec();
                    let offsets = head_offsets[h_base..h_base + heads_per_module].to_vec();
                    for (c, (&p, &off)) in primes.iter().zip(offsets.iter()).enumerate() {
                        if p == 0 {
                            return Err(Hy4ConfigError::Invalid {
                                field: "hy_v4_flash.ple.head_vocab_sizes".to_string(),
                                reason: format!("module {e} head {c} prime must be > 0"),
                            });
                        }
                        let end = off.checked_add(p).ok_or_else(|| Hy4ConfigError::Invalid {
                            field: "hy_v4_flash.ple.head_offsets".to_string(),
                            reason: format!("module {e} head {c} offset + prime overflows u64"),
                        })?;
                        required_rows = required_rows.max(end);
                    }
                    let spec = EngramModuleSpec {
                        multipliers: [
                            multipliers[m_base],
                            multipliers[m_base + 1],
                            multipliers[m_base + 2],
                        ],
                        head_primes: primes,
                        head_offsets: offsets,
                    };
                    spec.validate(heads_per_module)
                        .map_err(|err| Hy4ConfigError::Invalid {
                            field: "hy_v4_flash.ple".to_string(),
                            reason: err.to_string(),
                        })?;
                    modules.push(spec);
                }

                let default_engram_filename = if let Some(raw_file) =
                    gguf_opt_str(file, "hy_v4_flash.ple.file")?
                {
                    if raw_file.is_empty() {
                        None
                    } else if is_safe_single_filename(raw_file) {
                        Some(raw_file.to_string())
                    } else {
                        return Err(Hy4ConfigError::Invalid {
                                field: "hy_v4_flash.ple.file".to_string(),
                                reason: format!(
                                    "unsafe ple.file '{raw_file}' (must be a single filename component)"
                                ),
                            });
                    }
                } else {
                    None
                };

                Some(Hy4GgufEngramConfig {
                    layers_0based,
                    ngram_size,
                    heads_per_ngram,
                    row_dim,
                    pad_token_id,
                    token_map,
                    modules,
                    required_rows,
                    default_engram_filename,
                })
            }
        } else {
            None
        };

        let layer_types: Vec<String> = swa_bools
            .iter()
            .map(|&is_swa| {
                if is_swa {
                    "sliding_attention".to_string()
                } else {
                    "deepseek_sparse_attention".to_string()
                }
            })
            .collect();
        let mlp_layer_types: Vec<String> = (0..num_hidden_layers)
            .map(|l| {
                if l < leading_dense {
                    "dense".to_string()
                } else {
                    "sparse".to_string()
                }
            })
            .collect();

        let bos_token_id = gguf_opt_u32(file, "tokenizer.ggml.bos_token_id")?;
        let pad_token_id = gguf_opt_u32(file, "tokenizer.ggml.padding_token_id")?;
        let mut eos_ids = BTreeSet::new();
        if let Some(eos_val) = file.metadata("tokenizer.ggml.eos_token_id") {
            if eos_val.as_array().is_some() {
                for id in gguf_parse_usize_array(eos_val, "tokenizer.ggml.eos_token_id")? {
                    let u = u32::try_from(id).map_err(|_| Hy4ConfigError::Invalid {
                        field: "tokenizer.ggml.eos_token_id".to_string(),
                        reason: format!("contains out-of-range id {id}"),
                    })?;
                    eos_ids.insert(u);
                }
            } else {
                let u = gguf_val_to_u64(eos_val, "tokenizer.ggml.eos_token_id")?;
                let v = u32::try_from(u).map_err(|_| Hy4ConfigError::Invalid {
                    field: "tokenizer.ggml.eos_token_id".to_string(),
                    reason: format!("value {u} exceeds u32::MAX"),
                })?;
                eos_ids.insert(v);
            }
        }
        if let Some(user_stop) = find_tokenizer_token_id(file, "<｜hy_User｜>") {
            eos_ids.insert(user_stop);
        }
        let eos_token_id = if eos_ids.is_empty() {
            None
        } else if eos_ids.len() == 1 {
            Some(DeclaredStops::One(*eos_ids.iter().next().expect("len 1")))
        } else {
            Some(DeclaredStops::Many(eos_ids.into_iter().collect()))
        };

        let image_start_token_id = find_tokenizer_token_id(file, "<｜hy_image▁start:opensource｜>")
            .or_else(|| find_tokenizer_token_id(file, "<｜hy_place▁holder▁no▁100｜>"))
            .or_else(|| {
                (vocab_size > 120_121).then_some(crate::vision::DEFAULT_IMAGE_START_TOKEN_ID)
            });
        let image_token_id = find_tokenizer_token_id(file, "<｜hy_image▁pad:opensource｜>")
            .or_else(|| find_tokenizer_token_id(file, "<｜hy_place▁holder▁no▁102｜>"))
            .or_else(|| (vocab_size > 120_121).then_some(crate::vision::DEFAULT_IMAGE_TOKEN_ID));
        let image_end_token_id = find_tokenizer_token_id(file, "<｜hy_image▁end:opensource｜>")
            .or_else(|| find_tokenizer_token_id(file, "<｜hy_place▁holder▁no▁101｜>"))
            .or_else(|| {
                (vocab_size > 120_121).then_some(crate::vision::DEFAULT_IMAGE_END_TOKEN_ID)
            });
        let image_newline_token_id =
            find_tokenizer_token_id(file, "<｜hy_image▁newline:opensource｜>").or_else(|| {
                (vocab_size > 120_121).then_some(crate::vision::DEFAULT_IMAGE_NEWLINE_TOKEN_ID)
            });

        let text = Hy4TextConfig {
            model_type: MODEL_TYPE.to_string(),
            architectures: vec!["HYV4FlashForConditionalGeneration".to_string()],
            hidden_size,
            intermediate_size,
            moe_intermediate_size,
            routed_expert_hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads: num_attention_heads,
            swa_num_attention_heads: swa_heads,
            head_dim: v_head_dim,
            qk_nope_head_dim,
            qk_rope_head_dim,
            qk_head_dim: Some(key_length_mla),
            v_head_dim,
            q_lora_rank,
            kv_lora_rank,
            sliding_window,
            max_position_embeddings,
            vocab_size,
            rms_norm_eps,
            swa_pattern,
            layer_types,
            mlp_layer_types,
            first_k_dense_replace: Some(leading_dense),
            rope_parameters,
            use_mla: true,
            use_dsa: has_dsa_layers,
            gated_mla: true,
            learnable_sink: true,
            sandwich_norm: true,
            qk_norm: true,
            use_compressed_indexer: has_dsa_layers,
            index_n_heads,
            compressed_indexer_num_attention_heads: index_n_heads,
            index_head_dim,
            compressed_indexer_head_dim: index_head_dim,
            index_topk,
            compressed_indexer_candidate_topk: index_topk,
            compressed_indexer_compress_ratio: index_kpool,
            compressed_indexer_group_topk: index_topk
                .zip(index_kpool)
                .map(|(tk, kp)| tk / kp.max(1)),
            enable_ihc: hc_mult > 1,
            hc_mult,
            hc_eps,
            hc_magnitude,
            engram_layer_ids: gguf_engram
                .as_ref()
                .map_or_else(Vec::new, |e| e.layers_0based.clone()),
            engram_max_ngram_size: gguf_engram.as_ref().map(|e| e.ngram_size),
            engram_n_embed_per_ngram: gguf_engram.as_ref().map(|e| e.heads_per_ngram * e.row_dim),
            engram_n_head_per_ngram: gguf_engram.as_ref().map(|e| e.heads_per_ngram),
            engram_pad_id: gguf_engram.as_ref().map(|e| e.pad_token_id as u32),
            engram_seed: None,
            engram_embed_random_seed: None,
            engram_vocab_size: Vec::new(),
            engram_layer_head_vocab_sizes: BTreeMap::new(),
            engram_storage: None,
            n_routed_experts,
            num_experts_per_tok,
            n_shared_experts,
            swiglu_limit,
            routed_scaling_factor,
            norm_topk_prob,
            moe_router_use_sigmoid: true,
            moe_router_enable_expert_bias: true,
            n_group: None,
            topk_group: None,
            bos_token_id,
            eos_token_id: eos_token_id.clone(),
            pad_token_id,
            tie_word_embeddings: false,
            speculative_config: None,
            dfly_block_size: None,
            dfly_num_hidden_layers: None,
            dfly_target_kv_layers: None,
            dfly_target_index_layer: None,
            dfly_target_index_topk: None,
            dfly_mask_token_id: None,
            dfly_mtp_fusion: None,
            dfly_enable_hidden_correction: None,
            dfly_context_local_window: None,
        };
        text.validate()?;

        Ok(Self {
            architectures: vec!["HYV4FlashForConditionalGeneration".to_string()],
            model_type: MODEL_TYPE.to_string(),
            text,
            vision: None,
            quantization: None,
            speculative_config: None,
            dfly_num_hidden_layers: None,
            dfly_target_kv_layers: None,
            dfly_target_index_layer: None,
            dfly_target_index_topk: None,
            dfly_mask_token_id: None,
            dfly_mtp_fusion: None,
            dfly_enable_hidden_correction: None,
            dfly_context_local_window: None,
            image_start_token_id,
            image_token_id,
            image_end_token_id,
            image_newline_token_id,
            video_start_token_id: None,
            video_token_id: None,
            video_end_token_id: None,
            spatial_merge_size: Some(2),
            eos_token_id,
            tie_word_embeddings: false,
            gguf_engram,
        })
    }
}

impl Dfly2Config {
    /// Parse and validate a `DFly2.1` (`hy_v4_next_dfly`, `schema_version = 2`) GGUF v3
    /// header, enforcing all 12 fail-closed contract rules from T2.
    pub fn from_gguf(file: &GgufFile) -> Result<Self, Hy4ConfigError> {
        // Rule 1: architecture & general.type
        let arch = gguf_req_str(file, "general.architecture")?;
        if arch != HY4_DFLY_GGUF_ARCHITECTURE {
            return Err(Hy4ConfigError::Invalid {
                field: "general.architecture".to_string(),
                reason: format!("expected '{HY4_DFLY_GGUF_ARCHITECTURE}', got '{arch}'"),
            });
        }
        if gguf_opt_str(file, "general.type")? == Some("mmproj") {
            return Err(Hy4ConfigError::Invalid {
                field: "general.type".to_string(),
                reason: "DFly2.1 GGUF cannot have general.type == 'mmproj'".to_string(),
            });
        }

        // Rules 2 & 3: schema_version == 2 and mtp_fusion == "fuse012" (reject cross-wiring)
        let schema_version = gguf_req_u32(file, "hy_v4_next_dfly.schema_version")?;
        if schema_version != 2 {
            return Err(Hy4ConfigError::Invalid {
                field: "hy_v4_next_dfly.schema_version".to_string(),
                reason: format!("unsupported DFly2.1 schema_version {schema_version} (expected 2)"),
            });
        }
        let mtp_fusion = gguf_req_str(file, "hy_v4_next_dfly.mtp_fusion")?.to_string();
        if mtp_fusion != "fuse012" {
            return Err(Hy4ConfigError::Invalid {
                field: "hy_v4_next_dfly.mtp_fusion".to_string(),
                reason: format!(
                    "schema_version 2 requires mtp_fusion == 'fuse012', got '{mtp_fusion}'"
                ),
            });
        }

        // Rules 4, 5, 6: rope_layout, has_confidence_head, causal, head_count_kv
        let rope_layout = gguf_req_str(file, "hy_v4_next_dfly.rope_layout")?;
        if rope_layout != "norm_adjacent" {
            return Err(Hy4ConfigError::Invalid {
                field: "hy_v4_next_dfly.rope_layout".to_string(),
                reason: format!("expected 'norm_adjacent', got '{rope_layout}'"),
            });
        }
        let has_confidence_head = gguf_req_bool(file, "hy_v4_next_dfly.has_confidence_head")?;
        if !has_confidence_head {
            return Err(Hy4ConfigError::Invalid {
                field: "hy_v4_next_dfly.has_confidence_head".to_string(),
                reason: "DFly2.1 schema_version 2 requires has_confidence_head == true".to_string(),
            });
        }
        let causal = gguf_req_bool(file, "hy_v4_next_dfly.attention.causal")?;
        if !causal {
            return Err(Hy4ConfigError::Invalid {
                field: "hy_v4_next_dfly.attention.causal".to_string(),
                reason: "DFly2.1 requires attention.causal == true".to_string(),
            });
        }
        let head_count_kv = gguf_req_usize(file, "hy_v4_next_dfly.attention.head_count_kv")?;
        if head_count_kv != 1 {
            return Err(Hy4ConfigError::Invalid {
                field: "hy_v4_next_dfly.attention.head_count_kv".to_string(),
                reason: format!("expected MLA head_count_kv == 1, got {head_count_kv}"),
            });
        }

        // Rule 7: block_size, block_count, logit_correction_rank
        let block_size = gguf_req_usize(file, "hy_v4_next_dfly.block_size")?;
        if !(2..=MAX_DFLY2_BLOCK_SIZE).contains(&block_size) {
            return Err(Hy4ConfigError::Invalid {
                field: "hy_v4_next_dfly.block_size".to_string(),
                reason: format!("must be in 2..={MAX_DFLY2_BLOCK_SIZE}, got {block_size}"),
            });
        }
        let num_hidden_layers = gguf_req_usize(file, "hy_v4_next_dfly.block_count")?;
        let logit_correction_rank = gguf_req_usize(file, "hy_v4_next_dfly.logit_correction_rank")?;
        if logit_correction_rank == 0 {
            return Err(Hy4ConfigError::Invalid {
                field: "hy_v4_next_dfly.logit_correction_rank".to_string(),
                reason: "must be > 0 for schema_version 2".to_string(),
            });
        }

        let context_length = gguf_req_usize(file, "hy_v4_next_dfly.context_length")?;
        if context_length < block_size {
            return Err(Hy4ConfigError::Invalid {
                field: "hy_v4_next_dfly.context_length".to_string(),
                reason: format!("{context_length} < block_size {block_size}"),
            });
        }
        let hidden_size = gguf_req_usize(file, "hy_v4_next_dfly.embedding_length")?;
        let intermediate_size = gguf_req_usize(file, "hy_v4_next_dfly.feed_forward_length")?;
        let num_attention_heads = gguf_req_usize(file, "hy_v4_next_dfly.attention.head_count")?;
        let q_lora_rank = gguf_req_usize(file, "hy_v4_next_dfly.attention.q_lora_rank")?;
        let kv_lora_rank = gguf_req_usize(file, "hy_v4_next_dfly.attention.kv_lora_rank")?;
        let qk_rope_head_dim = gguf_req_usize(file, "hy_v4_next_dfly.rope.dimension_count")?;
        let key_length_mla = gguf_req_usize(file, "hy_v4_next_dfly.attention.key_length_mla")?;
        let v_head_dim = gguf_req_usize(file, "hy_v4_next_dfly.attention.value_length_mla")?;

        // Rule 8: key_length, value_length, key_length_mla, even rope dim
        if qk_rope_head_dim == 0 || !qk_rope_head_dim.is_multiple_of(2) {
            return Err(Hy4ConfigError::Invalid {
                field: "hy_v4_next_dfly.rope.dimension_count".to_string(),
                reason: format!("must be even and > 0, got {qk_rope_head_dim}"),
            });
        }
        if key_length_mla <= qk_rope_head_dim {
            return Err(Hy4ConfigError::Invalid {
                field: "hy_v4_next_dfly.attention.key_length_mla".to_string(),
                reason: format!(
                    "{key_length_mla} must be > rope.dimension_count {qk_rope_head_dim}"
                ),
            });
        }
        let qk_nope_head_dim = key_length_mla - qk_rope_head_dim;
        if let Some(kl) = gguf_opt_usize(file, "hy_v4_next_dfly.attention.key_length")? {
            if kl != kv_lora_rank + qk_rope_head_dim {
                return Err(Hy4ConfigError::Invalid {
                    field: "hy_v4_next_dfly.attention.key_length".to_string(),
                    reason: format!(
                        "{kl} != kv_lora_rank ({kv_lora_rank}) + rope.dimension_count ({qk_rope_head_dim})"
                    ),
                });
            }
        }
        if let Some(vl) = gguf_opt_usize(file, "hy_v4_next_dfly.attention.value_length")? {
            if vl != kv_lora_rank {
                return Err(Hy4ConfigError::Invalid {
                    field: "hy_v4_next_dfly.attention.value_length".to_string(),
                    reason: format!("{vl} != kv_lora_rank ({kv_lora_rank})"),
                });
            }
        }

        let rms_norm_eps = gguf_req_f32(file, "hy_v4_next_dfly.attention.layer_norm_rms_epsilon")?;
        let rope_theta = f64::from(gguf_req_f32(file, "hy_v4_next_dfly.rope.freq_base")?);

        // Rule 9: MRoPE sections
        let mrope_section = if file
            .metadata("hy_v4_next_dfly.source_mrope_sections")
            .is_some()
        {
            gguf_parse_mrope_sections(
                file,
                "hy_v4_next_dfly.source_mrope_sections",
                qk_rope_head_dim,
                false,
            )?
        } else {
            gguf_parse_mrope_sections(
                file,
                "hy_v4_next_dfly.rope.dimension_sections",
                qk_rope_head_dim,
                true,
            )?
        };

        // Rule 10: target_kv_layers, target_index_layers, target_index_top_k, optional target_layer_ids
        let target_kv_layers = gguf_req_usize_array(file, "hy_v4_next_dfly.target_kv_layers")?;
        let target_index_layer = gguf_req_usize_array(file, "hy_v4_next_dfly.target_index_layers")?;
        let target_index_topk = gguf_req_usize(file, "hy_v4_next_dfly.target_index_top_k")?;

        if file.metadata("hy_v4_next_dfly.target_layer_ids").is_some() {
            let tap_ids = gguf_req_i32_array(file, "hy_v4_next_dfly.target_layer_ids")?;
            if tap_ids != [-1] {
                return Err(Hy4ConfigError::Invalid {
                    field: "hy_v4_next_dfly.target_layer_ids".to_string(),
                    reason: format!("expected [-1] (final-norm tap), got {tap_ids:?}"),
                });
            }
        }

        // Rule 11: mask_token_id & vocab_size
        let mask_token_id = match gguf_opt_u32(file, "tokenizer.ggml.mask_token_id")? {
            Some(id) => id,
            None => gguf_req_u32(file, "hy_v4_next_dfly.mask_token_id")?,
        };
        let vocab_from_kv = gguf_opt_usize(file, "hy_v4_next_dfly.vocab_size")?;
        let vocab_from_toks = file
            .metadata("tokenizer.ggml.tokens")
            .and_then(GgufMetadataValue::as_array)
            .map(GgufMetadataArray::len);
        let vocab_from_out = file
            .tensor("dfly_correction_out.weight")
            .and_then(|t| (t.dims.len() == 2).then_some(t.dims[1] as usize));
        let vocab_size = vocab_from_kv
            .or(vocab_from_toks)
            .or(vocab_from_out)
            .ok_or_else(|| Hy4ConfigError::MissingField {
                field: "tokenizer.ggml.tokens / hy_v4_next_dfly.vocab_size".to_string(),
            })?;
        for (src, opt_v) in [
            ("hy_v4_next_dfly.vocab_size", vocab_from_kv),
            ("tokenizer.ggml.tokens", vocab_from_toks),
            ("dfly_correction_out.weight", vocab_from_out),
        ] {
            if let Some(v) = opt_v {
                if v != vocab_size {
                    return Err(Hy4ConfigError::Invalid {
                        field: src.to_string(),
                        reason: format!("vocab_size {v} disagrees with {vocab_size}"),
                    });
                }
            }
        }
        if (mask_token_id as usize) >= vocab_size {
            return Err(Hy4ConfigError::Invalid {
                field: "tokenizer.ggml.mask_token_id".to_string(),
                reason: format!("{mask_token_id} >= vocab_size {vocab_size}"),
            });
        }

        let index_compress_ratio =
            gguf_opt_usize(file, "hy_v4_next_dfly.indexer.kpool")?.unwrap_or(4);
        let index_head_dim =
            gguf_opt_usize(file, "hy_v4_next_dfly.indexer.head_size")?.unwrap_or(128);
        let index_num_heads = gguf_opt_usize(file, "hy_v4_next_dfly.indexer.n_head")?.unwrap_or(16);

        let num_target_layers = target_kv_layers.iter().copied().max().map_or(1, |m| m + 1);

        let cfg = Self {
            model_type: HY4_DFLY_GGUF_ARCHITECTURE.to_string(),
            schema_version: 2,
            fusion_mode: Dfly2FusionMode::Fuse012,
            correction_kind: Dfly2CorrectionKind::LogitSpace {
                rank: logit_correction_rank,
            },
            has_confidence_head: true,
            target_uses_final_norm_tap: true,
            sample_from_anchor: true,
            block_size,
            num_hidden_layers,
            num_target_layers,
            hidden_size,
            intermediate_size,
            num_attention_heads,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            vocab_size: Some(vocab_size),
            rms_norm_eps,
            rope_theta,
            mrope_interleaved: true,
            mrope_section,
            target_layer_ids: target_kv_layers.clone(),
            target_kv_layers,
            target_index_layer,
            target_index_topk,
            index_compress_ratio,
            index_group_topk: target_index_topk / index_compress_ratio.max(1),
            index_head_dim,
            index_num_heads,
            mask_token_id,
            mtp_fusion,
            enable_hidden_correction: false,
            context_local_window: None,
            final_hidden_layer_id: None,
            quant_group_size: None,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Parse and cross-check a [`Dfly2Config`] against pre-inspected [`DflyHeaderMetadata`].
    pub fn from_dfly_metadata(
        meta: &DflyHeaderMetadata,
        file: &GgufFile,
    ) -> Result<Self, Hy4ConfigError> {
        let cfg = Self::from_gguf(file)?;
        if meta.schema_version != cfg.schema_version
            || meta.embedding_length != cfg.hidden_size
            || meta.block_count != cfg.num_hidden_layers
            || meta.block_size != cfg.block_size
            || meta.mtp_fusion != cfg.mtp_fusion
            || meta.has_confidence_head != cfg.has_confidence_head
        {
            return Err(Hy4ConfigError::Invalid {
                field: "dfly.metadata".to_string(),
                reason: "DflyHeaderMetadata disagrees with parsed GgufFile header".to_string(),
            });
        }
        Ok(cfg)
    }

    /// Rank of `schema_version = 2` logit-space correction (`128`), or `None` for v1.
    pub const fn logit_correction_rank(&self) -> Option<usize> {
        match self.correction_kind {
            Dfly2CorrectionKind::LogitSpace { rank } => Some(rank),
            _ => None,
        }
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
