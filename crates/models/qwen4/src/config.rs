#![forbid(unsafe_code)]

//! Configuration schema and strict validation for `qwen4_moe` (`Qwen4-35B-A3B`)
//! multimodal and text-only checkpoints.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;

use serde::Deserialize;
use serde_json::Value;

/// Top-level Hugging Face `model_type` for multimodal Qwen4 MoE checkpoints.
pub const MODEL_TYPE: &str = "qwen4_moe";

/// Text-backbone `model_type` for `text_config` and text-only checkpoints.
pub const TEXT_MODEL_TYPE: &str = "qwen4_moe_text";

/// Vision-tower `model_type` for `vision_config`.
pub const VISION_MODEL_TYPE: &str = "qwen4_moe_vision";

/// Recognized Hugging Face `architectures` entries for Qwen4 checkpoints.
pub const ARCHITECTURES: &[&str] = &["Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM"];

/// Supported quantization mode string.
pub const QUANT_MODE: &str = "affine";

/// Supported group size for mmap-backed PLE n-gram tables.
pub const QUANT_GROUP_32: usize = 32;

/// Native affine group size for GPU linear kernels.
pub const QUANT_GROUP_64: usize = 64;

/// Affine group size expanded 2x at load time into [`QUANT_GROUP_64`].
pub const QUANT_GROUP_128: usize = 128;

/// Default image placeholder token ID (`<|image_pad|>`).
pub const DEFAULT_IMAGE_TOKEN_ID: u32 = 248_056;

/// Default video placeholder token ID (`<|video_pad|>`).
pub const DEFAULT_VIDEO_TOKEN_ID: u32 = 248_057;

/// Default vision start sentinel token ID (`<|vision_start|>`).
pub const DEFAULT_VISION_START_TOKEN_ID: u32 = 248_053;

/// Default vision end sentinel token ID (`<|vision_end|>`).
pub const DEFAULT_VISION_END_TOKEN_ID: u32 = 248_054;

/// Supported affine quantization bit widths.
const SUPPORTED_BITS: &[u32] = &[4, 5, 6, 8];

/// Supported affine quantization group sizes.
const SUPPORTED_GROUP_SIZES: &[usize] = &[QUANT_GROUP_32, QUANT_GROUP_64, QUANT_GROUP_128];

/// Validation and parsing errors for Qwen4 configuration files.
#[derive(Debug)]
pub enum Qwen4ConfigError {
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

impl fmt::Display for Qwen4ConfigError {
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

impl std::error::Error for Qwen4ConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Decoder layer attention mechanism.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Qwen4LayerType {
    /// Gated DeltaNet (`GDN`) linear-attention recurrence layer.
    LinearAttention,
    /// Qwen Sparse Attention (`QSA`) full-attention layer with compressed block indexer.
    QwenSparseAttention,
}

impl Qwen4LayerType {
    /// Parse a Hugging Face `layer_types` entry.
    pub fn parse(raw: &str) -> Result<Self, Qwen4ConfigError> {
        match raw {
            "linear_attention" => Ok(Self::LinearAttention),
            "full_attention" | "indexed_attention" | "qwen_sparse_attention" => {
                Ok(Self::QwenSparseAttention)
            }
            other => Err(Qwen4ConfigError::Invalid {
                field: "layer_types".to_owned(),
                reason: format!("unsupported layer type '{other}'"),
            }),
        }
    }
}

/// GDN output-norm gating nonlinearity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OutputGateType {
    Sigmoid,
    Silu,
}

impl OutputGateType {
    /// Parse `output_gate_type`.
    pub fn parse(raw: &str) -> Result<Self, Qwen4ConfigError> {
        match raw {
            "sigmoid" => Ok(Self::Sigmoid),
            "silu" => Ok(Self::Silu),
            other => Err(Qwen4ConfigError::Invalid {
                field: "output_gate_type".to_owned(),
                reason: format!("expected 'sigmoid' or 'silu', got '{other}'"),
            }),
        }
    }
}

/// Interleaved 3D MRoPE parameters for QSA attention and indexer layers.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4RopeConfig {
    pub rope_type: String,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub mrope_section: [usize; 3],
    pub mrope_interleaved: bool,
}

impl Default for Qwen4RopeConfig {
    fn default() -> Self {
        Self {
            rope_type: "default".to_owned(),
            rope_theta: 10_000_000.0,
            partial_rotary_factor: 0.25,
            mrope_section: [11, 11, 10],
            mrope_interleaved: true,
        }
    }
}

impl Qwen4RopeConfig {
    /// Rotary dimension (`head_dim * partial_rotary_factor`) validated to be even
    /// and matching `2 * sum(mrope_section)`.
    pub fn rotary_dim(&self, head_dim: usize) -> Result<usize, Qwen4ConfigError> {
        let raw = (head_dim as f64) * self.partial_rotary_factor;
        let dim = raw.round() as usize;
        let expected_from_section = self.mrope_section.iter().sum::<usize>() * 2;
        if dim == 0 || dim > head_dim || !dim.is_multiple_of(2) || (raw - dim as f64).abs() > 1e-6 {
            return Err(Qwen4ConfigError::Invalid {
                field: "rope_parameters.partial_rotary_factor".to_owned(),
                reason: format!(
                    "partial_rotary_factor {} on head_dim {head_dim} does not yield a valid even rotary_dim",
                    self.partial_rotary_factor
                ),
            });
        }
        if expected_from_section != dim {
            return Err(Qwen4ConfigError::Invalid {
                field: "rope_parameters.mrope_section".to_owned(),
                reason: format!(
                    "2 * sum({:?}) = {expected_from_section} does not match rotary_dim {dim}",
                    self.mrope_section
                ),
            });
        }
        Ok(dim)
    }

    fn from_value(value: &Value) -> Result<Self, Qwen4ConfigError> {
        let obj = value.as_object().ok_or_else(|| Qwen4ConfigError::Invalid {
            field: "rope_parameters".to_owned(),
            reason: "must be a JSON object".to_owned(),
        })?;
        let rope_type = obj
            .get("type")
            .or_else(|| obj.get("rope_type"))
            .and_then(Value::as_str)
            .unwrap_or("default")
            .to_owned();
        let rope_theta = obj
            .get("rope_theta")
            .and_then(Value::as_f64)
            .ok_or_else(|| Qwen4ConfigError::MissingField {
                field: "rope_parameters.rope_theta".to_owned(),
            })?;
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(Qwen4ConfigError::Invalid {
                field: "rope_parameters.rope_theta".to_owned(),
                reason: format!("expected positive finite rope_theta, got {rope_theta}"),
            });
        }
        let partial_rotary_factor = obj
            .get("partial_rotary_factor")
            .and_then(Value::as_f64)
            .ok_or_else(|| Qwen4ConfigError::MissingField {
                field: "rope_parameters.partial_rotary_factor".to_owned(),
            })?;
        if !partial_rotary_factor.is_finite()
            || partial_rotary_factor <= 0.0
            || partial_rotary_factor > 1.0
        {
            return Err(Qwen4ConfigError::Invalid {
                field: "rope_parameters.partial_rotary_factor".to_owned(),
                reason: format!("expected value in (0, 1], got {partial_rotary_factor}"),
            });
        }
        let section_arr = obj
            .get("mrope_section")
            .and_then(Value::as_array)
            .ok_or_else(|| Qwen4ConfigError::MissingField {
                field: "rope_parameters.mrope_section".to_owned(),
            })?;
        if section_arr.len() != 3 {
            return Err(Qwen4ConfigError::Invalid {
                field: "rope_parameters.mrope_section".to_owned(),
                reason: format!("expected 3 section widths, got {}", section_arr.len()),
            });
        }
        let mut mrope_section = [0usize; 3];
        for (idx, item) in section_arr.iter().enumerate() {
            let v = item.as_u64().ok_or_else(|| Qwen4ConfigError::Invalid {
                field: "rope_parameters.mrope_section".to_owned(),
                reason: "section entries must be non-negative integers".to_owned(),
            })?;
            mrope_section[idx] = usize::try_from(v).map_err(|_| Qwen4ConfigError::Invalid {
                field: "rope_parameters.mrope_section".to_owned(),
                reason: "section entry overflows usize".to_owned(),
            })?;
        }
        let mrope_interleaved = obj
            .get("mrope_interleaved")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        Ok(Self {
            rope_type,
            rope_theta,
            partial_rotary_factor,
            mrope_section,
            mrope_interleaved,
        })
    }
}

/// Multi-token prediction (`mtp.*`) metadata parsed from `text_config`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4MtpConfig {
    pub num_hidden_layers: usize,
    pub use_dedicated_embeddings: bool,
    pub raw_metadata: Option<Value>,
}

/// Per-module affine quantization override entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4ModuleQuantization {
    pub bits: u32,
    pub group_size: usize,
    pub mode: String,
}

impl Qwen4ModuleQuantization {
    fn validate(&self, field: &str) -> Result<(), Qwen4ConfigError> {
        if self.mode != QUANT_MODE {
            return Err(Qwen4ConfigError::Invalid {
                field: format!("{field}.mode"),
                reason: format!(
                    "unsupported quantization mode '{}', expected '{QUANT_MODE}'",
                    self.mode
                ),
            });
        }
        if !SUPPORTED_BITS.contains(&self.bits) {
            return Err(Qwen4ConfigError::Invalid {
                field: format!("{field}.bits"),
                reason: format!(
                    "unsupported bit width {}, expected one of {SUPPORTED_BITS:?}",
                    self.bits
                ),
            });
        }
        if !SUPPORTED_GROUP_SIZES.contains(&self.group_size) {
            return Err(Qwen4ConfigError::Invalid {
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
pub struct Qwen4QuantizationConfig {
    pub mode: String,
    pub bits: u32,
    pub group_size: usize,
    /// Map from module key prefix to `Some(override)` or `None` (unquantized / `false`).
    pub overrides: BTreeMap<String, Option<Qwen4ModuleQuantization>>,
}

impl Qwen4QuantizationConfig {
    /// Parse a JSON `quantization` / `quantization_config` object.
    pub fn from_value(value: &Value) -> Result<Self, Qwen4ConfigError> {
        let obj = value.as_object().ok_or_else(|| Qwen4ConfigError::Invalid {
            field: "quantization".to_owned(),
            reason: "must be a JSON object".to_owned(),
        })?;
        if let Some(method) = obj.get("quant_method").and_then(Value::as_str) {
            if method != QUANT_MODE {
                return Err(Qwen4ConfigError::Invalid {
                    field: "quantization.quant_method".to_owned(),
                    reason: format!("unsupported quant_method '{method}', expected '{QUANT_MODE}'"),
                });
            }
        }
        let mode = match obj.get("mode") {
            None | Some(Value::Null) => QUANT_MODE.to_owned(),
            Some(v) => v
                .as_str()
                .ok_or_else(|| Qwen4ConfigError::Invalid {
                    field: "quantization.mode".to_owned(),
                    reason: "must be a string".to_owned(),
                })?
                .to_owned(),
        };
        let bits_u64 = obj.get("bits").and_then(Value::as_u64).ok_or_else(|| {
            Qwen4ConfigError::MissingField {
                field: "quantization.bits".to_owned(),
            }
        })?;
        let bits = u32::try_from(bits_u64).map_err(|_| Qwen4ConfigError::Invalid {
            field: "quantization.bits".to_owned(),
            reason: format!("value {bits_u64} out of u32 range"),
        })?;
        let group_u64 = obj
            .get("group_size")
            .and_then(Value::as_u64)
            .ok_or_else(|| Qwen4ConfigError::MissingField {
                field: "quantization.group_size".to_owned(),
            })?;
        let group_size = usize::try_from(group_u64).map_err(|_| Qwen4ConfigError::Invalid {
            field: "quantization.group_size".to_owned(),
            reason: format!("value {group_u64} out of usize range"),
        })?;

        let default_spec = Qwen4ModuleQuantization {
            bits,
            group_size,
            mode: mode.clone(),
        };
        default_spec.validate("quantization")?;

        let mut overrides = BTreeMap::new();
        for (key, entry) in obj {
            if matches!(
                key.as_str(),
                "bits" | "group_size" | "mode" | "quant_method"
            ) {
                continue;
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
                            .ok_or_else(|| Qwen4ConfigError::Invalid {
                                field: format!("quantization.{key}.mode"),
                                reason: "must be a string".to_owned(),
                            })?
                            .to_owned(),
                    };
                    let sub_bits = match sub.get("bits") {
                        None | Some(Value::Null) => bits,
                        Some(v) => {
                            let raw = v.as_u64().ok_or_else(|| Qwen4ConfigError::Invalid {
                                field: format!("quantization.{key}.bits"),
                                reason: "must be an integer".to_owned(),
                            })?;
                            u32::try_from(raw).map_err(|_| Qwen4ConfigError::Invalid {
                                field: format!("quantization.{key}.bits"),
                                reason: format!("value {raw} out of u32 range"),
                            })?
                        }
                    };
                    let sub_group = match sub.get("group_size") {
                        None | Some(Value::Null) => group_size,
                        Some(v) => {
                            let raw = v.as_u64().ok_or_else(|| Qwen4ConfigError::Invalid {
                                field: format!("quantization.{key}.group_size"),
                                reason: "must be an integer".to_owned(),
                            })?;
                            usize::try_from(raw).map_err(|_| Qwen4ConfigError::Invalid {
                                field: format!("quantization.{key}.group_size"),
                                reason: format!("value {raw} out of usize range"),
                            })?
                        }
                    };
                    let spec = Qwen4ModuleQuantization {
                        bits: sub_bits,
                        group_size: sub_group,
                        mode: sub_mode,
                    };
                    spec.validate(&format!("quantization.{key}"))?;
                    overrides.insert(key.clone(), Some(spec));
                }
                other => {
                    return Err(Qwen4ConfigError::Invalid {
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

    /// Resolve quantization parameters for a module key (e.g.,
    /// `"layers.0.self_attn.q_proj"` or `"model.language_model.layers.0.self_attn.q_proj"`).
    /// Returns `None` when the module is explicitly marked unquantized (`false`/`null`).
    pub fn resolve_module(&self, module_key: &str) -> Option<Qwen4ModuleQuantization> {
        let stripped = strip_known_prefix(module_key);
        for candidate in candidate_module_keys(module_key, stripped) {
            if let Some(entry) = self.overrides.get(&candidate) {
                return entry.clone();
            }
        }
        Some(Qwen4ModuleQuantization {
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

/// 27-layer ViT vision tower configuration (`qwen4_moe_vision`).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4VisionConfig {
    pub model_type: String,
    pub depth: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub out_hidden_size: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub in_channels: usize,
    pub num_position_embeddings: usize,
    pub hidden_act: String,
    pub rope_theta: f64,
}

impl Qwen4VisionConfig {
    /// Per-head width (`hidden_size / num_heads`).
    pub const fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Flattened patch input width (`in_channels * temporal_patch_size * patch_size^2`).
    pub fn patch_dim(&self) -> Option<usize> {
        self.in_channels
            .checked_mul(self.temporal_patch_size)?
            .checked_mul(self.patch_size)?
            .checked_mul(self.patch_size)
    }

    /// Side length of the square positional-embedding grid (`sqrt(num_position_embeddings)`).
    pub fn pos_grid_side(&self) -> usize {
        (self.num_position_embeddings as f64).sqrt().round() as usize
    }

    fn from_value(value: &Value) -> Result<Self, Qwen4ConfigError> {
        let raw: RawVisionConfig =
            serde_json::from_value(value.clone()).map_err(|err| Qwen4ConfigError::Parse {
                path: "vision_config".to_owned(),
                reason: err.to_string(),
            })?;
        if !raw.deepstack_visual_indexes.is_empty() {
            return Err(Qwen4ConfigError::Invalid {
                field: "vision_config.deepstack_visual_indexes".to_owned(),
                reason: "Qwen4 does not support deepstack visual features".to_owned(),
            });
        }
        if raw.depth == 0
            || raw.hidden_size == 0
            || raw.num_heads == 0
            || !raw.hidden_size.is_multiple_of(raw.num_heads)
        {
            return Err(Qwen4ConfigError::Invalid {
                field: "vision_config".to_owned(),
                reason: "depth, hidden_size, and num_heads must be positive with hidden_size % num_heads == 0".to_owned(),
            });
        }
        if raw.intermediate_size == 0
            || raw.out_hidden_size == 0
            || raw.patch_size == 0
            || raw.temporal_patch_size == 0
            || raw.spatial_merge_size == 0
            || raw.in_channels == 0
        {
            return Err(Qwen4ConfigError::Invalid {
                field: "vision_config".to_owned(),
                reason: "vision geometry dimensions must be non-zero".to_owned(),
            });
        }
        let side = (raw.num_position_embeddings as f64).sqrt().round() as usize;
        if raw.num_position_embeddings == 0 || side * side != raw.num_position_embeddings {
            return Err(Qwen4ConfigError::Invalid {
                field: "vision_config.num_position_embeddings".to_owned(),
                reason: format!(
                    "expected a positive perfect square, got {}",
                    raw.num_position_embeddings
                ),
            });
        }
        let rope_theta = raw.rope_theta.unwrap_or(10_000.0);
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(Qwen4ConfigError::Invalid {
                field: "vision_config.rope_theta".to_owned(),
                reason: format!("expected positive finite rope_theta, got {rope_theta}"),
            });
        }
        let cfg = Self {
            model_type: raw
                .model_type
                .unwrap_or_else(|| VISION_MODEL_TYPE.to_owned()),
            depth: raw.depth,
            hidden_size: raw.hidden_size,
            num_heads: raw.num_heads,
            intermediate_size: raw.intermediate_size,
            out_hidden_size: raw.out_hidden_size,
            patch_size: raw.patch_size,
            temporal_patch_size: raw.temporal_patch_size,
            spatial_merge_size: raw.spatial_merge_size,
            in_channels: raw.in_channels,
            num_position_embeddings: raw.num_position_embeddings,
            hidden_act: raw
                .hidden_act
                .unwrap_or_else(|| "gelu_pytorch_tanh".to_owned()),
            rope_theta,
        };
        if cfg.patch_dim().is_none() {
            return Err(Qwen4ConfigError::Invalid {
                field: "vision_config.patch_size".to_owned(),
                reason: "derived patch_dim overflows usize".to_owned(),
            });
        }
        Ok(cfg)
    }
}

/// Decoder text backbone configuration (`qwen4_moe_text`).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4TextConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub full_attention_interval: usize,
    pub layer_types: Vec<Qwen4LayerType>,
    // GDN linear-attention geometry
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    // QSA compressed block indexer geometry
    pub indexer_num_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    // MoE geometry
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    // 4-stream gated hyper-connections
    pub hc_count: usize,
    pub hc_lowrank: usize,
    // Per-Layer N-gram Embedding (PLE)
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub make_ngram_vocab_size_divisible_by: usize,
    pub split_ngram_parts: usize,
    pub seed: u64,
    pub ple_storage: Option<Value>,
    // Output gating, RoPE, MTP, and EOS
    pub output_gate_type: OutputGateType,
    pub hidden_act: String,
    pub rope_parameters: Qwen4RopeConfig,
    pub mtp: Qwen4MtpConfig,
    pub eos_token_ids: Vec<u32>,
    pub tie_word_embeddings: bool,
    pub attention_bias: bool,
}

impl Qwen4TextConfig {
    /// Flattened multi-stream hyper-connection width (`hc_count * hidden_size`).
    pub const fn hc_hidden_size(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    /// Total PLE n-gram heads (`(ngram_size - 1) * heads_per_ngram`).
    pub const fn ngram_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    /// Per-head PLE embedding slice width (`ple_embed_dim / ngram_heads`).
    pub const fn ple_head_dim(&self) -> usize {
        match self.ple_embed_dim.checked_div(self.ngram_heads()) {
            Some(v) => v,
            None => 0,
        }
    }

    /// Whether 0-indexed decoder layer `layer_idx` hosts a PLE module.
    pub fn is_ple_layer(&self, layer_idx: usize) -> bool {
        self.ple_layer_index(layer_idx).is_some()
    }

    /// Zero-based index into `ple_layer_ids` when 0-indexed `layer_idx` has PLE.
    pub fn ple_layer_index(&self, layer_idx: usize) -> Option<usize> {
        let one_indexed = layer_idx.checked_add(1)?;
        self.ple_layer_ids.iter().position(|&id| id == one_indexed)
    }

    /// Top-K compressed blocks selected by the QSA indexer (`indexer_budget / indexer_compress_ratio`).
    pub const fn block_topk(&self) -> usize {
        self.indexer_budget / self.indexer_compress_ratio
    }

    /// Total GDN key projection width (`linear_num_key_heads * linear_key_head_dim`).
    pub const fn gdn_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    /// Total GDN value projection width (`linear_num_value_heads * linear_value_head_dim`).
    pub const fn gdn_value_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// Total GDN conv1d channel width (`2 * gdn_key_dim + gdn_value_dim`).
    pub const fn gdn_conv_dim(&self) -> usize {
        2 * self.gdn_key_dim() + self.gdn_value_dim()
    }

    /// Primary EOS token ID used for PLE context resets when PLE is enabled.
    pub fn primary_eos_token_id(&self) -> Option<u32> {
        self.eos_token_ids.first().copied()
    }

    fn from_value(
        value: &Value,
        fallback_eos: &[u32],
        top_level_tie: Option<bool>,
    ) -> Result<Self, Qwen4ConfigError> {
        let raw: RawTextConfig =
            serde_json::from_value(value.clone()).map_err(|err| Qwen4ConfigError::Parse {
                path: "text_config".to_owned(),
                reason: err.to_string(),
            })?;

        if raw.model_type != TEXT_MODEL_TYPE && raw.model_type != MODEL_TYPE {
            return Err(Qwen4ConfigError::Invalid {
                field: "text_config.model_type".to_owned(),
                reason: format!(
                    "expected '{TEXT_MODEL_TYPE}' or '{MODEL_TYPE}', got '{}'",
                    raw.model_type
                ),
            });
        }
        if raw.hidden_size == 0
            || raw.num_hidden_layers == 0
            || raw.num_attention_heads == 0
            || raw.num_key_value_heads == 0
            || raw.vocab_size == 0
            || raw.max_position_embeddings == 0
        {
            return Err(Qwen4ConfigError::Invalid {
                field: "text_config".to_owned(),
                reason: "core model dimensions must be non-zero".to_owned(),
            });
        }
        if !raw
            .num_attention_heads
            .is_multiple_of(raw.num_key_value_heads)
        {
            return Err(Qwen4ConfigError::Invalid {
                field: "text_config.num_attention_heads".to_owned(),
                reason: format!(
                    "num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                    raw.num_attention_heads, raw.num_key_value_heads
                ),
            });
        }
        let head_dim = raw
            .head_dim
            .unwrap_or(raw.hidden_size / raw.num_attention_heads);
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(Qwen4ConfigError::Invalid {
                field: "text_config.head_dim".to_owned(),
                reason: format!("expected positive even head_dim, got {head_dim}"),
            });
        }
        if !raw.rms_norm_eps.is_finite() || raw.rms_norm_eps <= 0.0 {
            return Err(Qwen4ConfigError::Invalid {
                field: "text_config.rms_norm_eps".to_owned(),
                reason: format!("expected positive finite eps, got {}", raw.rms_norm_eps),
            });
        }
        if raw.full_attention_interval == 0 {
            return Err(Qwen4ConfigError::Invalid {
                field: "text_config.full_attention_interval".to_owned(),
                reason: "must be >= 1".to_owned(),
            });
        }

        let layer_types = match raw.layer_types {
            Some(list) => {
                if list.len() != raw.num_hidden_layers {
                    return Err(Qwen4ConfigError::Invalid {
                        field: "text_config.layer_types".to_owned(),
                        reason: format!(
                            "expected {} entries, got {}",
                            raw.num_hidden_layers,
                            list.len()
                        ),
                    });
                }
                list.iter()
                    .map(|s| Qwen4LayerType::parse(s))
                    .collect::<Result<Vec<_>, _>>()?
            }
            None => (0..raw.num_hidden_layers)
                .map(|i| {
                    if (i + 1).is_multiple_of(raw.full_attention_interval) {
                        Qwen4LayerType::QwenSparseAttention
                    } else {
                        Qwen4LayerType::LinearAttention
                    }
                })
                .collect(),
        };

        if raw.hc_count <= 1 {
            return Err(Qwen4ConfigError::Invalid {
                field: "text_config.hc_count".to_owned(),
                reason: format!("Qwen4 requires hc_count > 1, got {}", raw.hc_count),
            });
        }
        if raw.hc_lowrank == 0 {
            return Err(Qwen4ConfigError::Invalid {
                field: "text_config.hc_lowrank".to_owned(),
                reason: "hc_lowrank must be positive".to_owned(),
            });
        }

        // GDN validation
        if raw.linear_num_key_heads == 0
            || raw.linear_num_value_heads == 0
            || raw.linear_key_head_dim == 0
            || raw.linear_value_head_dim == 0
            || raw.linear_conv_kernel_dim == 0
            || !raw
                .linear_num_value_heads
                .is_multiple_of(raw.linear_num_key_heads)
        {
            return Err(Qwen4ConfigError::Invalid {
                field: "text_config.linear_*".to_owned(),
                reason: "GDN head dims and kernel dim must be positive with value_heads % key_heads == 0".to_owned(),
            });
        }

        // QSA indexer validation
        if raw.indexer_kv_heads != 1 {
            return Err(Qwen4ConfigError::Invalid {
                field: "text_config.indexer_kv_heads".to_owned(),
                reason: format!(
                    "Qwen4 QSA requires indexer_kv_heads == 1, got {}",
                    raw.indexer_kv_heads
                ),
            });
        }
        if raw.indexer_num_heads == 0
            || raw.indexer_head_dim == 0
            || raw.indexer_compress_ratio == 0
            || raw.indexer_budget == 0
            || !raw
                .indexer_budget
                .is_multiple_of(raw.indexer_compress_ratio)
        {
            return Err(Qwen4ConfigError::Invalid {
                field: "text_config.indexer_budget".to_owned(),
                reason: "indexer dimensions must be positive and indexer_budget divisible by indexer_compress_ratio".to_owned(),
            });
        }

        // MoE validation
        if raw.num_experts == 0
            || raw.num_experts_per_tok == 0
            || raw.num_experts_per_tok > raw.num_experts
            || raw.moe_intermediate_size == 0
            || raw.shared_expert_intermediate_size == 0
        {
            return Err(Qwen4ConfigError::Invalid {
                field: "text_config.num_experts".to_owned(),
                reason: "MoE expert counts and intermediate sizes must be valid positive integers"
                    .to_owned(),
            });
        }

        let output_gate_type = OutputGateType::parse(&raw.output_gate_type)?;

        let rope_parameters = match raw.rope_parameters {
            Some(ref val) if !val.is_null() => Qwen4RopeConfig::from_value(val)?,
            _ => Qwen4RopeConfig::default(),
        };
        let rotary_dim = rope_parameters.rotary_dim(head_dim)?;
        if rotary_dim > raw.indexer_head_dim {
            return Err(Qwen4ConfigError::Invalid {
                field: "text_config.indexer_head_dim".to_owned(),
                reason: format!(
                    "indexer_head_dim ({}) must be >= rotary_dim ({rotary_dim})",
                    raw.indexer_head_dim
                ),
            });
        }

        // EOS resolution
        let mut eos_token_ids = parse_eos_value(raw.eos_token_id.as_ref())?;
        if eos_token_ids.is_empty() {
            eos_token_ids = fallback_eos.to_vec();
        }

        // PLE validation
        let mut ple_layer_ids = raw.ple_layer_ids;
        ple_layer_ids.sort_unstable();
        ple_layer_ids.dedup();
        let ple_embed_dim = raw.ple_embed_dim.unwrap_or(raw.hidden_size);
        let ngram_heads = raw.ngram_size.saturating_sub(1) * raw.heads_per_ngram;
        if !ple_layer_ids.is_empty() {
            if raw.ngram_size < 2 || raw.heads_per_ngram == 0 || ngram_heads == 0 {
                return Err(Qwen4ConfigError::Invalid {
                    field: "text_config.ngram_size".to_owned(),
                    reason: "PLE requires ngram_size >= 2 and heads_per_ngram >= 1".to_owned(),
                });
            }
            if ple_embed_dim == 0 || !ple_embed_dim.is_multiple_of(ngram_heads) {
                return Err(Qwen4ConfigError::Invalid {
                    field: "text_config.ple_embed_dim".to_owned(),
                    reason: format!(
                        "ple_embed_dim ({ple_embed_dim}) must be divisible by ngram_heads ({ngram_heads})"
                    ),
                });
            }
            if raw.ple_conv_kernel_size == 0 {
                return Err(Qwen4ConfigError::Invalid {
                    field: "text_config.ple_conv_kernel_size".to_owned(),
                    reason: "ple_conv_kernel_size must be >= 1".to_owned(),
                });
            }
            for &layer_id in &ple_layer_ids {
                if layer_id == 0 || layer_id > raw.num_hidden_layers {
                    return Err(Qwen4ConfigError::Invalid {
                        field: "text_config.ple_layer_ids".to_owned(),
                        reason: format!(
                            "one-indexed PLE layer {layer_id} out of range 1..={}",
                            raw.num_hidden_layers
                        ),
                    });
                }
                if layer_types[layer_id - 1] != Qwen4LayerType::LinearAttention {
                    return Err(Qwen4ConfigError::Invalid {
                        field: "text_config.ple_layer_ids".to_owned(),
                        reason: format!(
                            "PLE layer {layer_id} must be a linear_attention layer, got {:?}",
                            layer_types[layer_id - 1]
                        ),
                    });
                }
            }
            if eos_token_ids.is_empty() {
                return Err(Qwen4ConfigError::MissingField {
                    field: "eos_token_id (required when ple_layer_ids is non-empty)".to_owned(),
                });
            }
        }

        let tie_word_embeddings = top_level_tie.unwrap_or(raw.tie_word_embeddings);
        let mtp = Qwen4MtpConfig {
            num_hidden_layers: raw.mtp_num_hidden_layers,
            use_dedicated_embeddings: raw.mtp_use_dedicated_embeddings,
            raw_metadata: raw.mtp,
        };

        Ok(Self {
            model_type: raw.model_type,
            hidden_size: raw.hidden_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim,
            vocab_size: raw.vocab_size,
            max_position_embeddings: raw.max_position_embeddings,
            rms_norm_eps: raw.rms_norm_eps,
            full_attention_interval: raw.full_attention_interval,
            layer_types,
            linear_num_key_heads: raw.linear_num_key_heads,
            linear_num_value_heads: raw.linear_num_value_heads,
            linear_key_head_dim: raw.linear_key_head_dim,
            linear_value_head_dim: raw.linear_value_head_dim,
            linear_conv_kernel_dim: raw.linear_conv_kernel_dim,
            indexer_num_heads: raw.indexer_num_heads,
            indexer_kv_heads: raw.indexer_kv_heads,
            indexer_head_dim: raw.indexer_head_dim,
            indexer_budget: raw.indexer_budget,
            indexer_compress_ratio: raw.indexer_compress_ratio,
            num_experts: raw.num_experts,
            num_experts_per_tok: raw.num_experts_per_tok,
            moe_intermediate_size: raw.moe_intermediate_size,
            shared_expert_intermediate_size: raw.shared_expert_intermediate_size,
            norm_topk_prob: raw.norm_topk_prob,
            hc_count: raw.hc_count,
            hc_lowrank: raw.hc_lowrank,
            ple_layer_ids,
            ple_embed_dim,
            ple_conv_kernel_size: raw.ple_conv_kernel_size,
            ngram_size: raw.ngram_size,
            heads_per_ngram: raw.heads_per_ngram,
            ngram_vocab_size_base: raw.ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by: raw.make_ngram_vocab_size_divisible_by,
            split_ngram_parts: raw.split_ngram_parts,
            seed: raw.seed,
            ple_storage: raw.ple_storage,
            output_gate_type,
            hidden_act: raw.hidden_act,
            rope_parameters,
            mtp,
            eos_token_ids,
            tie_word_embeddings,
            attention_bias: raw.attention_bias,
        })
    }
}

/// Top-level Qwen4 configuration covering both multimodal (`qwen4_moe`) and
/// text-only (`qwen4_moe_text`) checkpoints.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Config {
    pub model_type: String,
    pub text: Qwen4TextConfig,
    pub vision: Option<Qwen4VisionConfig>,
    pub quantization: Option<Qwen4QuantizationConfig>,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub tie_word_embeddings: bool,
}

impl Qwen4Config {
    /// Load and validate `config.json` (plus optional `generation_config.json`
    /// fallback for `eos_token_id`) from a checkpoint directory.
    pub fn from_dir(dir: &Path) -> Result<Self, Qwen4ConfigError> {
        let config_path = dir.join("config.json");
        let raw = fs::read_to_string(&config_path).map_err(|source| Qwen4ConfigError::Io {
            path: config_path.display().to_string(),
            source,
        })?;
        let gen_eos = read_generation_eos(dir)?;
        Self::from_json_str_with_fallback_eos(&raw, &gen_eos)
    }

    /// Parse and validate `config.json` contents directly.
    pub fn from_json_str(raw: &str) -> Result<Self, Qwen4ConfigError> {
        Self::from_json_str_with_fallback_eos(raw, &[])
    }

    fn from_json_str_with_fallback_eos(
        raw: &str,
        fallback_eos: &[u32],
    ) -> Result<Self, Qwen4ConfigError> {
        let root: Value = serde_json::from_str(raw).map_err(|err| Qwen4ConfigError::Parse {
            path: "config.json".to_owned(),
            reason: err.to_string(),
        })?;
        let obj = root.as_object().ok_or_else(|| Qwen4ConfigError::Invalid {
            field: "config.json".to_owned(),
            reason: "root JSON value must be an object".to_owned(),
        })?;
        let model_type = obj
            .get("model_type")
            .and_then(Value::as_str)
            .ok_or_else(|| Qwen4ConfigError::MissingField {
                field: "model_type".to_owned(),
            })?
            .to_owned();
        if model_type != MODEL_TYPE && model_type != TEXT_MODEL_TYPE {
            return Err(Qwen4ConfigError::Invalid {
                field: "model_type".to_owned(),
                reason: format!(
                    "expected '{MODEL_TYPE}' or '{TEXT_MODEL_TYPE}', got '{model_type}'"
                ),
            });
        }

        let top_eos = parse_eos_value(obj.get("eos_token_id"))?;
        let merged_fallback = if !top_eos.is_empty() {
            top_eos.clone()
        } else {
            fallback_eos.to_vec()
        };
        let top_tie = obj.get("tie_word_embeddings").and_then(Value::as_bool);

        let text = if let Some(text_val) = obj.get("text_config").filter(|v| !v.is_null()) {
            Qwen4TextConfig::from_value(text_val, &merged_fallback, top_tie)?
        } else {
            Qwen4TextConfig::from_value(&root, &merged_fallback, top_tie)?
        };

        let vision = match obj.get("vision_config").filter(|v| !v.is_null()) {
            Some(v) => {
                let parsed = Qwen4VisionConfig::from_value(v)?;
                if parsed.out_hidden_size != text.hidden_size {
                    return Err(Qwen4ConfigError::Invalid {
                        field: "vision_config.out_hidden_size".to_owned(),
                        reason: format!(
                            "out_hidden_size ({}) must match text_config.hidden_size ({})",
                            parsed.out_hidden_size, text.hidden_size
                        ),
                    });
                }
                Some(parsed)
            }
            None => None,
        };

        let quant_val = obj
            .get("quantization")
            .filter(|v| !v.is_null())
            .or_else(|| obj.get("quantization_config").filter(|v| !v.is_null()));
        let quantization = match quant_val {
            Some(v) => Some(Qwen4QuantizationConfig::from_value(v)?),
            None => None,
        };

        let image_token_id = obj
            .get("image_token_id")
            .or_else(|| obj.get("image_token_index"))
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(DEFAULT_IMAGE_TOKEN_ID);
        let video_token_id = obj
            .get("video_token_id")
            .or_else(|| obj.get("video_token_index"))
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(DEFAULT_VIDEO_TOKEN_ID);
        let vision_start_token_id = obj
            .get("vision_start_token_id")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(DEFAULT_VISION_START_TOKEN_ID);
        let vision_end_token_id = obj
            .get("vision_end_token_id")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(DEFAULT_VISION_END_TOKEN_ID);

        let eos_token_ids = if !text.eos_token_ids.is_empty() {
            text.eos_token_ids.clone()
        } else {
            merged_fallback
        };
        let tie_word_embeddings = text.tie_word_embeddings;

        Ok(Self {
            model_type,
            text,
            vision,
            quantization,
            image_token_id,
            video_token_id,
            vision_start_token_id,
            vision_end_token_id,
            eos_token_ids,
            tie_word_embeddings,
        })
    }
}

/// Fast architecture probe used by engine/CLI auto-detection.
pub fn is_qwen4_directory(dir: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    let Ok(root) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    root.get("model_type")
        .and_then(Value::as_str)
        .is_some_and(|mt| mt == MODEL_TYPE || mt == TEXT_MODEL_TYPE)
}

fn read_generation_eos(dir: &Path) -> Result<Vec<u32>, Qwen4ConfigError> {
    let path = dir.join("generation_config.json");
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let raw = fs::read_to_string(&path).map_err(|source| Qwen4ConfigError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let val: Value = serde_json::from_str(&raw).map_err(|err| Qwen4ConfigError::Parse {
        path: path.display().to_string(),
        reason: err.to_string(),
    })?;
    parse_eos_value(val.get("eos_token_id"))
}

fn parse_eos_value(value: Option<&Value>) -> Result<Vec<u32>, Qwen4ConfigError> {
    match value {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Number(n)) => {
            let id = n
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| Qwen4ConfigError::Invalid {
                    field: "eos_token_id".to_owned(),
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
                    .ok_or_else(|| Qwen4ConfigError::Invalid {
                        field: "eos_token_id".to_owned(),
                        reason: format!("invalid token id entry '{item}'"),
                    })?;
                if !out.contains(&id) {
                    out.push(id);
                }
            }
            Ok(out)
        }
        Some(other) => Err(Qwen4ConfigError::Invalid {
            field: "eos_token_id".to_owned(),
            reason: format!("expected integer or array of integers, got {other}"),
        }),
    }
}

fn null_as_empty_usize_vec<'de, D>(deserializer: D) -> Result<Vec<usize>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(Option::<Vec<usize>>::deserialize(deserializer)?.unwrap_or_default())
}

fn default_hc_count() -> usize {
    4
}
fn default_hc_lowrank() -> usize {
    256
}
fn default_full_attention_interval() -> usize {
    4
}
fn default_ple_conv_kernel_size() -> usize {
    4
}
fn default_ngram_size() -> usize {
    3
}
fn default_heads_per_ngram() -> usize {
    8
}
fn default_ngram_vocab_size_base() -> usize {
    10_000_000
}
fn default_make_ngram_divisible() -> usize {
    128
}
fn default_split_ngram_parts() -> usize {
    128
}
fn default_seed() -> u64 {
    1234
}
fn default_indexer_num_heads() -> usize {
    4
}
fn default_indexer_kv_heads() -> usize {
    1
}
fn default_indexer_head_dim() -> usize {
    128
}
fn default_indexer_budget() -> usize {
    2048
}
fn default_indexer_compress_ratio() -> usize {
    4
}
fn default_output_gate_type() -> String {
    "sigmoid".to_owned()
}
fn default_hidden_act() -> String {
    "silu".to_owned()
}
fn default_true() -> bool {
    true
}
fn default_mtp_layers() -> usize {
    1
}
fn default_in_channels() -> usize {
    3
}
fn default_num_pos_embed() -> usize {
    2304
}

#[derive(Debug, Deserialize)]
struct RawVisionConfig {
    model_type: Option<String>,
    depth: usize,
    hidden_size: usize,
    num_heads: usize,
    intermediate_size: usize,
    out_hidden_size: usize,
    patch_size: usize,
    temporal_patch_size: usize,
    spatial_merge_size: usize,
    #[serde(default = "default_in_channels")]
    in_channels: usize,
    #[serde(default = "default_num_pos_embed")]
    num_position_embeddings: usize,
    hidden_act: Option<String>,
    rope_theta: Option<f64>,
    #[serde(default, deserialize_with = "null_as_empty_usize_vec")]
    deepstack_visual_indexes: Vec<usize>,
}

#[derive(Debug, Deserialize)]
struct RawTextConfig {
    model_type: String,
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
    #[serde(rename = "indexer_n_heads", default = "default_indexer_num_heads")]
    indexer_num_heads: usize,
    #[serde(default = "default_indexer_kv_heads")]
    indexer_kv_heads: usize,
    #[serde(default = "default_indexer_head_dim")]
    indexer_head_dim: usize,
    #[serde(default = "default_indexer_budget")]
    indexer_budget: usize,
    #[serde(default = "default_indexer_compress_ratio")]
    indexer_compress_ratio: usize,
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    #[serde(default = "default_true")]
    norm_topk_prob: bool,
    #[serde(default = "default_hc_count")]
    hc_count: usize,
    #[serde(default = "default_hc_lowrank")]
    hc_lowrank: usize,
    #[serde(default, deserialize_with = "null_as_empty_usize_vec")]
    ple_layer_ids: Vec<usize>,
    ple_embed_dim: Option<usize>,
    #[serde(default = "default_ple_conv_kernel_size")]
    ple_conv_kernel_size: usize,
    #[serde(default = "default_ngram_size")]
    ngram_size: usize,
    #[serde(default = "default_heads_per_ngram")]
    heads_per_ngram: usize,
    #[serde(default = "default_ngram_vocab_size_base")]
    ngram_vocab_size_base: usize,
    #[serde(default = "default_make_ngram_divisible")]
    make_ngram_vocab_size_divisible_by: usize,
    #[serde(default = "default_split_ngram_parts")]
    split_ngram_parts: usize,
    #[serde(default = "default_seed")]
    seed: u64,
    ple_storage: Option<Value>,
    #[serde(default = "default_output_gate_type")]
    output_gate_type: String,
    #[serde(default = "default_hidden_act")]
    hidden_act: String,
    rope_parameters: Option<Value>,
    #[serde(default = "default_mtp_layers")]
    mtp_num_hidden_layers: usize,
    #[serde(default)]
    mtp_use_dedicated_embeddings: bool,
    mtp: Option<Value>,
    eos_token_id: Option<Value>,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    attention_bias: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_multimodal_json() -> &'static str {
        r#"{
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "eos_token_id": [248044, 248046],
            "image_token_id": 248056,
            "video_token_id": 248057,
            "vision_start_token_id": 248053,
            "vision_end_token_id": 248054,
            "tie_word_embeddings": false,
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "num_hidden_layers": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "vocab_size": 248320,
                "max_position_embeddings": 1048576,
                "rms_norm_eps": 1e-6,
                "full_attention_interval": 4,
                "layer_types": [
                    "linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention"
                ],
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "indexer_n_heads": 4,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 128,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "norm_topk_prob": true,
                "hc_count": 4,
                "hc_lowrank": 256,
                "ple_layer_ids": [2],
                "ple_embed_dim": 2048,
                "ple_conv_kernel_size": 4,
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "ngram_vocab_size_base": 10000000,
                "make_ngram_vocab_size_divisible_by": 128,
                "split_ngram_parts": 128,
                "seed": 1234,
                "output_gate_type": "sigmoid",
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000000,
                    "partial_rotary_factor": 0.25,
                    "mrope_section": [11, 11, 10],
                    "mrope_interleaved": true
                }
            },
            "vision_config": {
                "model_type": "qwen4_moe_vision",
                "depth": 27,
                "hidden_size": 1152,
                "num_heads": 16,
                "intermediate_size": 4304,
                "out_hidden_size": 2048,
                "patch_size": 16,
                "temporal_patch_size": 2,
                "spatial_merge_size": 2,
                "in_channels": 3,
                "num_position_embeddings": 2304,
                "deepstack_visual_indexes": []
            },
            "quantization": {
                "bits": 4,
                "group_size": 64,
                "mode": "affine",
                "model.language_model.layers.0.self_attn.q_proj": {"bits": 8, "group_size": 128},
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding": {"bits": 4, "group_size": 32},
                "model.language_model.layers.0.linear_attn.in_proj_a": false
            }
        }"#
    }

    #[test]
    fn parses_multimodal_qwen4_config_and_quantization_overrides() {
        let cfg = Qwen4Config::from_json_str(sample_multimodal_json()).expect("valid qwen4 config");
        assert_eq!(cfg.model_type, "qwen4_moe");
        assert_eq!(cfg.text.hidden_size, 2048);
        assert_eq!(cfg.text.hc_hidden_size(), 8192);
        assert_eq!(cfg.text.ngram_heads(), 16);
        assert_eq!(cfg.text.ple_head_dim(), 128);
        assert!(cfg.text.is_ple_layer(1));
        assert_eq!(cfg.text.ple_layer_index(1), Some(0));
        assert!(!cfg.text.is_ple_layer(0));
        assert_eq!(cfg.text.block_topk(), 512);
        assert_eq!(cfg.text.gdn_conv_dim(), 8192);
        assert_eq!(cfg.text.layer_types[3], Qwen4LayerType::QwenSparseAttention);
        assert_eq!(
            cfg.text
                .rope_parameters
                .rotary_dim(cfg.text.head_dim)
                .unwrap(),
            64
        );

        let vis = cfg.vision.as_ref().expect("vision config present");
        assert_eq!(vis.depth, 27);
        assert_eq!(vis.head_dim(), 72);
        assert_eq!(vis.patch_dim(), Some(1536));
        assert_eq!(vis.pos_grid_side(), 48);

        let q = cfg.quantization.as_ref().expect("quantization present");
        assert_eq!(q.bits, 4);
        assert_eq!(q.group_size, 64);
        let g128 = q
            .resolve_module("layers.0.self_attn.q_proj")
            .expect("override found");
        assert_eq!(g128.bits, 8);
        assert_eq!(g128.group_size, 128);
        let ple_g32 = q
            .resolve_module("language_model.model.layers.1.ple.ple_embedding.ngram_embedding")
            .expect("PLE override found");
        assert_eq!(ple_g32.bits, 4);
        assert_eq!(ple_g32.group_size, 32);
        assert!(q.resolve_module("layers.0.linear_attn.in_proj_a").is_none());
        let default_layer = q
            .resolve_module("layers.2.mlp.switch_mlp.gate_proj")
            .expect("default fallback");
        assert_eq!(default_layer.bits, 4);
        assert_eq!(default_layer.group_size, 64);
    }

    #[test]
    fn parses_text_only_and_indexed_attention_alias() {
        let raw = r#"{
            "model_type": "qwen4_moe_text",
            "hidden_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": 1024,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-6,
            "layer_types": ["linear_attention", "indexed_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "linear_conv_kernel_dim": 4,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "rope_parameters": {
                "type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.5,
                "mrope_section": [6, 5, 5]
            }
        }"#;
        let cfg = Qwen4Config::from_json_str(raw).expect("valid text-only qwen4");
        assert!(cfg.vision.is_none());
        assert_eq!(cfg.text.layer_types[1], Qwen4LayerType::QwenSparseAttention);
        assert_eq!(cfg.text.rope_parameters.rotary_dim(64).unwrap(), 32);
    }

    #[test]
    fn rejects_invalid_configs_negative_controls() {
        // 1. Unsupported model_type
        assert!(Qwen4Config::from_json_str(
            &sample_multimodal_json().replace("\"qwen4_moe\"", "\"qwen3_5_moe\"")
        )
        .is_err());

        // 2. PLE on a full_attention layer (layer 4 is 1-indexed QSA)
        assert!(Qwen4Config::from_json_str(
            &sample_multimodal_json().replace("\"ple_layer_ids\": [2]", "\"ple_layer_ids\": [4]")
        )
        .is_err());

        // 3. hc_count <= 1
        assert!(Qwen4Config::from_json_str(
            &sample_multimodal_json().replace("\"hc_count\": 4", "\"hc_count\": 1")
        )
        .is_err());

        // 4. Unsupported group_size (16)
        assert!(Qwen4Config::from_json_str(
            &sample_multimodal_json().replace("\"group_size\": 128", "\"group_size\": 16")
        )
        .is_err());

        // 5. Unsupported bit width (3)
        assert!(Qwen4Config::from_json_str(
            &sample_multimodal_json().replace("\"bits\": 8", "\"bits\": 3")
        )
        .is_err());

        // 6. Non-empty deepstack_visual_indexes
        assert!(
            Qwen4Config::from_json_str(&sample_multimodal_json().replace(
                "\"deepstack_visual_indexes\": []",
                "\"deepstack_visual_indexes\": [8, 16]"
            ))
            .is_err()
        );

        // 7. indexer_budget not divisible by indexer_compress_ratio
        assert!(Qwen4Config::from_json_str(
            &sample_multimodal_json()
                .replace("\"indexer_budget\": 2048", "\"indexer_budget\": 2050")
        )
        .is_err());

        // 8. Missing eos_token_id when PLE is enabled
        assert!(Qwen4Config::from_json_str(
            &sample_multimodal_json().replace("\"eos_token_id\": [248044, 248046],", "")
        )
        .is_err());
    }
}
