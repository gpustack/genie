#![forbid(unsafe_code)]

//! Configuration schema and strict validation for `qwen4_moe` (`Qwen4-35B-A3B`)
//! multimodal and text-only checkpoints.

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;

use blocks::gguf::{
    GgufFile, GgufMetadataArray, GgufMetadataValue, GgufShardSet, MmprojHeaderMetadata,
};
use serde::Deserialize;
use serde_json::Value;

/// Top-level Hugging Face `model_type` for multimodal Qwen4 MoE checkpoints.
pub const MODEL_TYPE: &str = "qwen4_moe";

/// Text-backbone `model_type` for `text_config` and text-only checkpoints.
pub const TEXT_MODEL_TYPE: &str = "qwen4_moe_text";

/// Vision-tower `model_type` for `vision_config`.
pub const VISION_MODEL_TYPE: &str = "qwen4_moe_vision";

/// Canonical GGUF `general.architecture` identifier for `Qwen3.8-Flash-Next` / `qwen4exp`.
pub const GGUF_ARCHITECTURE: &str = "qwen4exp";

/// Canonical GGUF `clip.projector_type` for Qwen3-VL / Qwen4 `mmproj` vision towers.
pub const QWEN3VL_MERGER_PROJECTOR_TYPE: &str = "qwen3vl_merger";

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
        let expected_from_section = self
            .mrope_section
            .iter()
            .try_fold(0usize, |acc, &s| acc.checked_add(s))
            .and_then(|sum| sum.checked_mul(2))
            .ok_or_else(|| Qwen4ConfigError::Invalid {
                field: "rope_parameters.mrope_section".to_owned(),
                reason: format!("2 * sum({:?}) overflows usize", self.mrope_section),
            })?;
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

/// Explicit PLE hash constants parsed from `qwen4exp.ple.*` GGUF metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4GgufPleMetadata {
    /// Odd rolling-XOR multipliers (`qwen4exp.ple.layer_multipliers`, length `ngram_size`).
    pub layer_multipliers: Vec<i64>,
    /// Per-head global row offsets (`qwen4exp.ple.head_offsets`, length `ngram_heads`).
    pub head_offsets: Vec<i64>,
    /// Per-head prime vocabulary sizes (`qwen4exp.ple.head_vocab_sizes`, length `ngram_heads`).
    pub head_vocab_sizes: Vec<i64>,
    /// Primary EOS token ID resetting causal PLE n-grams (`qwen4exp.ple.eos_token_id`).
    pub eos_token_id: u32,
    /// Optional image placeholder token ID substituted for vision embedding positions
    /// (`qwen4exp.ple.image_token_id`, e.g. `248056`; `None` when absent or `0`).
    pub image_token_id: Option<u32>,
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

    /// Construct and validate a [`Qwen4VisionConfig`] from parsed `qwen3vl_merger`
    /// `mmproj` GGUF header metadata and observed patch/position tensor geometry.
    pub fn from_mmproj_metadata(
        metadata: &MmprojHeaderMetadata,
        num_position_embeddings: usize,
        temporal_patch_size: usize,
        in_channels: usize,
    ) -> Result<Self, Qwen4ConfigError> {
        if metadata.projector_type != QWEN3VL_MERGER_PROJECTOR_TYPE {
            return Err(Qwen4ConfigError::Invalid {
                field: "clip.projector_type".to_owned(),
                reason: format!(
                    "expected '{QWEN3VL_MERGER_PROJECTOR_TYPE}', got '{}'",
                    metadata.projector_type
                ),
            });
        }
        if metadata.block_count == 0
            || metadata.embedding_length == 0
            || metadata.head_count == 0
            || !metadata
                .embedding_length
                .is_multiple_of(metadata.head_count)
        {
            return Err(Qwen4ConfigError::Invalid {
                field: "clip.vision".to_owned(),
                reason: "block_count, embedding_length, and head_count must be positive with embedding_length % head_count == 0".to_owned(),
            });
        }
        if metadata.feed_forward_length == 0
            || metadata.projection_dim == 0
            || metadata.patch_size == 0
            || metadata.projector_scale_factor == 0
            || temporal_patch_size == 0
            || in_channels == 0
        {
            return Err(Qwen4ConfigError::Invalid {
                field: "clip.vision".to_owned(),
                reason: "vision geometry dimensions must be non-zero".to_owned(),
            });
        }
        let side = (num_position_embeddings as f64).sqrt().round() as usize;
        if num_position_embeddings == 0 || side * side != num_position_embeddings {
            return Err(Qwen4ConfigError::Invalid {
                field: "v.position_embd.weight".to_owned(),
                reason: format!(
                    "num_position_embeddings must be a positive perfect square, got {num_position_embeddings}"
                ),
            });
        }
        let cfg = Self {
            model_type: VISION_MODEL_TYPE.to_owned(),
            depth: metadata.block_count,
            hidden_size: metadata.embedding_length,
            num_heads: metadata.head_count,
            intermediate_size: metadata.feed_forward_length,
            out_hidden_size: metadata.projection_dim,
            patch_size: metadata.patch_size,
            temporal_patch_size,
            spatial_merge_size: metadata.projector_scale_factor,
            in_channels,
            num_position_embeddings,
            hidden_act: "gelu_pytorch_tanh".to_owned(),
            rope_theta: 10_000.0,
        };
        if cfg.patch_dim().is_none() {
            return Err(Qwen4ConfigError::Invalid {
                field: "clip.vision.patch_size".to_owned(),
                reason: "derived patch_dim overflows usize".to_owned(),
            });
        }
        Ok(cfg)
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
    pub ple_gguf_metadata: Option<Qwen4GgufPleMetadata>,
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
            ple_gguf_metadata: None,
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

    /// Parse and validate a `qwen4exp` GGUF checkpoint from a [`GgufShardSet`].
    pub fn from_gguf_shard_set(shards: &GgufShardSet) -> Result<Self, Qwen4ConfigError> {
        let primary = shards.primary();
        let has_output_weight = shards.tensor("output.weight").is_some();
        let token_embd_rows = shards
            .tensor("token_embd.weight")
            .and_then(|t| t.info.dims.get(1).copied())
            .and_then(|v| usize::try_from(v).ok());
        Self::from_gguf_file_inner(primary, Some(has_output_weight), token_embd_rows)
    }

    /// Parse and validate a `qwen4exp` GGUF checkpoint directly from a primary [`GgufFile`].
    pub fn from_gguf_file(file: &GgufFile) -> Result<Self, Qwen4ConfigError> {
        let has_output_weight = if file.tensors.is_empty() {
            None
        } else {
            Some(file.tensor("output.weight").is_some())
        };
        let token_embd_rows = file
            .tensor("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .and_then(|v| usize::try_from(v).ok());
        Self::from_gguf_file_inner(file, has_output_weight, token_embd_rows)
    }

    fn from_gguf_file_inner(
        file: &GgufFile,
        has_output_weight: Option<bool>,
        token_embd_rows: Option<usize>,
    ) -> Result<Self, Qwen4ConfigError> {
        let arch = gguf_req_str(file, "general.architecture")?;
        if arch != GGUF_ARCHITECTURE {
            return Err(Qwen4ConfigError::Invalid {
                field: "general.architecture".to_owned(),
                reason: format!("expected '{GGUF_ARCHITECTURE}', got '{arch}'"),
            });
        }

        let hidden_size = gguf_req_positive_usize(file, "qwen4exp.embedding_length")?;
        let block_count_all = gguf_req_positive_usize(file, "qwen4exp.block_count")?;
        let nextn_predict_layers =
            gguf_opt_usize(file, "qwen4exp.nextn_predict_layers")?.unwrap_or(0);
        if nextn_predict_layers >= block_count_all {
            return Err(Qwen4ConfigError::Invalid {
                field: "qwen4exp.nextn_predict_layers".to_owned(),
                reason: format!(
                    "nextn_predict_layers ({nextn_predict_layers}) must be < block_count ({block_count_all})"
                ),
            });
        }
        let num_hidden_layers = block_count_all - nextn_predict_layers;
        let max_position_embeddings = gguf_req_positive_usize(file, "qwen4exp.context_length")?;
        let num_attention_heads = gguf_req_positive_usize(file, "qwen4exp.attention.head_count")?;
        let num_key_value_heads = gguf_req_scalar_or_nonzero_array_usize(
            file,
            "qwen4exp.attention.head_count_kv",
            num_hidden_layers,
        )?;
        if !num_attention_heads.is_multiple_of(num_key_value_heads) {
            return Err(Qwen4ConfigError::Invalid {
                field: "qwen4exp.attention.head_count".to_owned(),
                reason: format!(
                    "head_count ({num_attention_heads}) must be divisible by head_count_kv ({num_key_value_heads})"
                ),
            });
        }
        let head_dim = match gguf_opt_usize(file, "qwen4exp.attention.key_length")? {
            Some(v) => v,
            None => hidden_size / num_attention_heads,
        };
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(Qwen4ConfigError::Invalid {
                field: "qwen4exp.attention.key_length".to_owned(),
                reason: format!("expected positive even head_dim, got {head_dim}"),
            });
        }
        if let Some(val_dim) = gguf_opt_usize(file, "qwen4exp.attention.value_length")? {
            if val_dim != head_dim {
                return Err(Qwen4ConfigError::Invalid {
                    field: "qwen4exp.attention.value_length".to_owned(),
                    reason: format!("value_length ({val_dim}) must match key_length ({head_dim})"),
                });
            }
        }
        let rms_norm_eps =
            gguf_req_positive_f32(file, "qwen4exp.attention.layer_norm_rms_epsilon")?;

        let vocab_size = match gguf_opt_usize(file, "qwen4exp.vocab_size")? {
            Some(v) if v > 0 => v,
            Some(_) => {
                return Err(Qwen4ConfigError::Invalid {
                    field: "qwen4exp.vocab_size".to_owned(),
                    reason: "must be positive".to_owned(),
                });
            }
            None => file
                .metadata("tokenizer.ggml.tokens")
                .and_then(GgufMetadataValue::as_string_array)
                .map(|arr| arr.len())
                .filter(|&len| len > 0)
                .or(token_embd_rows.filter(|&r| r > 0))
                .ok_or_else(|| Qwen4ConfigError::MissingField {
                    field: "qwen4exp.vocab_size".to_owned(),
                })?,
        };

        // GDN linear-attention geometry (`qwen4exp.ssm.*`).
        let linear_conv_kernel_dim = gguf_req_positive_usize(file, "qwen4exp.ssm.conv_kernel")?;
        let ssm_inner_size = gguf_req_positive_usize(file, "qwen4exp.ssm.inner_size")?;
        let ssm_state_size = gguf_req_positive_usize(file, "qwen4exp.ssm.state_size")?;
        let linear_num_value_heads = gguf_req_positive_usize(file, "qwen4exp.ssm.time_step_rank")?;
        let linear_num_key_heads = gguf_req_positive_usize(file, "qwen4exp.ssm.group_count")?;
        if !linear_num_value_heads.is_multiple_of(linear_num_key_heads) {
            return Err(Qwen4ConfigError::Invalid {
                field: "qwen4exp.ssm.time_step_rank".to_owned(),
                reason: format!(
                    "time_step_rank ({linear_num_value_heads}) must be divisible by group_count ({linear_num_key_heads})"
                ),
            });
        }
        if !ssm_inner_size.is_multiple_of(linear_num_value_heads) {
            return Err(Qwen4ConfigError::Invalid {
                field: "qwen4exp.ssm.inner_size".to_owned(),
                reason: format!(
                    "inner_size ({ssm_inner_size}) must be divisible by time_step_rank ({linear_num_value_heads})"
                ),
            });
        }
        let linear_value_head_dim = ssm_inner_size / linear_num_value_heads;
        let linear_key_head_dim = ssm_state_size;
        if linear_value_head_dim != linear_key_head_dim {
            return Err(Qwen4ConfigError::Invalid {
                field: "qwen4exp.ssm.inner_size".to_owned(),
                reason: format!(
                    "inner_size / time_step_rank ({linear_value_head_dim}) must match state_size ({linear_key_head_dim})"
                ),
            });
        }

        // Hyper-connection geometry (`qwen4exp.hyper_connection.*`).
        let hc_count = gguf_req_positive_usize(file, "qwen4exp.hyper_connection.count")?;
        if hc_count <= 1 {
            return Err(Qwen4ConfigError::Invalid {
                field: "qwen4exp.hyper_connection.count".to_owned(),
                reason: format!("Qwen4 requires hc_count > 1, got {hc_count}"),
            });
        }
        let hc_lowrank = gguf_req_positive_usize(file, "qwen4exp.hyper_connection.low_rank")?;

        // QSA indexer & compress ratio (`qwen4exp.attention.indexer.*`, `qwen4exp.attention.compress_ratios`).
        let indexer_num_heads =
            gguf_req_positive_usize(file, "qwen4exp.attention.indexer.head_count")?;
        let indexer_head_dim =
            gguf_req_positive_usize(file, "qwen4exp.attention.indexer.key_length")?;
        let indexer_budget = gguf_req_positive_usize(file, "qwen4exp.attention.indexer.top_k")?;
        let compress_ratios = gguf_opt_u64_scalar_or_array(
            file,
            "qwen4exp.attention.compress_ratios",
            block_count_all,
        )?;
        let mut indexer_compress_ratio = 0usize;
        if let Some(ref ratios) = compress_ratios {
            for &raw_r in ratios {
                let r = usize::try_from(raw_r).map_err(|_| Qwen4ConfigError::Invalid {
                    field: "qwen4exp.attention.compress_ratios".to_owned(),
                    reason: "compress ratio overflows usize".to_owned(),
                })?;
                if r == 0 {
                    continue;
                }
                if indexer_compress_ratio != 0 && r != indexer_compress_ratio {
                    return Err(Qwen4ConfigError::Invalid {
                        field: "qwen4exp.attention.compress_ratios".to_owned(),
                        reason: format!(
                            "QSA layers must share one compress ratio, got {indexer_compress_ratio} and {r}"
                        ),
                    });
                }
                indexer_compress_ratio = r;
            }
        }
        if indexer_compress_ratio == 0 {
            indexer_compress_ratio = default_indexer_compress_ratio();
        }
        if indexer_compress_ratio <= 1 || !indexer_budget.is_multiple_of(indexer_compress_ratio) {
            return Err(Qwen4ConfigError::Invalid {
                field: "qwen4exp.attention.compress_ratios".to_owned(),
                reason: format!(
                    "indexer_compress_ratio ({indexer_compress_ratio}) must be > 1 and divide indexer_budget ({indexer_budget})"
                ),
            });
        }

        // Layer schedule (`recurrent_layers` -> `full_attention_interval`, cross-checked against `compress_ratios`).
        let full_attention_interval =
            gguf_opt_usize(file, "qwen4exp.full_attention_interval")?.unwrap_or(4);
        if full_attention_interval == 0 {
            return Err(Qwen4ConfigError::Invalid {
                field: "qwen4exp.full_attention_interval".to_owned(),
                reason: "must be >= 1".to_owned(),
            });
        }
        let recr_flags = gguf_opt_bool_or_int_array(
            file,
            "qwen4exp.attention.recurrent_layers",
            num_hidden_layers,
        )?;
        let layer_types: Vec<Qwen4LayerType> = if let Some(ref flags) = recr_flags {
            flags
                .iter()
                .take(num_hidden_layers)
                .map(|&is_recr| {
                    if is_recr {
                        Qwen4LayerType::LinearAttention
                    } else {
                        Qwen4LayerType::QwenSparseAttention
                    }
                })
                .collect()
        } else if let Some(ref ratios) = compress_ratios {
            ratios
                .iter()
                .take(num_hidden_layers)
                .map(|&r| {
                    if r == 0 {
                        Qwen4LayerType::LinearAttention
                    } else {
                        Qwen4LayerType::QwenSparseAttention
                    }
                })
                .collect()
        } else {
            (0..num_hidden_layers)
                .map(|i| {
                    if (i + 1).is_multiple_of(full_attention_interval) {
                        Qwen4LayerType::QwenSparseAttention
                    } else {
                        Qwen4LayerType::LinearAttention
                    }
                })
                .collect()
        };
        if recr_flags.is_some() {
            if let Some(ref ratios) = compress_ratios {
                if ratios.iter().take(num_hidden_layers).any(|&r| r != 0) {
                    for (i, (&layer_type, &ratio)) in layer_types
                        .iter()
                        .zip(ratios.iter().take(num_hidden_layers))
                        .enumerate()
                    {
                        let is_linear = layer_type == Qwen4LayerType::LinearAttention;
                        let is_zero_ratio = ratio == 0;
                        if is_linear != is_zero_ratio {
                            return Err(Qwen4ConfigError::Invalid {
                                field: "qwen4exp.attention.compress_ratios".to_owned(),
                                reason: format!(
                                    "layer {i} mismatch between recurrent_layers ({layer_type:?}) and compress_ratios ({ratio})"
                                ),
                            });
                        }
                    }
                }
            }
        }

        // MoE geometry (`qwen4exp.expert_*`).
        let num_experts = gguf_req_positive_usize(file, "qwen4exp.expert_count")?;
        let num_experts_per_tok = gguf_req_positive_usize(file, "qwen4exp.expert_used_count")?;
        if num_experts_per_tok > num_experts {
            return Err(Qwen4ConfigError::Invalid {
                field: "qwen4exp.expert_used_count".to_owned(),
                reason: format!(
                    "expert_used_count ({num_experts_per_tok}) > expert_count ({num_experts})"
                ),
            });
        }
        let moe_intermediate_size = gguf_req_scalar_or_nonzero_array_usize(
            file,
            "qwen4exp.expert_feed_forward_length",
            num_hidden_layers,
        )?;
        let shared_expert_intermediate_size =
            match gguf_opt_usize(file, "qwen4exp.expert_shared_feed_forward_length")? {
                Some(v) if v > 0 => v,
                Some(_) => {
                    return Err(Qwen4ConfigError::Invalid {
                        field: "qwen4exp.expert_shared_feed_forward_length".to_owned(),
                        reason: "must be positive".to_owned(),
                    });
                }
                None => gguf_opt_usize(file, "qwen4exp.feed_forward_length")?
                    .filter(|&v| v > 0)
                    .ok_or_else(|| Qwen4ConfigError::MissingField {
                        field: "qwen4exp.expert_shared_feed_forward_length".to_owned(),
                    })?,
            };
        let norm_topk_prob = file
            .metadata_bool("qwen4exp.expert_weights_norm")
            .unwrap_or(true);

        // Interleaved 3D MRoPE (`qwen4exp.rope.*`).
        let rope_theta = match file.metadata("qwen4exp.rope.freq_base") {
            Some(v) => gguf_value_to_f64(v, "qwen4exp.rope.freq_base")?,
            None => 10_000_000.0,
        };
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(Qwen4ConfigError::Invalid {
                field: "qwen4exp.rope.freq_base".to_owned(),
                reason: format!("expected positive finite rope_theta, got {rope_theta}"),
            });
        }
        let raw_sections = gguf_req_usize_array(file, "qwen4exp.rope.dimension_sections", 3)?;
        if raw_sections[3..].iter().any(|&s| s != 0) {
            return Err(Qwen4ConfigError::Invalid {
                field: "qwen4exp.rope.dimension_sections".to_owned(),
                reason: format!(
                    "3D MRoPE requires trailing sections beyond axis 2 to be 0, got {:?}",
                    &raw_sections[3..]
                ),
            });
        }
        let mrope_section = [raw_sections[0], raw_sections[1], raw_sections[2]];
        let rotary_dim_from_sections = mrope_section
            .iter()
            .try_fold(0usize, |acc, &s| acc.checked_add(s))
            .and_then(|sum| sum.checked_mul(2))
            .ok_or_else(|| Qwen4ConfigError::Invalid {
                field: "qwen4exp.rope.dimension_sections".to_owned(),
                reason: format!("2 * sum({mrope_section:?}) overflows usize"),
            })?;
        let rotary_dim = match gguf_opt_usize(file, "qwen4exp.rope.dimension_count")? {
            Some(dim) => dim,
            None => rotary_dim_from_sections,
        };
        let partial_rotary_factor = (rotary_dim as f64) / (head_dim as f64);
        let rope_parameters = Qwen4RopeConfig {
            rope_type: "default".to_owned(),
            rope_theta,
            partial_rotary_factor,
            mrope_section,
            mrope_interleaved: true,
        };
        let validated_rotary_dim = rope_parameters.rotary_dim(head_dim)?;
        if validated_rotary_dim > indexer_head_dim {
            return Err(Qwen4ConfigError::Invalid {
                field: "qwen4exp.attention.indexer.key_length".to_owned(),
                reason: format!(
                    "indexer_head_dim ({indexer_head_dim}) must be >= rotary_dim ({validated_rotary_dim})"
                ),
            });
        }

        // EOS & special token IDs from tokenizer metadata (augmented by `ple.eos_token_id` below).
        let mut eos_token_ids: Vec<u32> = Vec::new();
        for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
            if let Some(id) = gguf_opt_u32(file, key)? {
                if !eos_token_ids.contains(&id) {
                    eos_token_ids.push(id);
                }
            }
        }

        // PLE (`qwen4exp.ple.*` + `qwen4exp.embedding_length_per_layer_input`).
        let mut ple_layer_ids = Vec::new();
        let mut ple_embed_dim = hidden_size;
        let mut ple_conv_kernel_size = default_ple_conv_kernel_size();
        let mut ngram_size = default_ngram_size();
        let mut heads_per_ngram = default_heads_per_ngram();
        let mut ngram_vocab_size_base = default_ngram_vocab_size_base();
        let mut ple_gguf_metadata = None;
        let mut ple_image_token_id_meta = None;

        if file.metadata("qwen4exp.ple.layers").is_some() {
            let zero_based_layers = gguf_req_usize_array(file, "qwen4exp.ple.layers", 0)?;
            if !zero_based_layers.is_empty() {
                if zero_based_layers.len() != 1 {
                    return Err(Qwen4ConfigError::Invalid {
                        field: "qwen4exp.ple.layers".to_owned(),
                        reason: format!(
                            "expected exactly 1 PLE layer in GGUF metadata, got {}",
                            zero_based_layers.len()
                        ),
                    });
                }
                for &il in &zero_based_layers {
                    if il >= num_hidden_layers {
                        return Err(Qwen4ConfigError::Invalid {
                            field: "qwen4exp.ple.layers".to_owned(),
                            reason: format!(
                                "0-indexed PLE layer {il} out of range 0..{num_hidden_layers}"
                            ),
                        });
                    }
                    if layer_types[il] != Qwen4LayerType::LinearAttention {
                        return Err(Qwen4ConfigError::Invalid {
                            field: "qwen4exp.ple.layers".to_owned(),
                            reason: format!(
                                "PLE layer {il} must be a linear_attention layer, got {:?}",
                                layer_types[il]
                            ),
                        });
                    }
                    // `Qwen4TextConfig.ple_layer_ids` uses 1-based layer IDs (matching HF config.json).
                    ple_layer_ids.push(il + 1);
                }
                ple_layer_ids.sort_unstable();
                ple_layer_ids.dedup();

                ngram_size = gguf_req_positive_usize(file, "qwen4exp.ple.ngram_size")?;
                heads_per_ngram = gguf_req_positive_usize(file, "qwen4exp.ple.heads_per_ngram")?;
                ple_conv_kernel_size = gguf_req_positive_usize(file, "qwen4exp.ple.conv_kernel")?;
                if ngram_size < 2 {
                    return Err(Qwen4ConfigError::Invalid {
                        field: "qwen4exp.ple.ngram_size".to_owned(),
                        reason: format!("ngram_size must be >= 2, got {ngram_size}"),
                    });
                }
                let ngram_heads =
                    (ngram_size - 1)
                        .checked_mul(heads_per_ngram)
                        .ok_or_else(|| Qwen4ConfigError::Invalid {
                            field: "qwen4exp.ple.heads_per_ngram".to_owned(),
                            reason: "(ngram_size - 1) * heads_per_ngram overflows usize".to_owned(),
                        })?;
                let ple_head_dim =
                    gguf_req_positive_usize(file, "qwen4exp.embedding_length_per_layer_input")?;
                ple_embed_dim = ple_head_dim.checked_mul(ngram_heads).ok_or_else(|| {
                    Qwen4ConfigError::Invalid {
                        field: "qwen4exp.embedding_length_per_layer_input".to_owned(),
                        reason: "ple_head_dim * ngram_heads overflows usize".to_owned(),
                    }
                })?;

                let ple_eos = gguf_req_u32(file, "qwen4exp.ple.eos_token_id")?;
                // Place `ple.eos_token_id` first so `primary_eos_token_id()` matches it.
                if let Some(pos) = eos_token_ids.iter().position(|&id| id == ple_eos) {
                    eos_token_ids.remove(pos);
                }
                eos_token_ids.insert(0, ple_eos);

                ple_image_token_id_meta =
                    gguf_opt_u32(file, "qwen4exp.ple.image_token_id")?.filter(|&id| id != 0);

                let layer_multipliers =
                    gguf_req_i64_array(file, "qwen4exp.ple.layer_multipliers", ngram_size)?
                        [..ngram_size]
                        .to_vec();
                let head_offsets =
                    gguf_req_i64_array(file, "qwen4exp.ple.head_offsets", ngram_heads)?
                        [..ngram_heads]
                        .to_vec();
                let head_vocab_sizes =
                    gguf_req_i64_array(file, "qwen4exp.ple.head_vocab_sizes", ngram_heads)?
                        [..ngram_heads]
                        .to_vec();

                for h in 0..ngram_heads {
                    let off = head_offsets[h];
                    let sz = head_vocab_sizes[h];
                    if off < 0
                        || sz <= 0
                        || off > i64::from(i32::MAX)
                        || sz > i64::from(i32::MAX)
                        || off.saturating_add(sz) > i64::from(i32::MAX)
                    {
                        return Err(Qwen4ConfigError::Invalid {
                            field: "qwen4exp.ple.head_offsets".to_owned(),
                            reason: format!(
                                "PLE head {h} range [{off}, + {sz}) does not fit positive int32 row index"
                            ),
                        });
                    }
                }
                for a in 0..ngram_heads {
                    let a_start = head_offsets[a];
                    let a_end = a_start + head_vocab_sizes[a];
                    for b in (a + 1)..ngram_heads {
                        let b_start = head_offsets[b];
                        let b_end = b_start + head_vocab_sizes[b];
                        if a_start < b_end && b_start < a_end {
                            return Err(Qwen4ConfigError::Invalid {
                                field: "qwen4exp.ple.head_offsets".to_owned(),
                                reason: format!(
                                    "PLE heads {a} ([{a_start}, {a_end})) and {b} ([{b_start}, {b_end})) have overlapping row ranges"
                                ),
                            });
                        }
                    }
                }

                ngram_vocab_size_base = head_vocab_sizes[0] as usize;
                ple_gguf_metadata = Some(Qwen4GgufPleMetadata {
                    layer_multipliers,
                    head_offsets,
                    head_vocab_sizes,
                    eos_token_id: ple_eos,
                    image_token_id: ple_image_token_id_meta,
                });
            }
        }

        let resolve_tok = |literal: &str| -> Option<u32> {
            file.metadata("tokenizer.ggml.tokens")
                .and_then(GgufMetadataValue::as_string_array)
                .and_then(|tokens| tokens.iter().position(|t| t == literal))
                .and_then(|idx| u32::try_from(idx).ok())
        };
        let image_token_id = ple_image_token_id_meta
            .or_else(|| resolve_tok("<|image_pad|>"))
            .unwrap_or(DEFAULT_IMAGE_TOKEN_ID);
        let video_token_id = resolve_tok("<|video_pad|>").unwrap_or(DEFAULT_VIDEO_TOKEN_ID);
        let vision_start_token_id =
            resolve_tok("<|vision_start|>").unwrap_or(DEFAULT_VISION_START_TOKEN_ID);
        let vision_end_token_id =
            resolve_tok("<|vision_end|>").unwrap_or(DEFAULT_VISION_END_TOKEN_ID);

        let tie_word_embeddings = match has_output_weight {
            Some(has_out) => !has_out,
            None => false,
        };
        let text = Qwen4TextConfig {
            model_type: TEXT_MODEL_TYPE.to_owned(),
            hidden_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            max_position_embeddings,
            rms_norm_eps,
            full_attention_interval,
            layer_types,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_conv_kernel_dim,
            indexer_num_heads,
            indexer_kv_heads: default_indexer_kv_heads(),
            indexer_head_dim,
            indexer_budget,
            indexer_compress_ratio,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            norm_topk_prob,
            hc_count,
            hc_lowrank,
            ple_layer_ids,
            ple_embed_dim,
            ple_conv_kernel_size,
            ngram_size,
            heads_per_ngram,
            ngram_vocab_size_base,
            make_ngram_vocab_size_divisible_by: default_make_ngram_divisible(),
            split_ngram_parts: 1,
            seed: default_seed(),
            ple_storage: None,
            ple_gguf_metadata,
            output_gate_type: OutputGateType::Sigmoid,
            hidden_act: default_hidden_act(),
            rope_parameters,
            mtp: Qwen4MtpConfig {
                num_hidden_layers: nextn_predict_layers,
                use_dedicated_embeddings: false,
                raw_metadata: None,
            },
            eos_token_ids: eos_token_ids.clone(),
            tie_word_embeddings,
            attention_bias: false,
        };

        Ok(Self {
            model_type: MODEL_TYPE.to_owned(),
            text,
            vision: None,
            quantization: None,
            image_token_id,
            video_token_id,
            vision_start_token_id,
            vision_end_token_id,
            eos_token_ids,
            tie_word_embeddings,
        })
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

/// Whether a GGUF `general.architecture` string identifies `qwen4exp`.
pub fn is_qwen4_gguf_architecture(arch: &str) -> bool {
    arch == GGUF_ARCHITECTURE
}

/// Lightweight read-only GGUF v2/v3 header probe confirming `path` is a
/// primary `qwen4exp` backbone shard (`0` payload bytes read, does not require
/// companion shards such as external PLE Shard 2 on disk).
pub fn is_qwen4_gguf_backbone_header(path: impl AsRef<Path>) -> bool {
    let Ok(file) = GgufFile::open(path) else {
        return false;
    };
    let Ok(split_no) = file.split_no() else {
        return false;
    };
    !file.is_ple_only()
        && !file.is_mmproj()
        && !file.is_speculator_draft()
        && file.metadata_str("general.type") != Some("draft")
        && file
            .metadata_str("general.architecture")
            .is_some_and(is_qwen4_gguf_architecture)
        && split_no.unwrap_or(0) == 0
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

fn gguf_req_str<'a>(file: &'a GgufFile, key: &str) -> Result<&'a str, Qwen4ConfigError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Qwen4ConfigError::MissingField {
            field: key.to_owned(),
        })?;
    val.as_str().ok_or_else(|| Qwen4ConfigError::Invalid {
        field: key.to_owned(),
        reason: "expected GGUF string".to_owned(),
    })
}

fn gguf_opt_usize(file: &GgufFile, key: &str) -> Result<Option<usize>, Qwen4ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    val.as_usize()
        .map(Some)
        .ok_or_else(|| Qwen4ConfigError::Invalid {
            field: key.to_owned(),
            reason: "expected non-negative integer".to_owned(),
        })
}

fn gguf_req_positive_usize(file: &GgufFile, key: &str) -> Result<usize, Qwen4ConfigError> {
    let val = gguf_opt_usize(file, key)?.ok_or_else(|| Qwen4ConfigError::MissingField {
        field: key.to_owned(),
    })?;
    if val == 0 {
        return Err(Qwen4ConfigError::Invalid {
            field: key.to_owned(),
            reason: "must be positive".to_owned(),
        });
    }
    Ok(val)
}

fn gguf_opt_u32(file: &GgufFile, key: &str) -> Result<Option<u32>, Qwen4ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    let raw = val
        .as_u64_lossless()
        .ok_or_else(|| Qwen4ConfigError::Invalid {
            field: key.to_owned(),
            reason: "expected non-negative integer".to_owned(),
        })?;
    let id = u32::try_from(raw).map_err(|_| Qwen4ConfigError::Invalid {
        field: key.to_owned(),
        reason: format!("value {raw} exceeds u32::MAX"),
    })?;
    Ok(Some(id))
}

fn gguf_req_u32(file: &GgufFile, key: &str) -> Result<u32, Qwen4ConfigError> {
    gguf_opt_u32(file, key)?.ok_or_else(|| Qwen4ConfigError::MissingField {
        field: key.to_owned(),
    })
}

fn gguf_value_to_f64(val: &GgufMetadataValue, key: &str) -> Result<f64, Qwen4ConfigError> {
    match *val {
        GgufMetadataValue::F32(v) => Ok(f64::from(v)),
        GgufMetadataValue::F64(v) => Ok(v),
        _ => val
            .as_u64_lossless()
            .map(|u| u as f64)
            .ok_or_else(|| Qwen4ConfigError::Invalid {
                field: key.to_owned(),
                reason: "expected finite number".to_owned(),
            }),
    }
}

fn gguf_req_positive_f32(file: &GgufFile, key: &str) -> Result<f32, Qwen4ConfigError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Qwen4ConfigError::MissingField {
            field: key.to_owned(),
        })?;
    let num = gguf_value_to_f64(val, key)? as f32;
    if !num.is_finite() || num <= 0.0 {
        return Err(Qwen4ConfigError::Invalid {
            field: key.to_owned(),
            reason: format!("expected positive finite float, got {num}"),
        });
    }
    Ok(num)
}

fn gguf_array_to_u64_vec(arr: &GgufMetadataArray, key: &str) -> Result<Vec<u64>, Qwen4ConfigError> {
    let bad = |reason: &str| Qwen4ConfigError::Invalid {
        field: key.to_owned(),
        reason: reason.to_owned(),
    };
    match arr {
        GgufMetadataArray::U8(v) => Ok(v.iter().map(|&x| u64::from(x)).collect()),
        GgufMetadataArray::U16(v) => Ok(v.iter().map(|&x| u64::from(x)).collect()),
        GgufMetadataArray::U32(v) => Ok(v.iter().map(|&x| u64::from(x)).collect()),
        GgufMetadataArray::U64(v) => Ok(v.clone()),
        GgufMetadataArray::I8(v) => v
            .iter()
            .map(|&x| u64::try_from(x).map_err(|_| bad("negative entry in unsigned array")))
            .collect(),
        GgufMetadataArray::I16(v) => v
            .iter()
            .map(|&x| u64::try_from(x).map_err(|_| bad("negative entry in unsigned array")))
            .collect(),
        GgufMetadataArray::I32(v) => v
            .iter()
            .map(|&x| u64::try_from(x).map_err(|_| bad("negative entry in unsigned array")))
            .collect(),
        GgufMetadataArray::I64(v) => v
            .iter()
            .map(|&x| u64::try_from(x).map_err(|_| bad("negative entry in unsigned array")))
            .collect(),
        _ => Err(bad("expected integer array")),
    }
}

fn gguf_req_usize_array(
    file: &GgufFile,
    key: &str,
    min_len: usize,
) -> Result<Vec<usize>, Qwen4ConfigError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Qwen4ConfigError::MissingField {
            field: key.to_owned(),
        })?;
    let arr = val.as_array().ok_or_else(|| Qwen4ConfigError::Invalid {
        field: key.to_owned(),
        reason: "expected integer array".to_owned(),
    })?;
    let u64s = gguf_array_to_u64_vec(arr, key)?;
    if u64s.len() < min_len {
        return Err(Qwen4ConfigError::Invalid {
            field: key.to_owned(),
            reason: format!("expected at least {min_len} entries, got {}", u64s.len()),
        });
    }
    u64s.into_iter()
        .map(|x| {
            usize::try_from(x).map_err(|_| Qwen4ConfigError::Invalid {
                field: key.to_owned(),
                reason: "entry overflows usize".to_owned(),
            })
        })
        .collect()
}

fn gguf_req_i64_array(
    file: &GgufFile,
    key: &str,
    min_len: usize,
) -> Result<Vec<i64>, Qwen4ConfigError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| Qwen4ConfigError::MissingField {
            field: key.to_owned(),
        })?;
    let arr = val.as_array().ok_or_else(|| Qwen4ConfigError::Invalid {
        field: key.to_owned(),
        reason: "expected integer array".to_owned(),
    })?;
    let out: Vec<i64> = match arr {
        GgufMetadataArray::I64(v) => v.clone(),
        GgufMetadataArray::U64(v) => v
            .iter()
            .map(|&x| {
                i64::try_from(x).map_err(|_| Qwen4ConfigError::Invalid {
                    field: key.to_owned(),
                    reason: format!("entry {x} overflows i64"),
                })
            })
            .collect::<Result<Vec<_>, _>>()?,
        GgufMetadataArray::I32(v) => v.iter().map(|&x| i64::from(x)).collect(),
        GgufMetadataArray::U32(v) => v.iter().map(|&x| i64::from(x)).collect(),
        GgufMetadataArray::I16(v) => v.iter().map(|&x| i64::from(x)).collect(),
        GgufMetadataArray::U16(v) => v.iter().map(|&x| i64::from(x)).collect(),
        GgufMetadataArray::I8(v) => v.iter().map(|&x| i64::from(x)).collect(),
        GgufMetadataArray::U8(v) => v.iter().map(|&x| i64::from(x)).collect(),
        _ => {
            return Err(Qwen4ConfigError::Invalid {
                field: key.to_owned(),
                reason: "expected integer array".to_owned(),
            });
        }
    };
    if out.len() < min_len {
        return Err(Qwen4ConfigError::Invalid {
            field: key.to_owned(),
            reason: format!("expected at least {min_len} entries, got {}", out.len()),
        });
    }
    Ok(out)
}

fn gguf_opt_u64_scalar_or_array(
    file: &GgufFile,
    key: &str,
    expected_len: usize,
) -> Result<Option<Vec<u64>>, Qwen4ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    if let Some(scalar) = val.as_u64_lossless() {
        return Ok(Some(vec![scalar; expected_len]));
    }
    let arr = val.as_array().ok_or_else(|| Qwen4ConfigError::Invalid {
        field: key.to_owned(),
        reason: "expected non-negative integer or integer array".to_owned(),
    })?;
    let out = gguf_array_to_u64_vec(arr, key)?;
    if out.len() < expected_len {
        return Err(Qwen4ConfigError::Invalid {
            field: key.to_owned(),
            reason: format!(
                "expected at least {expected_len} entries, got {}",
                out.len()
            ),
        });
    }
    Ok(Some(out))
}

fn gguf_req_scalar_or_nonzero_array_usize(
    file: &GgufFile,
    key: &str,
    expected_len: usize,
) -> Result<usize, Qwen4ConfigError> {
    let values = gguf_opt_u64_scalar_or_array(file, key, expected_len)?.ok_or_else(|| {
        Qwen4ConfigError::MissingField {
            field: key.to_owned(),
        }
    })?;
    let mut chosen = 0u64;
    for &v in values.iter().take(expected_len) {
        if v == 0 {
            continue;
        }
        if chosen != 0 && v != chosen {
            return Err(Qwen4ConfigError::Invalid {
                field: key.to_owned(),
                reason: format!(
                    "expected uniform non-zero value across layers, got {chosen} and {v}"
                ),
            });
        }
        chosen = v;
    }
    if chosen == 0 {
        return Err(Qwen4ConfigError::Invalid {
            field: key.to_owned(),
            reason: "must contain at least one positive value".to_owned(),
        });
    }
    usize::try_from(chosen).map_err(|_| Qwen4ConfigError::Invalid {
        field: key.to_owned(),
        reason: "value overflows usize".to_owned(),
    })
}

fn gguf_opt_bool_or_int_array(
    file: &GgufFile,
    key: &str,
    min_len: usize,
) -> Result<Option<Vec<bool>>, Qwen4ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    let arr = val.as_array().ok_or_else(|| Qwen4ConfigError::Invalid {
        field: key.to_owned(),
        reason: "expected bool or integer array".to_owned(),
    })?;
    let flags: Vec<bool> = match arr {
        GgufMetadataArray::Bool(v) => v.clone(),
        _ => gguf_array_to_u64_vec(arr, key)?
            .into_iter()
            .map(|x| x != 0)
            .collect(),
    };
    if flags.len() < min_len {
        return Err(Qwen4ConfigError::Invalid {
            field: key.to_owned(),
            reason: format!("expected at least {min_len} entries, got {}", flags.len()),
        });
    }
    Ok(Some(flags))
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

    // -----------------------------------------------------------------------
    // Synthetic GGUF v3 writer helpers for `qwen4exp.*` config tests
    // -----------------------------------------------------------------------

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    enum TestGgufKv {
        Str(&'static str, String),
        U32(&'static str, u32),
        I32(&'static str, i32),
        U64(&'static str, u64),
        F32(&'static str, f32),
        Bool(&'static str, bool),
        U32Arr(&'static str, Vec<u32>),
        U64Arr(&'static str, Vec<u64>),
        I64Arr(&'static str, Vec<i64>),
        BoolArr(&'static str, Vec<bool>),
    }

    fn build_synthetic_gguf(kvs: &[TestGgufKv], tensor_names: &[(&str, Vec<u64>)]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensor_names.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

        for kv in kvs {
            match kv {
                TestGgufKv::Str(k, v) => {
                    push_gguf_str(&mut out, k);
                    out.extend_from_slice(&8u32.to_le_bytes());
                    push_gguf_str(&mut out, v);
                }
                TestGgufKv::U32(k, v) => {
                    push_gguf_str(&mut out, k);
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&v.to_le_bytes());
                }
                TestGgufKv::I32(k, v) => {
                    push_gguf_str(&mut out, k);
                    out.extend_from_slice(&5u32.to_le_bytes());
                    out.extend_from_slice(&v.to_le_bytes());
                }
                TestGgufKv::U64(k, v) => {
                    push_gguf_str(&mut out, k);
                    out.extend_from_slice(&10u32.to_le_bytes());
                    out.extend_from_slice(&v.to_le_bytes());
                }
                TestGgufKv::F32(k, v) => {
                    push_gguf_str(&mut out, k);
                    out.extend_from_slice(&6u32.to_le_bytes());
                    out.extend_from_slice(&v.to_le_bytes());
                }
                TestGgufKv::Bool(k, v) => {
                    push_gguf_str(&mut out, k);
                    out.extend_from_slice(&7u32.to_le_bytes());
                    out.push(u8::from(*v));
                }
                TestGgufKv::U32Arr(k, v) => {
                    push_gguf_str(&mut out, k);
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    for x in v {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                TestGgufKv::U64Arr(k, v) => {
                    push_gguf_str(&mut out, k);
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&10u32.to_le_bytes());
                    out.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    for x in v {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                TestGgufKv::I64Arr(k, v) => {
                    push_gguf_str(&mut out, k);
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&11u32.to_le_bytes());
                    out.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    for x in v {
                        out.extend_from_slice(&x.to_le_bytes());
                    }
                }
                TestGgufKv::BoolArr(k, v) => {
                    push_gguf_str(&mut out, k);
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&7u32.to_le_bytes());
                    out.extend_from_slice(&(v.len() as u64).to_le_bytes());
                    for &x in v {
                        out.push(u8::from(x));
                    }
                }
            }
        }

        let mut offset = 0u64;
        for (name, dims) in tensor_names {
            push_gguf_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes()); // F32
            out.extend_from_slice(&offset.to_le_bytes());
            let elems: u64 = dims.iter().product();
            let byte_len = elems * 4;
            offset += byte_len.next_multiple_of(32);
        }

        let pad = (32 - (out.len() % 32)) % 32;
        out.resize(out.len() + pad, 0);
        out.resize(out.len() + offset as usize, 0);
        out
    }

    fn qwen4exp_gguf_kvs(
        layers: u32,
        nextn: u32,
        num_experts: u32,
        ple_image_token_id: Option<u32>,
    ) -> Vec<TestGgufKv> {
        let total_blocks = layers + nextn;
        let compress_ratios: Vec<u32> = (0..total_blocks)
            .map(|i| if i < layers && (i + 1) % 4 != 0 { 0 } else { 4 })
            .collect();
        let recurrent: Vec<bool> = (0..total_blocks)
            .map(|i| i < layers && (i + 1) % 4 != 0)
            .collect();
        let head_vocab_sizes: Vec<u64> = (0..16).map(|h| 10_000_019 + h * 100).collect();
        let mut head_offsets = Vec::with_capacity(16);
        let mut acc = 0u64;
        for &sz in &head_vocab_sizes {
            head_offsets.push(acc);
            acc += sz;
        }
        let mut kvs = vec![
            TestGgufKv::Str("general.architecture", "qwen4exp".to_owned()),
            TestGgufKv::U32("qwen4exp.embedding_length", 2560),
            TestGgufKv::U32("qwen4exp.block_count", total_blocks),
            TestGgufKv::U32("qwen4exp.context_length", 262_144),
            TestGgufKv::U32("qwen4exp.vocab_size", 248_320),
            TestGgufKv::U32("qwen4exp.attention.head_count", 16),
            TestGgufKv::U32("qwen4exp.attention.head_count_kv", 2),
            TestGgufKv::U32("qwen4exp.attention.key_length", 256),
            TestGgufKv::F32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6),
            TestGgufKv::U32("qwen4exp.full_attention_interval", 4),
            TestGgufKv::BoolArr("qwen4exp.attention.recurrent_layers", recurrent),
            TestGgufKv::U32Arr("qwen4exp.attention.compress_ratios", compress_ratios),
            TestGgufKv::U32("qwen4exp.ssm.conv_kernel", 4),
            TestGgufKv::U32("qwen4exp.ssm.inner_size", 4096),
            TestGgufKv::U32("qwen4exp.ssm.state_size", 128),
            TestGgufKv::U32("qwen4exp.ssm.time_step_rank", 32),
            TestGgufKv::U32("qwen4exp.ssm.group_count", 16),
            TestGgufKv::U32("qwen4exp.attention.indexer.head_count", 4),
            TestGgufKv::U32("qwen4exp.attention.indexer.key_length", 128),
            TestGgufKv::U32("qwen4exp.attention.indexer.top_k", 2048),
            TestGgufKv::U32("qwen4exp.expert_count", num_experts),
            TestGgufKv::U32("qwen4exp.expert_used_count", 10),
            TestGgufKv::U32("qwen4exp.expert_feed_forward_length", 640),
            TestGgufKv::U32("qwen4exp.expert_shared_feed_forward_length", 640),
            TestGgufKv::Bool("qwen4exp.expert_weights_norm", true),
            TestGgufKv::U32("qwen4exp.hyper_connection.count", 4),
            TestGgufKv::U32("qwen4exp.hyper_connection.low_rank", 320),
            TestGgufKv::F32("qwen4exp.rope.freq_base", 10_000_000.0),
            TestGgufKv::U32("qwen4exp.rope.dimension_count", 64),
            TestGgufKv::U32Arr("qwen4exp.rope.dimension_sections", vec![11, 11, 10, 0]),
            TestGgufKv::U32Arr("qwen4exp.ple.layers", vec![1]),
            TestGgufKv::U32("qwen4exp.ple.ngram_size", 3),
            TestGgufKv::U32("qwen4exp.ple.heads_per_ngram", 8),
            TestGgufKv::U32("qwen4exp.ple.conv_kernel", 4),
            TestGgufKv::U32("qwen4exp.embedding_length_per_layer_input", 160),
            TestGgufKv::U32("qwen4exp.ple.eos_token_id", 248_046),
            TestGgufKv::U32("tokenizer.ggml.eos_token_id", 248_044),
            TestGgufKv::I64Arr(
                "qwen4exp.ple.layer_multipliers",
                vec![111_111, 222_223, 333_335],
            ),
            TestGgufKv::U64Arr("qwen4exp.ple.head_offsets", head_offsets),
            TestGgufKv::U64Arr("qwen4exp.ple.head_vocab_sizes", head_vocab_sizes),
        ];
        if nextn > 0 {
            kvs.push(TestGgufKv::U32("qwen4exp.nextn_predict_layers", nextn));
        }
        if let Some(img_id) = ple_image_token_id {
            kvs.push(TestGgufKv::U32("qwen4exp.ple.image_token_id", img_id));
        }
        kvs
    }

    #[test]
    fn parses_qwen4exp_gguf_48l_256e_and_512e_and_40l_shard_sets() {
        // 1. 48L, 256 experts (Coder IQ1_M geometry) with explicit ple.image_token_id = 248056
        let bytes_48_256 = build_synthetic_gguf(
            &qwen4exp_gguf_kvs(48, 0, 256, Some(248_056)),
            &[("output.weight", vec![4, 4])],
        );
        let file = GgufFile::from_bytes(&bytes_48_256).expect("parse synthetic GGUF");
        let shards = GgufShardSet::from_files(vec![file], vec![]).expect("shard set");
        let cfg = Qwen4Config::from_gguf_shard_set(&shards).expect("parse qwen4exp 48L/256E");

        assert!(is_qwen4_gguf_architecture("qwen4exp"));
        assert!(!is_qwen4_gguf_architecture("deepseek41"));
        assert_eq!(cfg.text.hidden_size, 2560);
        assert_eq!(cfg.text.num_hidden_layers, 48);
        assert_eq!(cfg.text.num_experts, 256);
        assert_eq!(cfg.text.num_experts_per_tok, 10);
        assert_eq!(cfg.text.moe_intermediate_size, 640);
        assert_eq!(cfg.text.shared_expert_intermediate_size, 640);
        assert_eq!(cfg.text.hc_count, 4);
        assert_eq!(cfg.text.hc_lowrank, 320);
        assert_eq!(cfg.text.indexer_budget, 2048);
        assert_eq!(cfg.text.indexer_compress_ratio, 4);
        assert_eq!(cfg.text.block_topk(), 512);
        assert_eq!(cfg.text.ple_layer_ids, vec![2]); // 0-indexed 1 -> 1-indexed 2
        assert!(cfg.text.is_ple_layer(1));
        assert!(!cfg.text.is_ple_layer(0));
        assert_eq!(cfg.text.ple_head_dim(), 160);
        assert_eq!(cfg.text.ple_embed_dim, 2560);
        assert_eq!(cfg.text.primary_eos_token_id(), Some(248_046));
        assert_eq!(cfg.eos_token_ids, vec![248_046, 248_044]);
        assert_eq!(cfg.image_token_id, 248_056);
        assert!(!cfg.tie_word_embeddings);
        assert_eq!(cfg.text.layer_types.len(), 48);
        assert_eq!(cfg.text.layer_types[0], Qwen4LayerType::LinearAttention);
        assert_eq!(cfg.text.layer_types[3], Qwen4LayerType::QwenSparseAttention);
        assert_eq!(cfg.text.rope_parameters.mrope_section, [11, 11, 10]);
        assert_eq!(
            cfg.text
                .rope_parameters
                .rotary_dim(cfg.text.head_dim)
                .unwrap(),
            64
        );
        let ple_meta = cfg
            .text
            .ple_gguf_metadata
            .as_ref()
            .expect("GGUF PLE metadata");
        assert_eq!(ple_meta.layer_multipliers, vec![111_111, 222_223, 333_335]);
        assert_eq!(ple_meta.head_offsets.len(), 16);
        assert_eq!(ple_meta.head_vocab_sizes.len(), 16);
        assert_eq!(ple_meta.eos_token_id, 248_046);
        assert_eq!(ple_meta.image_token_id, Some(248_056));

        // 2. 48L + 1 MTP layer, 512 experts, absent ple.image_token_id & tied output.weight
        let bytes_48_512 = build_synthetic_gguf(
            &qwen4exp_gguf_kvs(48, 1, 512, None),
            &[("token_embd.weight", vec![4, 4])],
        );
        let cfg_512 = Qwen4Config::from_gguf_file(&GgufFile::from_bytes(&bytes_48_512).unwrap())
            .expect("parse qwen4exp 48L+1MTP/512E");
        assert_eq!(cfg_512.text.num_hidden_layers, 48);
        assert_eq!(cfg_512.text.mtp.num_hidden_layers, 1);
        assert_eq!(cfg_512.text.num_experts, 512);
        assert!(cfg_512.tie_word_embeddings);
        assert_eq!(
            cfg_512
                .text
                .ple_gguf_metadata
                .as_ref()
                .unwrap()
                .image_token_id,
            None
        );
        assert_eq!(cfg_512.image_token_id, DEFAULT_IMAGE_TOKEN_ID);

        // 3. 40L geometry (Qwen4-35B-A3B in GGUF format)
        let bytes_40 = build_synthetic_gguf(
            &qwen4exp_gguf_kvs(40, 0, 256, Some(248_056)),
            &[("output.weight", vec![4, 4])],
        );
        let cfg_40 = Qwen4Config::from_gguf_file(&GgufFile::from_bytes(&bytes_40).unwrap())
            .expect("parse qwen4exp 40L");
        assert_eq!(cfg_40.text.num_hidden_layers, 40);
        assert_eq!(cfg_40.text.layer_types.len(), 40);
    }

    #[test]
    fn rejects_invalid_qwen4exp_gguf_configs() {
        // 1. Wrong general.architecture
        let mut bad_arch = qwen4exp_gguf_kvs(48, 0, 256, Some(248_056));
        bad_arch[0] = TestGgufKv::Str("general.architecture", "deepseek41".to_owned());
        let file = GgufFile::from_bytes(&build_synthetic_gguf(&bad_arch, &[])).unwrap();
        assert!(Qwen4Config::from_gguf_file(&file).is_err());

        // 2. Overlapping PLE head ranges (corrupt metadata)
        let mut overlap = qwen4exp_gguf_kvs(48, 0, 256, Some(248_056));
        for kv in &mut overlap {
            if let TestGgufKv::U64Arr("qwen4exp.ple.head_offsets", offs) = kv {
                offs[1] = 100; // overlaps head 0 [0, 10_000_019)
            }
        }
        let file = GgufFile::from_bytes(&build_synthetic_gguf(&overlap, &[])).unwrap();
        assert!(Qwen4Config::from_gguf_file(&file).is_err());

        // 3. PLE placed on QSA layer (0-indexed layer 3 is full attention)
        let mut ple_on_qsa = qwen4exp_gguf_kvs(48, 0, 256, Some(248_056));
        for kv in &mut ple_on_qsa {
            if let TestGgufKv::U32Arr("qwen4exp.ple.layers", layers) = kv {
                *layers = vec![3];
            }
        }
        let file = GgufFile::from_bytes(&build_synthetic_gguf(&ple_on_qsa, &[])).unwrap();
        assert!(Qwen4Config::from_gguf_file(&file).is_err());

        // 4. hc_count <= 1
        let mut bad_hc = qwen4exp_gguf_kvs(48, 0, 256, Some(248_056));
        for kv in &mut bad_hc {
            if let TestGgufKv::U32("qwen4exp.hyper_connection.count", c) = kv {
                *c = 1;
            }
        }
        let file = GgufFile::from_bytes(&build_synthetic_gguf(&bad_hc, &[])).unwrap();
        assert!(Qwen4Config::from_gguf_file(&file).is_err());

        // 5. Non-zero 4th MRoPE section on 3D MRoPE
        let mut bad_mrope_4th = qwen4exp_gguf_kvs(48, 0, 256, Some(248_056));
        for kv in &mut bad_mrope_4th {
            if let TestGgufKv::U32Arr("qwen4exp.rope.dimension_sections", secs) = kv {
                *secs = vec![11, 11, 10, 2];
            }
        }
        let file = GgufFile::from_bytes(&build_synthetic_gguf(&bad_mrope_4th, &[])).unwrap();
        assert!(Qwen4Config::from_gguf_file(&file).is_err());

        // 6. MRoPE section sum * 2 overflow in both GGUF parser and `Qwen4RopeConfig::rotary_dim`
        let mut overflow_mrope = qwen4exp_gguf_kvs(48, 0, 256, Some(248_056));
        for kv in &mut overflow_mrope {
            if let TestGgufKv::U32Arr("qwen4exp.rope.dimension_sections", _) = kv {
                *kv = TestGgufKv::U64Arr(
                    "qwen4exp.rope.dimension_sections",
                    vec![(usize::MAX / 2) as u64, (usize::MAX / 2) as u64, 2, 0],
                );
            }
        }
        let file = GgufFile::from_bytes(&build_synthetic_gguf(&overflow_mrope, &[])).unwrap();
        assert!(Qwen4Config::from_gguf_file(&file).is_err());

        let overflow_rope_cfg = Qwen4RopeConfig {
            mrope_section: [usize::MAX / 2, usize::MAX / 2, 2],
            ..Qwen4RopeConfig::default()
        };
        assert!(overflow_rope_cfg.rotary_dim(256).is_err());

        // 7. `(ngram_size - 1) * heads_per_ngram` overflow on untrusted PLE metadata
        let mut overflow_ngram = qwen4exp_gguf_kvs(48, 0, 256, Some(248_056));
        for kv in &mut overflow_ngram {
            if let TestGgufKv::U32("qwen4exp.ple.ngram_size", _) = kv {
                *kv = TestGgufKv::U64("qwen4exp.ple.ngram_size", (usize::MAX / 2) as u64 + 1);
            } else if let TestGgufKv::U32("qwen4exp.ple.heads_per_ngram", _) = kv {
                *kv = TestGgufKv::U64("qwen4exp.ple.heads_per_ngram", 4);
            }
        }
        let file = GgufFile::from_bytes(&build_synthetic_gguf(&overflow_ngram, &[])).unwrap();
        assert!(Qwen4Config::from_gguf_file(&file).is_err());

        // 8. Mismatch between `recurrent_layers` and `compress_ratios` (QSA layer with ratio 0)
        let mut bad_schedule_qsa = qwen4exp_gguf_kvs(48, 0, 256, Some(248_056));
        for kv in &mut bad_schedule_qsa {
            if let TestGgufKv::U32Arr("qwen4exp.attention.compress_ratios", ratios) = kv {
                ratios[3] = 0; // layer 3 is QSA (`recurrent_layers[3] == false`)
            }
        }
        let file = GgufFile::from_bytes(&build_synthetic_gguf(&bad_schedule_qsa, &[])).unwrap();
        assert!(Qwen4Config::from_gguf_file(&file).is_err());

        // 9. Mismatch between `recurrent_layers` and `compress_ratios` (linear layer with ratio > 0)
        let mut bad_schedule_lin = qwen4exp_gguf_kvs(48, 0, 256, Some(248_056));
        for kv in &mut bad_schedule_lin {
            if let TestGgufKv::U32Arr("qwen4exp.attention.compress_ratios", ratios) = kv {
                ratios[0] = 4; // layer 0 is linear (`recurrent_layers[0] == true`)
            }
        }
        let file = GgufFile::from_bytes(&build_synthetic_gguf(&bad_schedule_lin, &[])).unwrap();
        assert!(Qwen4Config::from_gguf_file(&file).is_err());
    }

    #[test]
    fn is_qwen4_gguf_backbone_header_handles_signed_split_no_and_sidecars() {
        let dir =
            std::env::temp_dir().join(format!("genie_qwen4_header_probe_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let write = |name: &str, bytes: &[u8]| {
            let p = dir.join(name);
            fs::write(&p, bytes).unwrap();
            p
        };

        // Primary qwen4exp shard (implicit split.no = 0).
        let primary = write(
            "primary.gguf",
            &build_synthetic_gguf(
                &[TestGgufKv::Str(
                    "general.architecture",
                    "qwen4exp".to_owned(),
                )],
                &[
                    ("token_embd.weight", vec![4, 4]),
                    ("output.weight", vec![4, 4]),
                ],
            ),
        );
        assert!(is_qwen4_gguf_backbone_header(&primary));

        // Primary qwen4exp shard with explicit signed I32 split.no = 0.
        let primary_i32_zero = write(
            "primary_i32_zero.gguf",
            &build_synthetic_gguf(
                &[
                    TestGgufKv::Str("general.architecture", "qwen4exp".to_owned()),
                    TestGgufKv::I32("split.no", 0),
                ],
                &[
                    ("token_embd.weight", vec![4, 4]),
                    ("output.weight", vec![4, 4]),
                ],
            ),
        );
        assert!(is_qwen4_gguf_backbone_header(&primary_i32_zero));

        // Secondary shard with signed I32 split.no = 1 must be rejected.
        let secondary_i32 = write(
            "secondary_i32.gguf",
            &build_synthetic_gguf(
                &[
                    TestGgufKv::Str("general.architecture", "qwen4exp".to_owned()),
                    TestGgufKv::I32("split.no", 1),
                ],
                &[
                    ("blk.10.attn_q.weight", vec![4, 4]),
                    ("blk.10.attn_k.weight", vec![4, 4]),
                ],
            ),
        );
        assert!(!is_qwen4_gguf_backbone_header(&secondary_i32));

        // Negative signed split.no = -1 must fail closed.
        let negative_split = write(
            "negative_split.gguf",
            &build_synthetic_gguf(
                &[
                    TestGgufKv::Str("general.architecture", "qwen4exp".to_owned()),
                    TestGgufKv::I32("split.no", -1),
                ],
                &[
                    ("token_embd.weight", vec![4, 4]),
                    ("output.weight", vec![4, 4]),
                ],
            ),
        );
        assert!(!is_qwen4_gguf_backbone_header(&negative_split));

        // Standalone PLE-only shard must be rejected.
        let ple_only = write(
            "ple_only.gguf",
            &build_synthetic_gguf(
                &[TestGgufKv::Str(
                    "general.architecture",
                    "qwen4exp".to_owned(),
                )],
                &[("per_layer_token_embd.weight", vec![4, 4])],
            ),
        );
        assert!(!is_qwen4_gguf_backbone_header(&ple_only));

        // mmproj sidecar must be rejected.
        let mmproj = write(
            "mmproj.gguf",
            &build_synthetic_gguf(
                &[
                    TestGgufKv::Str("general.architecture", "qwen4exp".to_owned()),
                    TestGgufKv::Str("general.type", "mmproj".to_owned()),
                ],
                &[
                    ("v.patch_embd.weight", vec![4, 4]),
                    ("mm.0.weight", vec![4, 4]),
                ],
            ),
        );
        assert!(!is_qwen4_gguf_backbone_header(&mmproj));

        // Draft sidecar must be rejected.
        let draft = write(
            "draft.gguf",
            &build_synthetic_gguf(
                &[
                    TestGgufKv::Str("general.architecture", "qwen4exp".to_owned()),
                    TestGgufKv::Str("general.type", "draft".to_owned()),
                ],
                &[
                    ("token_embd.weight", vec![4, 4]),
                    ("output.weight", vec![4, 4]),
                ],
            ),
        );
        assert!(!is_qwen4_gguf_backbone_header(&draft));

        // Non-qwen4exp architecture (deepseek41) must be rejected.
        let ds = write(
            "deepseek41.gguf",
            &build_synthetic_gguf(
                &[TestGgufKv::Str(
                    "general.architecture",
                    "deepseek41".to_owned(),
                )],
                &[
                    ("token_embd.weight", vec![4, 4]),
                    ("output.weight", vec![4, 4]),
                ],
            ),
        );
        assert!(!is_qwen4_gguf_backbone_header(&ds));

        // Truncated header must fail closed.
        let truncated_bytes = build_synthetic_gguf(
            &[
                TestGgufKv::Str("general.architecture", "qwen4exp".to_owned()),
                TestGgufKv::I32("split.no", 1),
            ],
            &[("token_embd.weight", vec![4, 4])],
        );
        let truncated = write(
            "truncated.gguf",
            &truncated_bytes[..truncated_bytes.len() / 2],
        );
        assert!(!is_qwen4_gguf_backbone_header(&truncated));

        let _ = fs::remove_dir_all(&dir);
    }
}
