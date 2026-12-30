#![forbid(unsafe_code)]

//! Configuration and validation for `muse_glimmer` (`Muse-Glimmer-1.5-30B`).
//!
//! Parses Hugging Face `config.json` (`model_type = "muse_glimmer"`,
//! `text_config.model_type = "muse_glimmer_text"`, optional
//! `vision_config.model_type = "muse_glimmer_vision"`) and
//! `generation_config.json`, validating the 3:1 sliding-window / NoPE
//! attention schedule, positive finite scaling and epsilon parameters,
//! untied embeddings, and EOS token invariants (`<|eom|>` `200007` is never
//! an EOS token).

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use blocks::gguf::{
    inspect_mmproj_gguf, GgufError, GgufFile, GgufMetadataArray, GgufMetadataValue, GgufShardSet,
    MmprojHeaderMetadata,
};
use blocks::NormWeightCentering;
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use vision::VisionProcessorConfig;

/// Top-level `model_type` in `config.json`.
pub const MODEL_TYPE: &str = "muse_glimmer";
/// Text backbone `text_config.model_type`.
pub const TEXT_MODEL_TYPE: &str = "muse_glimmer_text";
/// Vision tower `vision_config.model_type`.
pub const VISION_MODEL_TYPE: &str = "muse_glimmer_vision";
/// Canonical Hugging Face architecture class name.
pub const ARCHITECTURE: &str = "MuseGlimmerForConditionalGeneration";
/// GGUF `general.architecture` identifier for Muse-Glimmer 1.5 text backbones.
pub const GGUF_ARCHITECTURE: &str = "muse-glimmer";
/// GGUF `clip.vision.projector_type` identifier for Muse-Glimmer 1.5 `mmproj` files.
pub const GGUF_VISION_PROJECTOR_TYPE: &str = "muse-glimmer-1.5";

/// Default BOS token id (`<|begin_of_text|>`).
pub const DEFAULT_BOS_TOKEN_ID: u32 = 200_000;
/// Default end-of-text EOS token id (`<|end_of_text|>`).
pub const DEFAULT_EOTEXT_TOKEN_ID: u32 = 200_001;
/// Internal end-of-message delimiter (`<|eom|>`) — NOT an EOS token.
pub const EOM_TOKEN_ID: u32 = 200_007;
/// Turn-ending EOS token id (`<|eot|>`).
pub const DEFAULT_EOT_TOKEN_ID: u32 = 200_008;
/// Default padding token id.
pub const DEFAULT_PAD_TOKEN_ID: u32 = 200_018;
/// Default canonical EOS token id list (`[<|end_of_text|>, <|eot|>]`).
pub const DEFAULT_EOS_TOKEN_IDS: [u32; 2] = [DEFAULT_EOTEXT_TOKEN_ID, DEFAULT_EOT_TOKEN_ID];

/// Default image patch placeholder token id (`<|patch|>`).
pub const DEFAULT_IMAGE_TOKEN_ID: u32 = 200_092;
/// Default video placeholder token id (`<|video|>`).
pub const DEFAULT_VIDEO_TOKEN_ID: u32 = 200_091;

/// Default RoPE base theta for sliding-window text layers.
pub const DEFAULT_TEXT_ROPE_THETA: f32 = 500_000.0;
/// Default RoPE base theta for 2D axial vision layers.
pub const DEFAULT_VISION_ROPE_THETA: f32 = 10_000.0;
/// Default pre-norm and input token RMSNorm epsilon.
pub const DEFAULT_RMS_NORM_EPS: f32 = 1e-5;
/// Default post-attention and post-FFN RMSNorm epsilon.
pub const DEFAULT_POST_NORM_EPS: f32 = 1e-8;
/// Default query-only QK-norm multiplier (`qk_scale_factor`).
pub const DEFAULT_QK_SCALE_FACTOR: f32 = 3.87;
/// Default pre-softcap logit multiplier (`1 / sqrt(26)`).
pub const DEFAULT_OUTPUT_MULTIPLIER: f32 = 0.196_116_13;
/// Default final logit tanh softcap (`20.0`).
pub const DEFAULT_FINAL_LOGIT_SOFTCAPPING: f32 = 20.0;
/// Default ViT LayerNorm epsilon.
pub const DEFAULT_VISION_LAYER_NORM_EPS: f32 = 1e-5;
/// Default affine MLX quantization group size.
pub const QUANT_GROUP_64: usize = 64;
/// Supported MLX quantization mode.
pub const QUANT_MODE: &str = "affine";

/// Configuration loading and validation errors.
#[derive(Debug)]
pub enum MuseGlimmerConfigError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Json {
        path: PathBuf,
        source: serde_json::Error,
    },
    Gguf(GgufError),
    UnsupportedGgufArchitecture(String),
    MissingGgufMetadata(&'static str),
    Invalid(String),
}

impl fmt::Display for MuseGlimmerConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(f, "failed reading '{}': {source}", path.display())
            }
            Self::Json { path, source } => {
                write!(f, "failed parsing JSON '{}': {source}", path.display())
            }
            Self::Gguf(err) => write!(f, "failed parsing muse_glimmer GGUF metadata: {err}"),
            Self::UnsupportedGgufArchitecture(arch) => write!(
                f,
                "unsupported GGUF general.architecture '{arch}'; expected '{GGUF_ARCHITECTURE}'"
            ),
            Self::MissingGgufMetadata(key) => {
                write!(f, "missing required GGUF metadata key '{key}'")
            }
            Self::Invalid(msg) => write!(f, "invalid muse_glimmer config: {msg}"),
        }
    }
}

impl std::error::Error for MuseGlimmerConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Json { source, .. } => Some(source),
            Self::Gguf(err) => Some(err),
            Self::UnsupportedGgufArchitecture(_)
            | Self::MissingGgufMetadata(_)
            | Self::Invalid(_) => None,
        }
    }
}

impl From<GgufError> for MuseGlimmerConfigError {
    fn from(err: GgufError) -> Self {
        Self::Gguf(err)
    }
}

/// Decoder layer attention kind in `text_config.layer_types`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MuseGlimmerLayerType {
    /// Local sliding-window attention with NeoX RoPE (`sliding_window = 2048`).
    SlidingAttention,
    /// Global causal full attention with NoPE (`layer_rope_theta = 0`).
    FullAttention,
}

/// Vision encoder layer attention kind in `vision_config.layer_types`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MuseGlimmerVisionLayerType {
    /// Local 2D spatial window attention (`window_size = pos_emb_height * patch_size`).
    WindowAttention,
    /// Full per-frame bidirectional attention.
    FullAttention,
}

/// Rotary embedding parameters nested under `rope_parameters`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MuseGlimmerRopeConfig {
    #[serde(default = "default_text_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
}

fn default_text_rope_theta() -> f32 {
    DEFAULT_TEXT_ROPE_THETA
}

fn default_rope_type() -> String {
    "default".to_string()
}

/// Per-module MLX quantization override entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MuseGlimmerModuleQuantization {
    pub bits: usize,
    #[serde(default = "default_quant_group_size")]
    pub group_size: usize,
}

fn default_quant_group_size() -> usize {
    QUANT_GROUP_64
}

/// Top-level `quantization` dictionary emitted by MLX / Genie converters.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MuseGlimmerQuantizationConfig {
    pub group_size: usize,
    pub bits: usize,
    pub mode: String,
    /// Per-tensor/module overrides keyed by HF tensor prefix (`None` means unquantized BF16/F32).
    pub overrides: BTreeMap<String, Option<MuseGlimmerModuleQuantization>>,
}

impl MuseGlimmerQuantizationConfig {
    fn from_json(value: &JsonValue) -> Result<Self, MuseGlimmerConfigError> {
        let map = value.as_object().ok_or_else(|| {
            MuseGlimmerConfigError::Invalid("quantization must be a JSON object".into())
        })?;
        let group_size = map
            .get("group_size")
            .and_then(JsonValue::as_u64)
            .map(|v| v as usize)
            .unwrap_or(QUANT_GROUP_64);
        let bits = map
            .get("bits")
            .and_then(JsonValue::as_u64)
            .map(|v| v as usize)
            .unwrap_or(4);
        let mode = map
            .get("mode")
            .and_then(JsonValue::as_str)
            .unwrap_or(QUANT_MODE)
            .to_string();

        if mode != QUANT_MODE {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "unsupported quantization.mode '{mode}'; expected '{QUANT_MODE}'"
            )));
        }
        if group_size != QUANT_GROUP_64 {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "unsupported quantization.group_size {group_size}; expected {QUANT_GROUP_64}"
            )));
        }
        if !matches!(bits, 4 | 5 | 6 | 8) {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "unsupported quantization.bits {bits}; expected one of 4, 5, 6, 8"
            )));
        }

        let mut overrides = BTreeMap::new();
        for (k, v) in map {
            if matches!(k.as_str(), "group_size" | "bits" | "mode") {
                continue;
            }
            if v.is_boolean() && v.as_bool() == Some(false) {
                overrides.insert(k.clone(), None);
            } else if let Some(obj) = v.as_object() {
                let ov_bits = obj
                    .get("bits")
                    .and_then(JsonValue::as_u64)
                    .map(|n| n as usize)
                    .unwrap_or(bits);
                let ov_group = obj
                    .get("group_size")
                    .and_then(JsonValue::as_u64)
                    .map(|n| n as usize)
                    .unwrap_or(group_size);
                if !matches!(ov_bits, 4 | 5 | 6 | 8) || ov_group != QUANT_GROUP_64 {
                    return Err(MuseGlimmerConfigError::Invalid(format!(
                        "unsupported quantization override for '{k}': bits={ov_bits}, group_size={ov_group}"
                    )));
                }
                overrides.insert(
                    k.clone(),
                    Some(MuseGlimmerModuleQuantization {
                        bits: ov_bits,
                        group_size: ov_group,
                    }),
                );
            } else {
                return Err(MuseGlimmerConfigError::Invalid(format!(
                    "quantization override '{k}' must be false or an object, got {v}"
                )));
            }
        }

        Ok(Self {
            group_size,
            bits,
            mode,
            overrides,
        })
    }
}

/// Deserializer helper for HF `eos_token_id` which may be a single integer or a list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EosTokenIds {
    Single(u32),
    Multiple(Vec<u32>),
}

impl EosTokenIds {
    pub fn to_vec(&self) -> Vec<u32> {
        match self {
            Self::Single(id) => vec![*id],
            Self::Multiple(ids) => ids.clone(),
        }
    }
}

/// `generation_config.json` parameters for `muse_glimmer`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MuseGlimmerGenerationConfig {
    #[serde(default = "default_bos_opt")]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub eos_token_id: Option<EosTokenIds>,
    #[serde(default = "default_pad_opt")]
    pub pad_token_id: Option<u32>,
    #[serde(default)]
    pub do_sample: Option<bool>,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
}

fn default_bos_opt() -> Option<u32> {
    Some(DEFAULT_BOS_TOKEN_ID)
}

fn default_pad_opt() -> Option<u32> {
    Some(DEFAULT_PAD_TOKEN_ID)
}

fn default_temperature() -> f32 {
    1.0
}

fn default_top_p() -> f32 {
    0.95
}

fn default_top_k() -> usize {
    64
}

impl Default for MuseGlimmerGenerationConfig {
    fn default() -> Self {
        Self {
            bos_token_id: Some(DEFAULT_BOS_TOKEN_ID),
            eos_token_id: Some(EosTokenIds::Multiple(DEFAULT_EOS_TOKEN_IDS.to_vec())),
            pad_token_id: Some(DEFAULT_PAD_TOKEN_ID),
            do_sample: Some(true),
            temperature: default_temperature(),
            top_p: default_top_p(),
            top_k: default_top_k(),
        }
    }
}

impl MuseGlimmerGenerationConfig {
    /// Load `generation_config.json` from `dir` if present, otherwise return defaults.
    pub fn from_dir(dir: &Path) -> Result<Self, MuseGlimmerConfigError> {
        let path = dir.join("generation_config.json");
        if !path.is_file() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(&path).map_err(|source| MuseGlimmerConfigError::Io {
            path: path.clone(),
            source,
        })?;
        let parsed: Self = serde_json::from_str(&raw)
            .map_err(|source| MuseGlimmerConfigError::Json { path, source })?;
        parsed.validate()?;
        Ok(parsed)
    }

    /// Resolve EOS token ids, defaulting to `[200001, 200008]`.
    pub fn resolved_eos_token_ids(&self) -> Vec<u32> {
        match &self.eos_token_id {
            Some(ids) => {
                let mut out = ids.to_vec();
                out.sort_unstable();
                out.dedup();
                if out.is_empty() {
                    DEFAULT_EOS_TOKEN_IDS.to_vec()
                } else {
                    out
                }
            }
            None => DEFAULT_EOS_TOKEN_IDS.to_vec(),
        }
    }

    /// Validate generation invariants (most importantly that `<|eom|>` `200007` is not EOS).
    pub fn validate(&self) -> Result<(), MuseGlimmerConfigError> {
        let eos = self.resolved_eos_token_ids();
        if eos.contains(&EOM_TOKEN_ID) {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "<|eom|> token {EOM_TOKEN_ID} must not be listed in eos_token_id"
            )));
        }
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "temperature must be finite and >= 0, got {}",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "top_p must be in (0, 1], got {}",
                self.top_p
            )));
        }
        Ok(())
    }
}

/// Validated `text_config` for `muse_glimmer_text`.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseGlimmerTextConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub sliding_window: usize,
    pub layer_types: Vec<MuseGlimmerLayerType>,
    pub layer_rope_theta: Vec<f32>,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub hidden_activation: String,
    pub attention_bias: bool,
    pub tie_word_embeddings: bool,
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: u32,
}

impl MuseGlimmerTextConfig {
    /// Number of local sliding-window attention layers (39 on 30B).
    pub fn local_layer_count(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&k| k == MuseGlimmerLayerType::SlidingAttention)
            .count()
    }

    /// Number of global full-attention NoPE layers (13 on 30B).
    pub fn global_layer_count(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&k| k == MuseGlimmerLayerType::FullAttention)
            .count()
    }

    /// Return the local ring ordinal `0..local_layer_count()` for `layer`, if local.
    pub fn local_ordinal(&self, layer: usize) -> Option<usize> {
        if *self.layer_types.get(layer)? != MuseGlimmerLayerType::SlidingAttention {
            return None;
        }
        Some(
            self.layer_types[..layer]
                .iter()
                .filter(|&&k| k == MuseGlimmerLayerType::SlidingAttention)
                .count(),
        )
    }

    /// Return the global `KvPagePool` ordinal `0..global_layer_count()` for `layer`, if global.
    pub fn global_ordinal(&self, layer: usize) -> Option<usize> {
        if *self.layer_types.get(layer)? != MuseGlimmerLayerType::FullAttention {
            return None;
        }
        Some(
            self.layer_types[..layer]
                .iter()
                .filter(|&&k| k == MuseGlimmerLayerType::FullAttention)
                .count(),
        )
    }

    /// Query projection output width (`num_attention_heads * head_dim`).
    pub const fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    /// Key/Value projection output width (`num_key_value_heads * head_dim`).
    pub const fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    /// GQA repeat ratio (`num_attention_heads / num_key_value_heads`).
    pub const fn gqa_group_size(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }

    /// Standard SDPA scaling factor (`1 / sqrt(head_dim)`).
    pub fn attn_scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }

    /// Validate all structural and numerical invariants of `text_config`.
    pub fn validate(&self) -> Result<(), MuseGlimmerConfigError> {
        if self.model_type != TEXT_MODEL_TYPE {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "text_config.model_type is '{}'; expected '{TEXT_MODEL_TYPE}'",
                self.model_type
            )));
        }
        for (name, val) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
            ("vocab_size", self.vocab_size),
            ("max_position_embeddings", self.max_position_embeddings),
            ("sliding_window", self.sliding_window),
        ] {
            if val == 0 {
                return Err(MuseGlimmerConfigError::Invalid(format!(
                    "text_config.{name} must be > 0"
                )));
            }
        }
        if !self
            .num_attention_heads
            .is_multiple_of(self.num_key_value_heads)
        {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "text_config.num_attention_heads ({}) must be divisible by num_key_value_heads ({})",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        if self.head_dim > 256 || !self.head_dim.is_multiple_of(32) {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "text_config.head_dim ({}) must be a multiple of 32 in 32..=256",
                self.head_dim
            )));
        }
        if self.tie_word_embeddings {
            return Err(MuseGlimmerConfigError::Invalid(
                "muse_glimmer requires text_config.tie_word_embeddings = false".into(),
            ));
        }
        if self.attention_bias {
            return Err(MuseGlimmerConfigError::Invalid(
                "muse_glimmer does not support text_config.attention_bias = true".into(),
            ));
        }
        if self.hidden_activation != "silu" {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "unsupported text_config.hidden_activation '{}'; expected 'silu'",
                self.hidden_activation
            )));
        }
        if self.layer_types.len() != self.num_hidden_layers {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "text_config.layer_types length ({}) != num_hidden_layers ({})",
                self.layer_types.len(),
                self.num_hidden_layers
            )));
        }
        if self.layer_rope_theta.len() != self.num_hidden_layers {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "text_config.layer_rope_theta length ({}) != num_hidden_layers ({})",
                self.layer_rope_theta.len(),
                self.num_hidden_layers
            )));
        }
        for (idx, (&kind, &theta)) in self
            .layer_types
            .iter()
            .zip(self.layer_rope_theta.iter())
            .enumerate()
        {
            if !theta.is_finite() || theta < 0.0 {
                return Err(MuseGlimmerConfigError::Invalid(format!(
                    "text_config.layer_rope_theta[{idx}] must be finite and >= 0, got {theta}"
                )));
            }
            match kind {
                MuseGlimmerLayerType::FullAttention if theta != 0.0 => {
                    return Err(MuseGlimmerConfigError::Invalid(format!(
                        "text_config.layer_rope_theta[{idx}] must be 0 for full_attention (NoPE), got {theta}"
                    )));
                }
                MuseGlimmerLayerType::SlidingAttention if theta <= 0.0 => {
                    return Err(MuseGlimmerConfigError::Invalid(format!(
                        "text_config.layer_rope_theta[{idx}] must be > 0 for sliding_attention, got {theta}"
                    )));
                }
                _ => {}
            }
        }
        for (name, val) in [
            ("rms_norm_eps", self.rms_norm_eps),
            ("post_norm_eps", self.post_norm_eps),
            ("qk_scale_factor", self.qk_scale_factor),
            ("output_multiplier", self.output_multiplier),
            ("final_logit_softcapping", self.final_logit_softcapping),
            ("rope_theta", self.rope_theta),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(MuseGlimmerConfigError::Invalid(format!(
                    "text_config.{name} must be positive and finite, got {val}"
                )));
            }
        }
        if self.eos_token_ids.contains(&EOM_TOKEN_ID) {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "<|eom|> token {EOM_TOKEN_ID} must not be listed in eos_token_ids"
            )));
        }
        Ok(())
    }
}

/// Validated `vision_config` for `muse_glimmer_vision` (ViT-G/14).
#[derive(Debug, Clone, PartialEq)]
pub struct MuseGlimmerVisionConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub patch_size: usize,
    pub patch_temporal: usize,
    pub merge_size: usize,
    pub pos_emb_height: usize,
    pub pos_emb_width: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f32,
    pub hidden_act: String,
    pub use_ij_pos_encoding: bool,
    pub video_compression_ratio: usize,
    pub rope_theta: f32,
    pub layer_types: Vec<MuseGlimmerVisionLayerType>,
}

impl MuseGlimmerVisionConfig {
    /// Attention head width (`hidden_size / num_attention_heads`, 96 on ViT-G/14).
    pub const fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// Flattened patch input dimension (`patch_temporal * 3 * patch_size * patch_size`, 1176 on ViT-G/14).
    pub const fn patch_input_dim(&self) -> usize {
        self.patch_temporal * 3 * self.patch_size * self.patch_size
    }

    /// Spatial window edge in pixels (`pos_emb_height * patch_size`, 448 on ViT-G/14).
    pub const fn window_size_pixels(&self) -> usize {
        self.pos_emb_height * self.patch_size
    }

    /// Post-`pixel_shuffle` output dimension (`hidden_size * merge_size^2`, 6144 on ViT-G/14).
    pub const fn merged_hidden_size(&self) -> usize {
        self.hidden_size * self.merge_size * self.merge_size
    }

    /// Integer square root of `video_compression_ratio` (`2` for `video_compression_ratio = 4`).
    pub fn video_compression_side(&self) -> usize {
        self.video_compression_ratio.isqrt()
    }

    /// Build a matching `vision::VisionProcessorConfig` for preprocessing.
    pub fn processor_config(&self) -> VisionProcessorConfig {
        const MUSE_GLIMMER_MAX_IMAGE_TOKENS: u64 = 4_096;
        const MUSE_GLIMMER_FRAME_TOKENS: u64 = 256;
        const MUSE_GLIMMER_FPS: f64 = 2.0;
        const MUSE_GLIMMER_MAX_FRAMES: u64 = 600;

        VisionProcessorConfig::with_per_frame_budget(
            self.patch_size as u32,
            self.merge_size as u32,
            self.patch_temporal as u32,
            self.video_compression_ratio as u32,
            MUSE_GLIMMER_MAX_IMAGE_TOKENS,
            MUSE_GLIMMER_FRAME_TOKENS,
            MUSE_GLIMMER_FPS,
            MUSE_GLIMMER_MAX_FRAMES,
        )
    }

    /// Validate all structural and numerical invariants of `vision_config`.
    pub fn validate(&self) -> Result<(), MuseGlimmerConfigError> {
        if self.model_type != VISION_MODEL_TYPE {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "vision_config.model_type is '{}'; expected '{VISION_MODEL_TYPE}'",
                self.model_type
            )));
        }
        for (name, val) in [
            ("hidden_size", self.hidden_size),
            ("intermediate_size", self.intermediate_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("patch_size", self.patch_size),
            ("patch_temporal", self.patch_temporal),
            ("merge_size", self.merge_size),
            ("pos_emb_height", self.pos_emb_height),
            ("pos_emb_width", self.pos_emb_width),
            ("video_compression_ratio", self.video_compression_ratio),
        ] {
            if val == 0 {
                return Err(MuseGlimmerConfigError::Invalid(format!(
                    "vision_config.{name} must be > 0"
                )));
            }
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "vision_config.hidden_size ({}) must be divisible by num_attention_heads ({})",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if !self.head_dim().is_multiple_of(4) {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "vision_config head_dim ({}) must be divisible by 4 for 2D axial RoPE",
                self.head_dim()
            )));
        }
        if self.pos_emb_height != self.pos_emb_width {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "vision_config requires square pos_emb_height ({}) == pos_emb_width ({})",
                self.pos_emb_height, self.pos_emb_width
            )));
        }
        let side = self.video_compression_ratio.isqrt();
        if side * side != self.video_compression_ratio {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "vision_config.video_compression_ratio ({}) must be a perfect square",
                self.video_compression_ratio
            )));
        }
        if self.layer_types.len() != self.num_hidden_layers {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "vision_config.layer_types length ({}) != num_hidden_layers ({})",
                self.layer_types.len(),
                self.num_hidden_layers
            )));
        }
        if !self.layer_norm_eps.is_finite() || self.layer_norm_eps <= 0.0 {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "vision_config.layer_norm_eps must be positive and finite, got {}",
                self.layer_norm_eps
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "vision_config.rope_theta must be positive and finite, got {}",
                self.rope_theta
            )));
        }
        if !matches!(self.hidden_act.as_str(), "gelu" | "gelu_pytorch_tanh") {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "unsupported vision_config.hidden_act '{}'",
                self.hidden_act
            )));
        }
        Ok(())
    }

    /// Construct and validate a [`MuseGlimmerVisionConfig`] (along with
    /// `(out_hidden_size, projector_hidden_size)`) from a `muse-glimmer-1.5`
    /// `mmproj` GGUF v3 file header.
    pub fn from_mmproj_gguf(
        mmproj: &GgufFile,
        expected_text_hidden: usize,
    ) -> Result<(Self, usize, usize), MuseGlimmerConfigError> {
        let path = mmproj.path.as_deref().ok_or_else(|| {
            MuseGlimmerConfigError::Invalid(
                "mmproj GgufFile has no backing path for header inspection".into(),
            )
        })?;
        let meta = inspect_mmproj_gguf(path)?;
        Self::from_mmproj_gguf_with_metadata(mmproj, &meta, expected_text_hidden)
    }

    /// Construct from an already-inspected [`MmprojHeaderMetadata`] + [`GgufFile`].
    pub fn from_mmproj_gguf_with_metadata(
        mmproj: &GgufFile,
        meta: &MmprojHeaderMetadata,
        expected_text_hidden: usize,
    ) -> Result<(Self, usize, usize), MuseGlimmerConfigError> {
        if meta.general_architecture != "clip" {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "mmproj general.architecture is '{}'; expected 'clip'",
                meta.general_architecture
            )));
        }
        if meta.projector_type != GGUF_VISION_PROJECTOR_TYPE {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "mmproj projector_type is '{}'; expected '{GGUF_VISION_PROJECTOR_TYPE}'",
                meta.projector_type
            )));
        }
        if meta.projection_dim != expected_text_hidden {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "mmproj clip.vision.projection_dim ({}) != text hidden_size ({expected_text_hidden})",
                meta.projection_dim
            )));
        }

        for (axis, (&mean, &std)) in meta
            .image_mean
            .iter()
            .zip(meta.image_std.iter())
            .enumerate()
        {
            if (mean - 0.5).abs() > 1e-3 || (std - 0.5).abs() > 1e-3 {
                return Err(MuseGlimmerConfigError::Invalid(format!(
                    "mmproj image normalization channel {axis} expected mean/std ~0.5, got mean={mean}, std={std}"
                )));
            }
        }

        let patch_t0 = mmproj.tensor("v.patch_embd.weight").ok_or_else(|| {
            MuseGlimmerConfigError::Invalid("mmproj missing v.patch_embd.weight".into())
        })?;
        let patch_t1 = mmproj.tensor("v.patch_embd.weight.1").ok_or_else(|| {
            MuseGlimmerConfigError::Invalid("mmproj missing v.patch_embd.weight.1".into())
        })?;
        let expected_patch_dims = [
            meta.patch_size as u64,
            meta.patch_size as u64,
            3u64,
            meta.embedding_length as u64,
        ];
        if patch_t0.dims.as_slice() != expected_patch_dims
            || patch_t1.dims.as_slice() != expected_patch_dims
        {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "mmproj patch_embd dims {:?} / {:?} != expected {expected_patch_dims:?}",
                patch_t0.dims, patch_t1.dims
            )));
        }

        let pos_tensor = mmproj.tensor("v.position_embd.weight").ok_or_else(|| {
            MuseGlimmerConfigError::Invalid("mmproj missing v.position_embd.weight".into())
        })?;
        if pos_tensor.dims.len() != 2 || pos_tensor.dims[0] != meta.embedding_length as u64 {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "mmproj v.position_embd.weight dims {:?} incompatible with hidden_size {}",
                pos_tensor.dims, meta.embedding_length
            )));
        }
        let pos_rows = usize::try_from(pos_tensor.dims[1]).map_err(|_| {
            MuseGlimmerConfigError::Invalid("mmproj position_embd row count overflow".into())
        })?;
        let pos_side = pos_rows.isqrt();
        if pos_side == 0 || pos_side * pos_side != pos_rows {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "mmproj v.position_embd.weight row count {pos_rows} is not a positive perfect square"
            )));
        }

        let merge_size = meta
            .spatial_merge_size
            .unwrap_or(meta.projector_scale_factor);
        let merged_dim = meta
            .embedding_length
            .checked_mul(merge_size)
            .and_then(|v| v.checked_mul(merge_size))
            .ok_or_else(|| MuseGlimmerConfigError::Invalid("mmproj merged_dim overflow".into()))?;

        let mm0 = mmproj
            .tensor("mm.0.weight")
            .ok_or_else(|| MuseGlimmerConfigError::Invalid("mmproj missing mm.0.weight".into()))?;
        let mm1 = mmproj
            .tensor("mm.1.weight")
            .ok_or_else(|| MuseGlimmerConfigError::Invalid("mmproj missing mm.1.weight".into()))?;
        let mm2 = mmproj
            .tensor("mm.2.weight")
            .ok_or_else(|| MuseGlimmerConfigError::Invalid("mmproj missing mm.2.weight".into()))?;
        if mm0.dims.len() != 2 || mm0.dims[0] != merged_dim as u64 {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "mmproj mm.0.weight dims {:?} expected ne0 == merged_hidden_size ({merged_dim})",
                mm0.dims
            )));
        }
        let projector_hidden_size = usize::try_from(mm0.dims[1]).map_err(|_| {
            MuseGlimmerConfigError::Invalid(
                "mmproj mm.0.weight projector_hidden_size overflow".into(),
            )
        })?;
        if mm1.dims.as_slice() != [projector_hidden_size as u64, projector_hidden_size as u64] {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "mmproj mm.1.weight dims {:?} != [{projector_hidden_size}, {projector_hidden_size}]",
                mm1.dims
            )));
        }
        if mm2.dims.as_slice() != [projector_hidden_size as u64, expected_text_hidden as u64] {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "mmproj mm.2.weight dims {:?} != [{projector_hidden_size}, {expected_text_hidden}]",
                mm2.dims
            )));
        }

        let layer_types = (0..meta.block_count)
            .map(|i| {
                if (i + 1).is_multiple_of(4) || i + 1 == meta.block_count {
                    MuseGlimmerVisionLayerType::FullAttention
                } else {
                    MuseGlimmerVisionLayerType::WindowAttention
                }
            })
            .collect();

        let vision_cfg = Self {
            model_type: VISION_MODEL_TYPE.to_string(),
            hidden_size: meta.embedding_length,
            intermediate_size: meta.feed_forward_length,
            num_hidden_layers: meta.block_count,
            num_attention_heads: meta.head_count,
            patch_size: meta.patch_size,
            patch_temporal: 2,
            merge_size,
            pos_emb_height: pos_side,
            pos_emb_width: pos_side,
            max_position_embeddings: pos_rows,
            layer_norm_eps: meta.layer_norm_epsilon,
            hidden_act: "gelu".to_string(),
            use_ij_pos_encoding: true,
            video_compression_ratio: 4,
            rope_theta: DEFAULT_VISION_ROPE_THETA,
            layer_types,
        };
        vision_cfg.validate()?;
        Ok((vision_cfg, merged_dim, projector_hidden_size))
    }
}

/// Top-level validated `muse_glimmer` configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseGlimmerConfig {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub text_config: MuseGlimmerTextConfig,
    pub vision_config: Option<MuseGlimmerVisionConfig>,
    pub generation_config: MuseGlimmerGenerationConfig,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub out_hidden_size: usize,
    pub projector_hidden_size: usize,
    pub projector_hidden_act: String,
    pub quantization: Option<MuseGlimmerQuantizationConfig>,
    pub norm_weight_centering_hint: Option<String>,
}

impl MuseGlimmerConfig {
    /// Load and validate `config.json` (and optional `generation_config.json`) from `dir`.
    pub fn from_dir(dir: &Path) -> Result<Self, MuseGlimmerConfigError> {
        let config_path = dir.join("config.json");
        let raw =
            fs::read_to_string(&config_path).map_err(|source| MuseGlimmerConfigError::Io {
                path: config_path.clone(),
                source,
            })?;
        let gen_cfg = MuseGlimmerGenerationConfig::from_dir(dir)?;
        Self::from_json_str(&raw, Some(gen_cfg), &config_path)
    }

    /// Parse and validate `config.json` from a JSON string.
    pub fn parse_json(json: &str) -> Result<Self, MuseGlimmerConfigError> {
        Self::from_json_str(json, None, Path::new("<memory>"))
    }

    /// Load and validate a `muse-glimmer` configuration directly from a `.gguf`
    /// file or directory (automatically resolving split backbone shards if present).
    pub fn from_gguf_file(path: &Path) -> Result<Self, MuseGlimmerConfigError> {
        let discovered = blocks::gguf::discover_gguf_shards(path)?;
        let shards = GgufShardSet::open_explicit(&discovered.backbone_shards, &[])?;
        Self::from_gguf_shard_set(&shards)
    }

    /// Parse and validate a `muse-glimmer` configuration from an already-indexed
    /// [`GgufShardSet`].
    pub fn from_gguf_shard_set(shards: &GgufShardSet) -> Result<Self, MuseGlimmerConfigError> {
        let arch = shards
            .metadata("general.architecture")
            .and_then(GgufMetadataValue::as_str)
            .ok_or(MuseGlimmerConfigError::MissingGgufMetadata(
                "general.architecture",
            ))?;
        if arch != GGUF_ARCHITECTURE {
            return Err(MuseGlimmerConfigError::UnsupportedGgufArchitecture(
                arch.to_string(),
            ));
        }

        let req_usize = |key: &'static str| -> Result<usize, MuseGlimmerConfigError> {
            shards
                .metadata(key)
                .ok_or(MuseGlimmerConfigError::MissingGgufMetadata(key))?
                .as_usize()
                .ok_or_else(|| {
                    MuseGlimmerConfigError::Invalid(format!(
                        "GGUF metadata '{key}' must be a non-negative integer"
                    ))
                })
        };
        let opt_usize = |key: &str| -> Option<usize> {
            shards.metadata(key).and_then(GgufMetadataValue::as_usize)
        };
        let opt_f32 = |key: &str| -> Option<f32> {
            shards.metadata(key).and_then(|v| match v {
                GgufMetadataValue::F32(x) => Some(*x),
                GgufMetadataValue::F64(x) => Some(*x as f32),
                _ => None,
            })
        };

        let num_hidden_layers = req_usize("muse-glimmer.block_count")?;
        let hidden_size = req_usize("muse-glimmer.embedding_length")?;
        let intermediate_size = req_usize("muse-glimmer.feed_forward_length")?;
        let num_attention_heads = req_usize("muse-glimmer.attention.head_count")?;
        let num_key_value_heads = req_usize("muse-glimmer.attention.head_count_kv")?;
        let sliding_window = req_usize("muse-glimmer.attention.sliding_window")?;
        let max_position_embeddings = opt_usize("muse-glimmer.context_length").unwrap_or(1_048_576);

        let key_length = opt_usize("muse-glimmer.attention.key_length");
        let value_length = opt_usize("muse-glimmer.attention.value_length");
        let head_dim = match (key_length, value_length) {
            (Some(k), Some(v)) if k != v => {
                return Err(MuseGlimmerConfigError::Invalid(format!(
                    "muse-glimmer.attention.key_length ({k}) != value_length ({v})"
                )));
            }
            (Some(k), _) => k,
            (None, Some(v)) => v,
            (None, None) => {
                if num_attention_heads == 0 || !hidden_size.is_multiple_of(num_attention_heads) {
                    return Err(MuseGlimmerConfigError::Invalid(
                        "cannot derive head_dim from hidden_size / head_count".into(),
                    ));
                }
                hidden_size / num_attention_heads
            }
        };

        let rope_theta = opt_f32("muse-glimmer.rope.freq_base_swa")
            .or_else(|| opt_f32("muse-glimmer.rope.freq_base"))
            .unwrap_or(DEFAULT_TEXT_ROPE_THETA);
        let rms_norm_eps = opt_f32("muse-glimmer.attention.layer_norm_rms_epsilon")
            .unwrap_or(DEFAULT_RMS_NORM_EPS);
        let output_multiplier = opt_f32("muse-glimmer.logit_scale").ok_or(
            MuseGlimmerConfigError::MissingGgufMetadata("muse-glimmer.logit_scale"),
        )?;
        let final_logit_softcapping = opt_f32("muse-glimmer.final_logit_softcapping")
            .unwrap_or(DEFAULT_FINAL_LOGIT_SOFTCAPPING);

        let layer_types: Vec<MuseGlimmerLayerType> = match shards
            .metadata("muse-glimmer.attention.sliding_window_pattern")
        {
            Some(GgufMetadataValue::Array(GgufMetadataArray::Bool(flags))) => {
                if flags.len() != num_hidden_layers {
                    return Err(MuseGlimmerConfigError::Invalid(format!(
                            "muse-glimmer.attention.sliding_window_pattern length ({}) != block_count ({num_hidden_layers})",
                            flags.len()
                        )));
                }
                flags
                    .iter()
                    .map(|&is_swa| {
                        if is_swa {
                            MuseGlimmerLayerType::SlidingAttention
                        } else {
                            MuseGlimmerLayerType::FullAttention
                        }
                    })
                    .collect()
            }
            Some(other) => {
                let pattern_n = other.as_usize().ok_or_else(|| {
                        MuseGlimmerConfigError::Invalid(
                            "muse-glimmer.attention.sliding_window_pattern must be bool array or positive integer"
                                .into(),
                        )
                    })?;
                if pattern_n == 0 {
                    return Err(MuseGlimmerConfigError::Invalid(
                        "muse-glimmer.attention.sliding_window_pattern scalar must be > 0".into(),
                    ));
                }
                (0..num_hidden_layers)
                    .map(|l| {
                        if (l % pattern_n) != (pattern_n - 1) {
                            MuseGlimmerLayerType::SlidingAttention
                        } else {
                            MuseGlimmerLayerType::FullAttention
                        }
                    })
                    .collect()
            }
            None => (0..num_hidden_layers)
                .map(|l| {
                    if (l % 4) != 3 {
                        MuseGlimmerLayerType::SlidingAttention
                    } else {
                        MuseGlimmerLayerType::FullAttention
                    }
                })
                .collect(),
        };

        let layer_rope_theta: Vec<f32> = layer_types
            .iter()
            .map(|&kind| match kind {
                MuseGlimmerLayerType::SlidingAttention => rope_theta,
                MuseGlimmerLayerType::FullAttention => 0.0,
            })
            .collect();

        let embed_tensor = shards.tensor("token_embd.weight").ok_or_else(|| {
            MuseGlimmerConfigError::Invalid(
                "GGUF missing required tensor 'token_embd.weight'".into(),
            )
        })?;
        let output_tensor = shards.tensor("output.weight").ok_or_else(|| {
            MuseGlimmerConfigError::Invalid(
                "GGUF missing required untied tensor 'output.weight'".into(),
            )
        })?;

        let tokens_arr = shards
            .metadata("tokenizer.ggml.tokens")
            .and_then(GgufMetadataValue::as_string_array);
        let vocab_size = opt_usize("muse-glimmer.vocab_size")
            .or_else(|| tokens_arr.map(|t| t.len()))
            .or_else(|| {
                embed_tensor
                    .info
                    .dims
                    .get(1)
                    .and_then(|&d| usize::try_from(d).ok())
            })
            .ok_or(MuseGlimmerConfigError::MissingGgufMetadata(
                "tokenizer.ggml.tokens",
            ))?;

        let expected_vocab_dims = [hidden_size as u64, vocab_size as u64];
        if embed_tensor.info.dims.as_slice() != expected_vocab_dims {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "token_embd.weight dims {:?} != [{hidden_size}, {vocab_size}]",
                embed_tensor.info.dims
            )));
        }
        if output_tensor.info.dims.as_slice() != expected_vocab_dims {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "output.weight dims {:?} != [{hidden_size}, {vocab_size}]",
                output_tensor.info.dims
            )));
        }

        let opt_u32 = |key: &str| -> Option<u32> {
            shards
                .metadata(key)
                .and_then(GgufMetadataValue::as_u64_lossless)
                .and_then(|v| u32::try_from(v).ok())
        };
        let bos_token_id = opt_u32("tokenizer.ggml.bos_token_id").unwrap_or(DEFAULT_BOS_TOKEN_ID);
        let pad_token_id =
            opt_u32("tokenizer.ggml.padding_token_id").unwrap_or(DEFAULT_PAD_TOKEN_ID);

        // Merge `eos_token_id` + `eot_token_id` while strictly excluding `<|eom|>` (`200007`).
        let mut eos_token_ids = Vec::new();
        for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
            if let Some(id) = opt_u32(key) {
                if id != EOM_TOKEN_ID && !eos_token_ids.contains(&id) {
                    eos_token_ids.push(id);
                }
            }
        }
        if eos_token_ids.is_empty() {
            eos_token_ids.extend_from_slice(&DEFAULT_EOS_TOKEN_IDS);
        }
        eos_token_ids.sort_unstable();
        eos_token_ids.dedup();

        let lookup_tok_id = |needle: &str| -> Option<u32> {
            tokens_arr.and_then(|arr| {
                arr.iter()
                    .position(|tok| tok == needle)
                    .and_then(|idx| u32::try_from(idx).ok())
            })
        };
        let image_token_id = lookup_tok_id("<|patch|>").unwrap_or(DEFAULT_IMAGE_TOKEN_ID);
        let video_token_id = lookup_tok_id("<|video|>").unwrap_or(DEFAULT_VIDEO_TOKEN_ID);

        let generation_config = MuseGlimmerGenerationConfig {
            bos_token_id: Some(bos_token_id),
            eos_token_id: Some(EosTokenIds::Multiple(eos_token_ids.clone())),
            pad_token_id: Some(pad_token_id),
            ..MuseGlimmerGenerationConfig::default()
        };

        let text_config = MuseGlimmerTextConfig {
            model_type: TEXT_MODEL_TYPE.to_string(),
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            max_position_embeddings,
            sliding_window,
            layer_types,
            layer_rope_theta,
            rope_theta,
            rms_norm_eps,
            post_norm_eps: DEFAULT_POST_NORM_EPS,
            qk_scale_factor: DEFAULT_QK_SCALE_FACTOR,
            output_multiplier,
            final_logit_softcapping,
            hidden_activation: "silu".to_string(),
            attention_bias: false,
            tie_word_embeddings: false,
            bos_token_id,
            eos_token_ids,
            pad_token_id,
        };

        let cfg = Self {
            model_type: MODEL_TYPE.to_string(),
            architectures: vec![ARCHITECTURE.to_string()],
            text_config,
            vision_config: None,
            generation_config,
            image_token_id,
            video_token_id,
            out_hidden_size: 6144,
            projector_hidden_size: 4096,
            projector_hidden_act: "gelu".to_string(),
            quantization: None,
            // All GGUF `muse-glimmer` sandwich norms have `+1.0` pre-folded in file (`load_shift == 0.0`).
            norm_weight_centering_hint: Some("one_centered".to_string()),
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Attach validated `muse-glimmer-1.5` `mmproj` metadata to this GGUF config.
    pub fn apply_mmproj_file(&mut self, mmproj: &GgufFile) -> Result<(), MuseGlimmerConfigError> {
        let (vision_cfg, out_hidden_size, projector_hidden_size) =
            MuseGlimmerVisionConfig::from_mmproj_gguf(mmproj, self.text_config.hidden_size)?;
        self.vision_config = Some(vision_cfg);
        self.out_hidden_size = out_hidden_size;
        self.projector_hidden_size = projector_hidden_size;
        self.projector_hidden_act = "gelu".to_string();
        self.validate()
    }

    fn from_json_str(
        json: &str,
        generation_override: Option<MuseGlimmerGenerationConfig>,
        path: &Path,
    ) -> Result<Self, MuseGlimmerConfigError> {
        let doc: JsonValue =
            serde_json::from_str(json).map_err(|source| MuseGlimmerConfigError::Json {
                path: path.to_path_buf(),
                source,
            })?;
        let root = doc.as_object().ok_or_else(|| {
            MuseGlimmerConfigError::Invalid("config.json must be a JSON object".into())
        })?;

        let model_type = root
            .get("model_type")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| MuseGlimmerConfigError::Invalid("missing model_type".into()))?
            .to_string();
        if model_type != MODEL_TYPE && model_type != TEXT_MODEL_TYPE {
            return Err(MuseGlimmerConfigError::Invalid(format!(
                "model_type is '{model_type}'; expected '{MODEL_TYPE}' or '{TEXT_MODEL_TYPE}'"
            )));
        }

        let architectures: Vec<String> = match root.get("architectures") {
            Some(JsonValue::Array(arr)) => arr
                .iter()
                .filter_map(JsonValue::as_str)
                .map(str::to_string)
                .collect(),
            Some(_) => {
                return Err(MuseGlimmerConfigError::Invalid(
                    "architectures must be an array of strings".into(),
                ));
            }
            None => Vec::new(),
        };

        let text_val = if model_type == TEXT_MODEL_TYPE {
            &doc
        } else {
            root.get("text_config")
                .ok_or_else(|| MuseGlimmerConfigError::Invalid("missing text_config".into()))?
        };
        let raw_text: RawTextConfig =
            serde_json::from_value(text_val.clone()).map_err(|source| {
                MuseGlimmerConfigError::Json {
                    path: path.to_path_buf(),
                    source,
                }
            })?;

        let generation_config = generation_override.unwrap_or_default();
        generation_config.validate()?;

        let text_config = raw_text.into_validated(&generation_config)?;

        let vision_config = match root.get("vision_config") {
            Some(val) if !val.is_null() => {
                let raw_vision: RawVisionConfig =
                    serde_json::from_value(val.clone()).map_err(|source| {
                        MuseGlimmerConfigError::Json {
                            path: path.to_path_buf(),
                            source,
                        }
                    })?;
                let vc = raw_vision.into_validated()?;
                Some(vc)
            }
            _ => None,
        };

        let quantization = match root
            .get("quantization")
            .or_else(|| root.get("quantization_config"))
        {
            Some(val) if !val.is_null() => Some(MuseGlimmerQuantizationConfig::from_json(val)?),
            _ => None,
        };

        let norm_weight_centering_hint = root
            .get("norm_weight_centering")
            .and_then(JsonValue::as_str)
            .map(str::to_string);

        let image_token_id = root
            .get("image_token_id")
            .and_then(JsonValue::as_u64)
            .map(|v| {
                u32::try_from(v).map_err(|_| {
                    MuseGlimmerConfigError::Invalid(format!("image_token_id {v} exceeds u32 range"))
                })
            })
            .transpose()?
            .unwrap_or(DEFAULT_IMAGE_TOKEN_ID);
        let video_token_id = root
            .get("video_token_id")
            .and_then(JsonValue::as_u64)
            .map(|v| {
                u32::try_from(v).map_err(|_| {
                    MuseGlimmerConfigError::Invalid(format!("video_token_id {v} exceeds u32 range"))
                })
            })
            .transpose()?
            .unwrap_or(DEFAULT_VIDEO_TOKEN_ID);

        let default_out_hidden = vision_config
            .as_ref()
            .map_or(6144, MuseGlimmerVisionConfig::merged_hidden_size);
        let out_hidden_size = root
            .get("out_hidden_size")
            .and_then(JsonValue::as_u64)
            .map(|v| {
                usize::try_from(v).map_err(|_| {
                    MuseGlimmerConfigError::Invalid(format!(
                        "out_hidden_size {v} exceeds usize range"
                    ))
                })
            })
            .transpose()?
            .unwrap_or(default_out_hidden);
        let projector_hidden_size = root
            .get("projector_hidden_size")
            .and_then(JsonValue::as_u64)
            .map(|v| {
                usize::try_from(v).map_err(|_| {
                    MuseGlimmerConfigError::Invalid(format!(
                        "projector_hidden_size {v} exceeds usize range"
                    ))
                })
            })
            .transpose()?
            .unwrap_or(4096);
        let projector_hidden_act = root
            .get("projector_hidden_act")
            .and_then(JsonValue::as_str)
            .unwrap_or("gelu")
            .to_string();

        let cfg = Self {
            model_type,
            architectures,
            text_config,
            vision_config,
            generation_config,
            image_token_id,
            video_token_id,
            out_hidden_size,
            projector_hidden_size,
            projector_hidden_act,
            quantization,
            norm_weight_centering_hint,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Structural norm weight centering for the four per-layer sandwich norms.
    ///
    /// - Genie MLX converted checkpoints (`quantization` dict present or
    ///   `norm_weight_centering == "one_centered"`) pre-fold `+1.0` into the
    ///   four per-layer sandwich norms -> [`NormWeightCentering::OneCentered`].
    /// - Raw Hugging Face BF16 checkpoints store zero-centered `w` ->
    ///   [`NormWeightCentering::ZeroCentered`] (`+1.0` added at load time).
    ///
    /// Final `model.language_model.norm.weight` is ALWAYS unshifted (`OneCentered`)
    /// regardless of this value.
    pub fn layer_norm_weight_centering(&self) -> NormWeightCentering {
        if self
            .norm_weight_centering_hint
            .as_deref()
            .is_some_and(|s| s == "one_centered")
            || self.quantization.is_some()
        {
            NormWeightCentering::OneCentered
        } else {
            NormWeightCentering::ZeroCentered
        }
    }

    /// Validate cross-component config invariants.
    pub fn validate(&self) -> Result<(), MuseGlimmerConfigError> {
        self.text_config.validate()?;
        self.generation_config.validate()?;
        if let Some(vision) = &self.vision_config {
            vision.validate()?;
            if self.out_hidden_size != vision.merged_hidden_size() {
                return Err(MuseGlimmerConfigError::Invalid(format!(
                    "out_hidden_size ({}) != vision merged_hidden_size ({})",
                    self.out_hidden_size,
                    vision.merged_hidden_size()
                )));
            }
            if self.projector_hidden_size == 0 {
                return Err(MuseGlimmerConfigError::Invalid(
                    "projector_hidden_size must be > 0".into(),
                ));
            }
            if !matches!(
                self.projector_hidden_act.as_str(),
                "gelu" | "gelu_pytorch_tanh"
            ) {
                return Err(MuseGlimmerConfigError::Invalid(format!(
                    "unsupported projector_hidden_act '{}'",
                    self.projector_hidden_act
                )));
            }
        }
        Ok(())
    }
}

impl std::str::FromStr for MuseGlimmerConfig {
    type Err = MuseGlimmerConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_json(s)
    }
}

/// Return `true` when `dir/config.json` describes a `muse_glimmer` checkpoint.
pub fn is_muse_glimmer_directory(dir: &Path) -> bool {
    let path = dir.join("config.json");
    let Ok(raw) = fs::read_to_string(path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<JsonValue>(&raw) else {
        return false;
    };
    let model_type = val.get("model_type").and_then(JsonValue::as_str);
    if matches!(model_type, Some(MODEL_TYPE) | Some(TEXT_MODEL_TYPE)) {
        return true;
    }
    val.get("architectures")
        .and_then(JsonValue::as_array)
        .is_some_and(|arr| arr.iter().any(|item| item.as_str() == Some(ARCHITECTURE)))
}

/// Return `true` when `path` is a `.gguf` file with `general.architecture == "muse-glimmer"`.
pub fn is_muse_glimmer_gguf_path(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    let is_gguf_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if !is_gguf_ext {
        return false;
    }
    let Ok(file) = GgufFile::open(path) else {
        return false;
    };
    file.metadata_str("general.architecture") == Some(GGUF_ARCHITECTURE)
}

// ---------------------------------------------------------------------------
// Serde wire structs
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct RawTextConfig {
    #[serde(default = "default_text_model_type")]
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    #[serde(default = "default_max_position_embeddings")]
    max_position_embeddings: usize,
    sliding_window: usize,
    layer_types: Option<Vec<MuseGlimmerLayerType>>,
    layer_rope_theta: Option<Vec<f32>>,
    rope_parameters: Option<MuseGlimmerRopeConfig>,
    rope_theta: Option<f32>,
    #[serde(default = "default_rms_norm_eps")]
    rms_norm_eps: f32,
    #[serde(default = "default_post_norm_eps")]
    post_norm_eps: f32,
    #[serde(default = "default_qk_scale_factor")]
    qk_scale_factor: f32,
    #[serde(default = "default_output_multiplier")]
    output_multiplier: f32,
    #[serde(default = "default_final_logit_softcapping")]
    final_logit_softcapping: f32,
    #[serde(default = "default_hidden_activation")]
    hidden_activation: String,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    bos_token_id: Option<u32>,
    #[serde(default)]
    eos_token_id: Option<EosTokenIds>,
    #[serde(default)]
    pad_token_id: Option<u32>,
}

fn default_text_model_type() -> String {
    TEXT_MODEL_TYPE.to_string()
}

fn default_max_position_embeddings() -> usize {
    1_048_576
}

fn default_rms_norm_eps() -> f32 {
    DEFAULT_RMS_NORM_EPS
}

fn default_post_norm_eps() -> f32 {
    DEFAULT_POST_NORM_EPS
}

fn default_qk_scale_factor() -> f32 {
    DEFAULT_QK_SCALE_FACTOR
}

fn default_output_multiplier() -> f32 {
    DEFAULT_OUTPUT_MULTIPLIER
}

fn default_final_logit_softcapping() -> f32 {
    DEFAULT_FINAL_LOGIT_SOFTCAPPING
}

fn default_hidden_activation() -> String {
    "silu".to_string()
}

impl RawTextConfig {
    fn into_validated(
        self,
        gen_cfg: &MuseGlimmerGenerationConfig,
    ) -> Result<MuseGlimmerTextConfig, MuseGlimmerConfigError> {
        let rope_theta = self
            .rope_parameters
            .as_ref()
            .map(|r| r.rope_theta)
            .or(self.rope_theta)
            .unwrap_or(DEFAULT_TEXT_ROPE_THETA);

        let layer_types = match self.layer_types {
            Some(types) => types,
            None => (0..self.num_hidden_layers)
                .map(|i| {
                    if (self.num_hidden_layers - 1 - i).is_multiple_of(4) {
                        MuseGlimmerLayerType::FullAttention
                    } else {
                        MuseGlimmerLayerType::SlidingAttention
                    }
                })
                .collect(),
        };

        let layer_rope_theta = match self.layer_rope_theta {
            Some(thetas) => thetas,
            None => layer_types
                .iter()
                .map(|&kind| match kind {
                    MuseGlimmerLayerType::FullAttention => 0.0,
                    MuseGlimmerLayerType::SlidingAttention => rope_theta,
                })
                .collect(),
        };

        // Merge generation_config EOS ids (which list both 200001 and 200008) with text_config.
        let mut eos_token_ids = gen_cfg.resolved_eos_token_ids();
        if let Some(text_eos) = self.eos_token_id {
            for id in text_eos.to_vec() {
                if !eos_token_ids.contains(&id) {
                    eos_token_ids.push(id);
                }
            }
        }
        eos_token_ids.sort_unstable();
        eos_token_ids.dedup();

        let cfg = MuseGlimmerTextConfig {
            model_type: self.model_type,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_key_value_heads,
            head_dim: self.head_dim,
            vocab_size: self.vocab_size,
            max_position_embeddings: self.max_position_embeddings,
            sliding_window: self.sliding_window,
            layer_types,
            layer_rope_theta,
            rope_theta,
            rms_norm_eps: self.rms_norm_eps,
            post_norm_eps: self.post_norm_eps,
            qk_scale_factor: self.qk_scale_factor,
            output_multiplier: self.output_multiplier,
            final_logit_softcapping: self.final_logit_softcapping,
            hidden_activation: self.hidden_activation,
            attention_bias: self.attention_bias,
            tie_word_embeddings: self.tie_word_embeddings,
            bos_token_id: self
                .bos_token_id
                .or(gen_cfg.bos_token_id)
                .unwrap_or(DEFAULT_BOS_TOKEN_ID),
            eos_token_ids,
            pad_token_id: self
                .pad_token_id
                .or(gen_cfg.pad_token_id)
                .unwrap_or(DEFAULT_PAD_TOKEN_ID),
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

#[derive(Debug, Deserialize)]
struct RawVisionConfig {
    #[serde(default = "default_vision_model_type")]
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    #[serde(default = "default_patch_size")]
    patch_size: usize,
    #[serde(default = "default_patch_temporal")]
    patch_temporal: usize,
    #[serde(default = "default_merge_size")]
    merge_size: usize,
    #[serde(default = "default_pos_emb_side")]
    pos_emb_height: usize,
    #[serde(default = "default_pos_emb_side")]
    pos_emb_width: usize,
    #[serde(default = "default_vision_max_pos")]
    max_position_embeddings: usize,
    #[serde(default = "default_vision_layer_norm_eps")]
    layer_norm_eps: f32,
    #[serde(default = "default_vision_hidden_act")]
    hidden_act: String,
    #[serde(default = "default_true")]
    use_ij_pos_encoding: bool,
    #[serde(default = "default_video_compression_ratio")]
    video_compression_ratio: usize,
    rope_parameters: Option<MuseGlimmerRopeConfig>,
    layer_types: Option<Vec<MuseGlimmerVisionLayerType>>,
}

fn default_vision_model_type() -> String {
    VISION_MODEL_TYPE.to_string()
}

fn default_patch_size() -> usize {
    14
}

fn default_patch_temporal() -> usize {
    2
}

fn default_merge_size() -> usize {
    2
}

fn default_pos_emb_side() -> usize {
    32
}

fn default_vision_max_pos() -> usize {
    1024
}

fn default_vision_layer_norm_eps() -> f32 {
    DEFAULT_VISION_LAYER_NORM_EPS
}

fn default_vision_hidden_act() -> String {
    "gelu".to_string()
}

fn default_true() -> bool {
    true
}

fn default_video_compression_ratio() -> usize {
    4
}

impl RawVisionConfig {
    fn into_validated(self) -> Result<MuseGlimmerVisionConfig, MuseGlimmerConfigError> {
        let rope_theta = self
            .rope_parameters
            .as_ref()
            .map(|r| r.rope_theta)
            .unwrap_or(DEFAULT_VISION_ROPE_THETA);
        let layer_types = match self.layer_types {
            Some(types) => types,
            None => (0..self.num_hidden_layers)
                .map(|i| {
                    if (i + 1).is_multiple_of(4) || i + 1 == self.num_hidden_layers {
                        MuseGlimmerVisionLayerType::FullAttention
                    } else {
                        MuseGlimmerVisionLayerType::WindowAttention
                    }
                })
                .collect(),
        };
        let cfg = MuseGlimmerVisionConfig {
            model_type: self.model_type,
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_hidden_layers: self.num_hidden_layers,
            num_attention_heads: self.num_attention_heads,
            patch_size: self.patch_size,
            patch_temporal: self.patch_temporal,
            merge_size: self.merge_size,
            pos_emb_height: self.pos_emb_height,
            pos_emb_width: self.pos_emb_width,
            max_position_embeddings: self.max_position_embeddings,
            layer_norm_eps: self.layer_norm_eps,
            hidden_act: self.hidden_act,
            use_ij_pos_encoding: self.use_ij_pos_encoding,
            video_compression_ratio: self.video_compression_ratio,
            rope_theta,
            layer_types,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn upstream_30b_config_json() -> JsonValue {
        let layer_types: Vec<&str> = (0..52)
            .map(|i| {
                if (i + 1) % 4 == 0 {
                    "full_attention"
                } else {
                    "sliding_attention"
                }
            })
            .collect();
        let layer_rope_theta: Vec<f64> = layer_types
            .iter()
            .map(|&k| {
                if k == "full_attention" {
                    0.0
                } else {
                    500_000.0
                }
            })
            .collect();
        let v_types: Vec<&str> = (0..50)
            .map(|i| {
                if (i + 1) % 4 == 0 || i == 49 {
                    "full_attention"
                } else {
                    "window_attention"
                }
            })
            .collect();
        json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "image_token_id": 200092,
            "video_token_id": 200091,
            "out_hidden_size": 6144,
            "projector_hidden_size": 4096,
            "projector_hidden_act": "gelu",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": 6656,
                "intermediate_size": 19968,
                "num_hidden_layers": 52,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "vocab_size": 202048,
                "max_position_embeddings": 1048576,
                "sliding_window": 2048,
                "layer_types": layer_types,
                "layer_rope_theta": layer_rope_theta,
                "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "hidden_activation": "silu",
                "attention_bias": false,
                "tie_word_embeddings": false,
                "bos_token_id": 200000,
                "eos_token_id": 200001,
                "pad_token_id": 200018
            },
            "vision_config": {
                "model_type": "muse_glimmer_vision",
                "hidden_size": 1536,
                "intermediate_size": 8960,
                "num_hidden_layers": 50,
                "num_attention_heads": 16,
                "patch_size": 14,
                "patch_temporal": 2,
                "merge_size": 2,
                "pos_emb_height": 32,
                "pos_emb_width": 32,
                "max_position_embeddings": 1024,
                "layer_norm_eps": 1e-5,
                "hidden_act": "gelu",
                "use_ij_pos_encoding": true,
                "video_compression_ratio": 4,
                "rope_parameters": { "rope_theta": 10000.0, "rope_type": "default" },
                "layer_types": v_types
            }
        })
    }

    #[test]
    fn parses_upstream_30b_config_and_schedule() {
        let doc = upstream_30b_config_json();
        let cfg: MuseGlimmerConfig = doc.to_string().parse().expect("valid 30B config");
        assert_eq!(cfg.text_config.num_hidden_layers, 52);
        assert_eq!(cfg.text_config.local_layer_count(), 39);
        assert_eq!(cfg.text_config.global_layer_count(), 13);
        assert_eq!(cfg.text_config.local_ordinal(0), Some(0));
        assert_eq!(cfg.text_config.global_ordinal(0), None);
        assert_eq!(cfg.text_config.global_ordinal(3), Some(0));
        assert_eq!(cfg.text_config.global_ordinal(51), Some(12));
        assert_eq!(cfg.text_config.local_ordinal(50), Some(38));
        assert_eq!(cfg.text_config.eos_token_ids, vec![200_001, 200_008]);
        assert!(!cfg.text_config.eos_token_ids.contains(&EOM_TOKEN_ID));
        assert_eq!(
            cfg.layer_norm_weight_centering(),
            NormWeightCentering::ZeroCentered
        );

        let v = cfg.vision_config.as_ref().expect("vision config");
        assert_eq!(v.num_hidden_layers, 50);
        assert_eq!(v.head_dim(), 96);
        assert_eq!(v.patch_input_dim(), 1176);
        assert_eq!(v.window_size_pixels(), 448);
        assert_eq!(v.merged_hidden_size(), 6144);
        assert_eq!(v.layer_types[49], MuseGlimmerVisionLayerType::FullAttention);
        assert_eq!(v.video_compression_side(), 2);
    }

    #[test]
    fn detects_one_centered_mlx_converted_checkpoint() {
        let mut doc = upstream_30b_config_json();
        doc["quantization"] = json!({ "group_size": 64, "bits": 4, "mode": "affine" });
        let cfg: MuseGlimmerConfig = doc.to_string().parse().expect("mlx config");
        assert_eq!(
            cfg.layer_norm_weight_centering(),
            NormWeightCentering::OneCentered
        );
    }

    #[test]
    fn rejects_mutated_configs_and_eom_as_eos() {
        // Non-zero theta on full_attention (NoPE).
        let mut bad_nope = upstream_30b_config_json();
        bad_nope["text_config"]["layer_rope_theta"][3] = json!(500000.0);
        assert!(MuseGlimmerConfig::parse_json(&bad_nope.to_string()).is_err());

        // Zero theta on sliding_attention.
        let mut bad_swa = upstream_30b_config_json();
        bad_swa["text_config"]["layer_rope_theta"][0] = json!(0.0);
        assert!(MuseGlimmerConfig::parse_json(&bad_swa.to_string()).is_err());

        // Tied embeddings forbidden.
        let mut bad_tied = upstream_30b_config_json();
        bad_tied["text_config"]["tie_word_embeddings"] = json!(true);
        assert!(MuseGlimmerConfig::parse_json(&bad_tied.to_string()).is_err());

        // Non-positive softcap rejected.
        let mut bad_cap = upstream_30b_config_json();
        bad_cap["text_config"]["final_logit_softcapping"] = json!(0.0);
        assert!(MuseGlimmerConfig::parse_json(&bad_cap.to_string()).is_err());

        // `<|eom|>` (200007) in generation_config.json EOS rejected.
        let dir = tempfile::tempdir().expect("tempdir");
        fs::write(
            dir.path().join("config.json"),
            upstream_30b_config_json().to_string(),
        )
        .expect("write config");
        fs::write(
            dir.path().join("generation_config.json"),
            json!({ "eos_token_id": [200001, 200007, 200008] }).to_string(),
        )
        .expect("write gen");
        assert!(MuseGlimmerConfig::from_dir(dir.path()).is_err());
        assert!(is_muse_glimmer_directory(dir.path()));

        // Malformed quantization override (`true` instead of `false` or object) is rejected.
        let mut bad_quant = upstream_30b_config_json();
        bad_quant["quantization"] = json!({
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            "model.language_model.lm_head": true
        });
        assert!(MuseGlimmerConfig::parse_json(&bad_quant.to_string()).is_err());

        // Out-of-u32 image_token_id / video_token_id are rejected instead of truncated.
        let mut bad_img = upstream_30b_config_json();
        bad_img["image_token_id"] = json!(u64::from(u32::MAX) + 1);
        assert!(MuseGlimmerConfig::parse_json(&bad_img.to_string()).is_err());
    }
}
