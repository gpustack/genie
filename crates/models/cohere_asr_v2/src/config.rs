#![forbid(unsafe_code)]

//! Configuration parsing and validation for `cohere_asr_v2`
//! (`CohereAsrV2ForConditionalGeneration`, covering both Nano 450M and 2.0 2B).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use metal::nn::ConvActivation;
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use thiserror::Error;

/// Canonical Hugging Face `model_type` string.
pub const MODEL_TYPE: &str = "cohere_asr_v2";

/// Canonical Hugging Face `architectures` entry.
pub const ARCHITECTURE: &str = "CohereAsrV2ForConditionalGeneration";

/// Supported affine quantization group sizes (`G128` expands to `G64` at load).
pub const QUANT_GROUP_64: usize = 64;
pub const QUANT_GROUP_128: usize = 128;
const SUPPORTED_QUANT_BITS: [u32; 4] = [4, 5, 6, 8];
const SUPPORTED_GROUP_SIZES: [usize; 2] = [QUANT_GROUP_64, QUANT_GROUP_128];
const QUANT_MODE_AFFINE: &str = "affine";

/// Default RMSNorm epsilon (`2^-32 = 2.44140625e-10`).
pub const DEFAULT_RMS_NORM_EPS: f64 = 2.441_406_25e-10;

/// Default RoPE base frequency (`10000.0`).
pub const DEFAULT_ROPE_THETA: f64 = 10_000.0;

/// Default maximum total decoder sequence length (`generation_config.json`).
pub const DEFAULT_MAX_LENGTH: usize = 512;

/// Default boundary head hidden activation (omitted in `config.json` on disk).
pub const DEFAULT_ALIGNMENT_HIDDEN_ACT: &str = "gelu";

/// Default boundary DP window in 10 ms spectrogram frames (`processor_config.json`).
pub const DEFAULT_WORD_BOUNDARY_WINDOW_FRAMES: usize = 48;

/// Default boundary DP distance penalty (`processor_config.json`).
pub const DEFAULT_WORD_BOUNDARY_PENALTY: f64 = 0.05;

/// Default boundary DP minimum word duration in 10 ms frames (`processor_config.json`).
pub const DEFAULT_WORD_BOUNDARY_MIN_DURATION_FRAMES: usize = 6;

/// Transcript formatting style (`"verbatim"` or `"clean"`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum TranscriptMode {
    #[default]
    Verbatim,
    Clean,
}

impl TranscriptMode {
    /// Stable wire identifier (`"verbatim"` or `"clean"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Verbatim => "verbatim",
            Self::Clean => "clean",
        }
    }
}

/// Word-timestamp alignment resolution (`"10ms"` boundary head or `"80ms"` CTC head).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum TimestampResolution {
    #[default]
    Ms10,
    Ms80,
}

impl TimestampResolution {
    /// Stable wire identifier (`"10ms"` or `"80ms"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ms10 => "10ms",
            Self::Ms80 => "80ms",
        }
    }
}

/// Errors produced when loading or validating `cohere_asr_v2` JSON configs.
#[derive(Debug, Error)]
pub enum CohereConfigError {
    #[error("I/O error reading '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON parse error in '{path}': {source}")]
    Json {
        path: String,
        #[source]
        source: serde_json::Error,
    },
    #[error("missing required config field '{field}'")]
    MissingField { field: String },
    #[error("invalid config field '{field}': {reason}")]
    Invalid { field: String, reason: String },
}

/// RoPE configuration shared by encoder and decoder.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct RopeParameters {
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_partial_rotary_factor")]
    pub partial_rotary_factor: f64,
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            rope_type: default_rope_type(),
            rope_theta: default_rope_theta(),
            partial_rotary_factor: default_partial_rotary_factor(),
        }
    }
}

impl RopeParameters {
    fn validate(&self, prefix: &str) -> Result<(), CohereConfigError> {
        if self.rope_type != "default" {
            return Err(CohereConfigError::Invalid {
                field: format!("{prefix}.rope_type"),
                reason: format!(
                    "unsupported rope_type '{}', expected 'default'",
                    self.rope_type
                ),
            });
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(CohereConfigError::Invalid {
                field: format!("{prefix}.rope_theta"),
                reason: format!("must be finite and > 0, got {}", self.rope_theta),
            });
        }
        if !self.partial_rotary_factor.is_finite()
            || (self.partial_rotary_factor - 1.0).abs() > f64::EPSILON
        {
            return Err(CohereConfigError::Invalid {
                field: format!("{prefix}.partial_rotary_factor"),
                reason: format!(
                    "only full-head RoPE (partial_rotary_factor == 1.0) is supported, got {}",
                    self.partial_rotary_factor
                ),
            });
        }
        Ok(())
    }
}

/// FastConformer encoder configuration (`config.json["encoder_config"]`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct CohereAsrV2EncoderConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default)]
    pub head_dim: Option<usize>,
    pub intermediate_size: usize,
    #[serde(default = "default_silu")]
    pub hidden_act: String,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default = "default_true")]
    pub attention_output_bias: bool,
    #[serde(default = "default_true")]
    pub mlp_bias: bool,
    #[serde(default = "default_true")]
    pub convolution_bias: bool,
    #[serde(default = "default_conv_kernel_size")]
    pub conv_kernel_size: usize,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub rope_parameters: RopeParameters,
    #[serde(default = "default_subsampling_factor")]
    pub subsampling_factor: usize,
    #[serde(default = "default_subsampling_conv_channels")]
    pub subsampling_conv_channels: usize,
    #[serde(default = "default_subsampling_conv_kernel_size")]
    pub subsampling_conv_kernel_size: usize,
    #[serde(default = "default_subsampling_conv_stride")]
    pub subsampling_conv_stride: usize,
    #[serde(default = "default_num_mel_bins")]
    pub num_mel_bins: usize,
    #[serde(default = "default_ffn_residual_scale")]
    pub feed_forward_residual_scale: f32,
    #[serde(default = "default_true")]
    pub qk_norm: bool,
    #[serde(alias = "subsampler_hidden_act", default = "default_silu")]
    pub subsampling_act: String,
}

impl CohereAsrV2EncoderConfig {
    /// Resolved per-head channel dimension (`head_dim.unwrap_or(hidden_size / num_attention_heads)`).
    pub fn resolved_head_dim(&self) -> usize {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads.max(1))
    }

    /// Frequency bins after three stride-2 Conv2d subsampling stages (`128 -> 64 -> 32 -> 16`).
    pub fn subsampled_freq_bins(&self) -> usize {
        let f1 = metal::nn::conv2d_k3s2p1_out_dim(self.num_mel_bins);
        let f2 = metal::nn::conv2d_k3s2p1_out_dim(f1);
        metal::nn::conv2d_k3s2p1_out_dim(f2)
    }

    /// Linear input dimension of `encoder.pre_encode.out` (`256 * 16 = 4096`).
    pub fn pre_encode_out_in_features(&self) -> usize {
        self.subsampling_conv_channels * self.subsampled_freq_bins()
    }

    pub fn validate(&self) -> Result<(), CohereConfigError> {
        if self.hidden_size == 0 {
            return Err(CohereConfigError::Invalid {
                field: "encoder_config.hidden_size".to_owned(),
                reason: "must be > 0".to_owned(),
            });
        }
        if self.num_hidden_layers == 0 {
            return Err(CohereConfigError::Invalid {
                field: "encoder_config.num_hidden_layers".to_owned(),
                reason: "must be > 0".to_owned(),
            });
        }
        if self.num_attention_heads == 0 {
            return Err(CohereConfigError::Invalid {
                field: "encoder_config.num_attention_heads".to_owned(),
                reason: "must be > 0".to_owned(),
            });
        }
        let head_dim = self.resolved_head_dim();
        if head_dim == 0
            || !head_dim.is_multiple_of(2)
            || head_dim > 256
            || self.num_attention_heads.checked_mul(head_dim) != Some(self.hidden_size)
        {
            return Err(CohereConfigError::Invalid {
                field: "encoder_config.head_dim".to_owned(),
                reason: format!(
                    "resolved head_dim={head_dim} must be even in 2..=256 and satisfy num_attention_heads({}) * head_dim == hidden_size({})",
                    self.num_attention_heads, self.hidden_size
                ),
            });
        }
        if self.intermediate_size == 0 {
            return Err(CohereConfigError::Invalid {
                field: "encoder_config.intermediate_size".to_owned(),
                reason: "must be > 0".to_owned(),
            });
        }
        if self.hidden_act != "silu" {
            return Err(CohereConfigError::Invalid {
                field: "encoder_config.hidden_act".to_owned(),
                reason: format!(
                    "unsupported hidden_act '{}', expected 'silu'",
                    self.hidden_act
                ),
            });
        }
        if self.subsampling_act != "silu" {
            return Err(CohereConfigError::Invalid {
                field: "encoder_config.subsampling_act".to_owned(),
                reason: format!(
                    "unsupported subsampling_act '{}', expected 'silu'",
                    self.subsampling_act
                ),
            });
        }
        if self.conv_kernel_size == 0
            || self.conv_kernel_size > 33
            || self.conv_kernel_size.is_multiple_of(2)
        {
            return Err(CohereConfigError::Invalid {
                field: "encoder_config.conv_kernel_size".to_owned(),
                reason: format!("must be odd in 1..=33, got {}", self.conv_kernel_size),
            });
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(CohereConfigError::Invalid {
                field: "encoder_config.rms_norm_eps".to_owned(),
                reason: format!("must be finite and > 0, got {}", self.rms_norm_eps),
            });
        }
        if !self.feed_forward_residual_scale.is_finite() || self.feed_forward_residual_scale <= 0.0
        {
            return Err(CohereConfigError::Invalid {
                field: "encoder_config.feed_forward_residual_scale".to_owned(),
                reason: format!(
                    "must be finite and > 0, got {}",
                    self.feed_forward_residual_scale
                ),
            });
        }
        if self.subsampling_factor != 8
            || self.subsampling_conv_kernel_size != 3
            || self.subsampling_conv_stride != 2
        {
            return Err(CohereConfigError::Invalid {
                field: "encoder_config.subsampling_factor".to_owned(),
                reason: format!(
                    "expected factor=8, kernel=3, stride=2; got factor={}, kernel={}, stride={}",
                    self.subsampling_factor,
                    self.subsampling_conv_kernel_size,
                    self.subsampling_conv_stride
                ),
            });
        }
        if self.subsampling_conv_channels == 0 || self.num_mel_bins == 0 {
            return Err(CohereConfigError::Invalid {
                field: "encoder_config.num_mel_bins".to_owned(),
                reason: "num_mel_bins and subsampling_conv_channels must be > 0".to_owned(),
            });
        }
        if self.hidden_size.checked_mul(2).is_none() {
            return Err(CohereConfigError::Invalid {
                field: "encoder_config.hidden_size".to_owned(),
                reason: "2 * hidden_size overflows usize".to_owned(),
            });
        }
        let sub_freq = self.subsampled_freq_bins();
        if sub_freq == 0
            || self
                .subsampling_conv_channels
                .checked_mul(sub_freq)
                .is_none()
        {
            return Err(CohereConfigError::Invalid {
                field: "encoder_config.subsampling_conv_channels".to_owned(),
                reason: "subsampling_conv_channels * subsampled_freq_bins must be non-zero and fit in usize"
                    .to_owned(),
            });
        }
        if !self.qk_norm {
            return Err(CohereConfigError::Invalid {
                field: "encoder_config.qk_norm".to_owned(),
                reason: "expected qk_norm = true".to_owned(),
            });
        }
        self.rope_parameters
            .validate("encoder_config.rope_parameters")
    }
}

/// GQA Transformer decoder configuration (`config.json["decoder_config"]`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct CohereAsrV2DecoderConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    #[serde(default = "default_silu")]
    pub hidden_act: String,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f64,
    #[serde(default)]
    pub rope_parameters: RopeParameters,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub mlp_bias: bool,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    pub pad_token_id: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub encoder_hidden_size: usize,
}

impl CohereAsrV2DecoderConfig {
    pub fn validate(&self, encoder_hidden_size: usize) -> Result<(), CohereConfigError> {
        if self.vocab_size == 0 || self.hidden_size == 0 || self.num_hidden_layers == 0 {
            return Err(CohereConfigError::Invalid {
                field: "decoder_config".to_owned(),
                reason: "vocab_size, hidden_size, and num_hidden_layers must be > 0".to_owned(),
            });
        }
        if self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
        {
            return Err(CohereConfigError::Invalid {
                field: "decoder_config.num_key_value_heads".to_owned(),
                reason: format!(
                    "num_attention_heads ({}) must be a positive multiple of num_key_value_heads ({})",
                    self.num_attention_heads, self.num_key_value_heads
                ),
            });
        }
        if self.head_dim == 0
            || self.head_dim > 256
            || !self.head_dim.is_multiple_of(2)
            || self.num_attention_heads.checked_mul(self.head_dim) != Some(self.hidden_size)
        {
            return Err(CohereConfigError::Invalid {
                field: "decoder_config.head_dim".to_owned(),
                reason: format!(
                    "head_dim ({}) must be even in 2..=256 and satisfy num_attention_heads * head_dim == hidden_size ({})",
                    self.head_dim, self.hidden_size
                ),
            });
        }
        if self.intermediate_size == 0 {
            return Err(CohereConfigError::Invalid {
                field: "decoder_config.intermediate_size".to_owned(),
                reason: "must be > 0".to_owned(),
            });
        }
        if self.hidden_act != "silu" {
            return Err(CohereConfigError::Invalid {
                field: "decoder_config.hidden_act".to_owned(),
                reason: format!(
                    "unsupported hidden_act '{}', expected 'silu'",
                    self.hidden_act
                ),
            });
        }
        if self.attention_bias {
            return Err(CohereConfigError::Invalid {
                field: "decoder_config.attention_bias".to_owned(),
                reason: "decoder attention_bias = true is not supported".to_owned(),
            });
        }
        if self.mlp_bias {
            return Err(CohereConfigError::Invalid {
                field: "decoder_config.mlp_bias".to_owned(),
                reason: "decoder mlp_bias = true is not supported".to_owned(),
            });
        }
        if self.encoder_hidden_size != encoder_hidden_size {
            return Err(CohereConfigError::Invalid {
                field: "decoder_config.encoder_hidden_size".to_owned(),
                reason: format!(
                    "mismatch with encoder_config.hidden_size: {} vs {}",
                    self.encoder_hidden_size, encoder_hidden_size
                ),
            });
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(CohereConfigError::Invalid {
                field: "decoder_config.rms_norm_eps".to_owned(),
                reason: format!("must be finite and > 0, got {}", self.rms_norm_eps),
            });
        }
        if self.max_position_embeddings < 7 {
            return Err(CohereConfigError::Invalid {
                field: "decoder_config.max_position_embeddings".to_owned(),
                reason: format!(
                    "must be >= 7 (6 prompt tokens + >= 1 generated), got {}",
                    self.max_position_embeddings
                ),
            });
        }
        self.rope_parameters
            .validate("decoder_config.rope_parameters")
    }
}

/// Dual alignment head configuration (`config.json["alignment_head_config"]`).
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct CohereAsrV2AlignmentHeadConfig {
    pub word_timestamp_layer: usize,
    pub vocab_size: usize,
    pub word_boundary_layer: usize,
    #[serde(default = "default_alignment_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_alignment_kernel_size")]
    pub kernel_size: usize,
    #[serde(default = "default_word_boundary_dilations")]
    pub word_boundary_dilations: Vec<usize>,
    /// Omitted in `config.json` on disk; defaults to `"gelu"` (`ConvActivation::GeluExact`).
    #[serde(default = "default_alignment_hidden_act")]
    pub hidden_act: String,
}

impl CohereAsrV2AlignmentHeadConfig {
    /// Map `hidden_act` to [`ConvActivation`].
    pub fn conv_activation(&self) -> Result<ConvActivation, CohereConfigError> {
        match self.hidden_act.as_str() {
            "gelu" => Ok(ConvActivation::GeluExact),
            "silu" => Ok(ConvActivation::Silu),
            other => Err(CohereConfigError::Invalid {
                field: "alignment_head_config.hidden_act".to_owned(),
                reason: format!("unsupported hidden_act '{other}', expected 'gelu' or 'silu'"),
            }),
        }
    }

    pub fn validate(&self, num_encoder_layers: usize) -> Result<(), CohereConfigError> {
        if self.word_timestamp_layer >= num_encoder_layers {
            return Err(CohereConfigError::Invalid {
                field: "alignment_head_config.word_timestamp_layer".to_owned(),
                reason: format!(
                    "layer {} out of range for encoder num_hidden_layers={num_encoder_layers}",
                    self.word_timestamp_layer
                ),
            });
        }
        if self.word_boundary_layer >= num_encoder_layers {
            return Err(CohereConfigError::Invalid {
                field: "alignment_head_config.word_boundary_layer".to_owned(),
                reason: format!(
                    "layer {} out of range for encoder num_hidden_layers={num_encoder_layers}",
                    self.word_boundary_layer
                ),
            });
        }
        if self.vocab_size < 2 {
            return Err(CohereConfigError::Invalid {
                field: "alignment_head_config.vocab_size".to_owned(),
                reason: format!("must be >= 2, got {}", self.vocab_size),
            });
        }
        if self.hidden_size == 0 || self.hidden_size.checked_mul(8).is_none() {
            return Err(CohereConfigError::Invalid {
                field: "alignment_head_config.hidden_size".to_owned(),
                reason: "must be > 0 and 8 * hidden_size must fit in usize".to_owned(),
            });
        }
        if self.kernel_size == 0 || self.kernel_size.is_multiple_of(2) {
            return Err(CohereConfigError::Invalid {
                field: "alignment_head_config.kernel_size".to_owned(),
                reason: format!("must be odd and > 0, got {}", self.kernel_size),
            });
        }
        if self.word_boundary_dilations.is_empty() || self.word_boundary_dilations.contains(&0) {
            return Err(CohereConfigError::Invalid {
                field: "alignment_head_config.word_boundary_dilations".to_owned(),
                reason: "must be non-empty with all dilations > 0".to_owned(),
            });
        }
        let _ = self.conv_activation()?;
        Ok(())
    }
}

/// Per-module affine quantization override.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CohereModuleQuantization {
    pub bits: u32,
    pub group_size: usize,
    pub mode: String,
}

impl CohereModuleQuantization {
    fn validate(&self, field: &str) -> Result<(), CohereConfigError> {
        if self.mode != QUANT_MODE_AFFINE {
            return Err(CohereConfigError::Invalid {
                field: format!("{field}.mode"),
                reason: format!(
                    "unsupported mode '{}', expected '{QUANT_MODE_AFFINE}'",
                    self.mode
                ),
            });
        }
        if !SUPPORTED_QUANT_BITS.contains(&self.bits) {
            return Err(CohereConfigError::Invalid {
                field: format!("{field}.bits"),
                reason: format!(
                    "unsupported bits {}, expected one of {SUPPORTED_QUANT_BITS:?}",
                    self.bits
                ),
            });
        }
        if !SUPPORTED_GROUP_SIZES.contains(&self.group_size) {
            return Err(CohereConfigError::Invalid {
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

/// Checkpoint quantization defaults plus per-module overrides (`config.json["quantization"]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CohereAsrV2QuantizationConfig {
    pub mode: String,
    pub bits: u32,
    pub group_size: usize,
    pub overrides: BTreeMap<String, Option<CohereModuleQuantization>>,
}

impl CohereAsrV2QuantizationConfig {
    pub fn from_value(value: &Value) -> Result<Self, CohereConfigError> {
        let obj = value
            .as_object()
            .ok_or_else(|| CohereConfigError::Invalid {
                field: "quantization".to_owned(),
                reason: "must be a JSON object".to_owned(),
            })?;
        if let Some(method) = obj.get("quant_method").and_then(Value::as_str) {
            if method != QUANT_MODE_AFFINE {
                return Err(CohereConfigError::Invalid {
                    field: "quantization.quant_method".to_owned(),
                    reason: format!(
                        "unsupported quant_method '{method}', expected '{QUANT_MODE_AFFINE}'"
                    ),
                });
            }
        }
        let mode = match obj.get("mode") {
            None | Some(Value::Null) => QUANT_MODE_AFFINE.to_owned(),
            Some(v) => v
                .as_str()
                .ok_or_else(|| CohereConfigError::Invalid {
                    field: "quantization.mode".to_owned(),
                    reason: "must be a string".to_owned(),
                })?
                .to_owned(),
        };
        let bits_u64 = obj.get("bits").and_then(Value::as_u64).ok_or_else(|| {
            CohereConfigError::MissingField {
                field: "quantization.bits".to_owned(),
            }
        })?;
        let bits = u32::try_from(bits_u64).map_err(|_| CohereConfigError::Invalid {
            field: "quantization.bits".to_owned(),
            reason: format!("value {bits_u64} out of u32 range"),
        })?;
        let group_u64 = obj
            .get("group_size")
            .and_then(Value::as_u64)
            .ok_or_else(|| CohereConfigError::MissingField {
                field: "quantization.group_size".to_owned(),
            })?;
        let group_size = usize::try_from(group_u64).map_err(|_| CohereConfigError::Invalid {
            field: "quantization.group_size".to_owned(),
            reason: format!("value {group_u64} out of usize range"),
        })?;

        let default_spec = CohereModuleQuantization {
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
                return Err(CohereConfigError::Invalid {
                    field: format!("quantization.{key}"),
                    reason: "unknown quantization key; expected a module path or recognized field"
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
                            .ok_or_else(|| CohereConfigError::Invalid {
                                field: format!("quantization.{key}.mode"),
                                reason: "must be a string".to_owned(),
                            })?
                            .to_owned(),
                    };
                    let sub_bits = match sub.get("bits") {
                        None | Some(Value::Null) => bits,
                        Some(v) => {
                            let raw = v.as_u64().ok_or_else(|| CohereConfigError::Invalid {
                                field: format!("quantization.{key}.bits"),
                                reason: "must be an integer".to_owned(),
                            })?;
                            u32::try_from(raw).map_err(|_| CohereConfigError::Invalid {
                                field: format!("quantization.{key}.bits"),
                                reason: format!("value {raw} out of u32 range"),
                            })?
                        }
                    };
                    let sub_group = match sub.get("group_size") {
                        None | Some(Value::Null) => group_size,
                        Some(v) => {
                            let raw = v.as_u64().ok_or_else(|| CohereConfigError::Invalid {
                                field: format!("quantization.{key}.group_size"),
                                reason: "must be an integer".to_owned(),
                            })?;
                            usize::try_from(raw).map_err(|_| CohereConfigError::Invalid {
                                field: format!("quantization.{key}.group_size"),
                                reason: format!("value {raw} out of usize range"),
                            })?
                        }
                    };
                    let spec = CohereModuleQuantization {
                        bits: sub_bits,
                        group_size: sub_group,
                        mode: sub_mode,
                    };
                    spec.validate(&format!("quantization.{key}"))?;
                    overrides.insert(key.clone(), Some(spec));
                }
                other => {
                    return Err(CohereConfigError::Invalid {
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

    /// Look up the effective quantization spec for a module key if quantized.
    ///
    /// Note: preserved BF16 tensors in `gpustack/*-MLX-*-dynamic` checkpoints are
    /// omitted from `overrides` and distinguished by safetensors `.weight` dtype
    /// (`BF16`/`F32` vs `U32`).
    pub fn for_module(&self, module_key: &str) -> Option<CohereModuleQuantization> {
        if let Some(entry) = self.overrides.get(module_key) {
            return entry.clone();
        }
        Some(CohereModuleQuantization {
            bits: self.bits,
            group_size: self.group_size,
            mode: self.mode.clone(),
        })
    }
}

/// Top-level `config.json` for `CohereAsrV2ForConditionalGeneration`.
#[derive(Debug, Clone, PartialEq)]
pub struct CohereAsrV2Config {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub encoder_config: CohereAsrV2EncoderConfig,
    pub decoder_config: CohereAsrV2DecoderConfig,
    pub alignment_head_config: CohereAsrV2AlignmentHeadConfig,
    pub vocab_size: usize,
    pub tie_word_embeddings: bool,
    pub pad_token_id: u32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub decoder_start_token_id: u32,
    pub quantization: Option<CohereAsrV2QuantizationConfig>,
}

#[derive(Debug, Deserialize)]
struct RawCohereAsrV2Config {
    #[serde(default)]
    model_type: String,
    #[serde(default)]
    architectures: Vec<String>,
    encoder_config: CohereAsrV2EncoderConfig,
    decoder_config: CohereAsrV2DecoderConfig,
    alignment_head_config: CohereAsrV2AlignmentHeadConfig,
    vocab_size: usize,
    #[serde(default = "default_true")]
    tie_word_embeddings: bool,
    pad_token_id: u32,
    bos_token_id: u32,
    eos_token_id: u32,
    decoder_start_token_id: u32,
    #[serde(default)]
    quantization: Option<Value>,
    #[serde(default)]
    quantization_config: Option<Value>,
}

impl CohereAsrV2Config {
    /// Load and validate `config.json` from a checkpoint directory.
    pub fn from_dir(dir: &Path) -> Result<Self, CohereConfigError> {
        Self::from_file(&dir.join("config.json"))
    }

    /// Load and validate a `config.json` file.
    pub fn from_file(path: &Path) -> Result<Self, CohereConfigError> {
        let raw = fs::read_to_string(path).map_err(|source| CohereConfigError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_json_str(&raw, &path.display().to_string())
    }

    /// Parse and validate `config.json` content.
    pub fn from_json_str(json: &str, source_label: &str) -> Result<Self, CohereConfigError> {
        let raw: RawCohereAsrV2Config =
            serde_json::from_str(json).map_err(|source| CohereConfigError::Json {
                path: source_label.to_owned(),
                source,
            })?;
        let quant_val = raw
            .quantization
            .as_ref()
            .or(raw.quantization_config.as_ref());
        let quantization = match quant_val {
            Some(v) if !v.is_null() => Some(CohereAsrV2QuantizationConfig::from_value(v)?),
            _ => None,
        };
        let cfg = Self {
            model_type: raw.model_type,
            architectures: raw.architectures,
            encoder_config: raw.encoder_config,
            decoder_config: raw.decoder_config,
            alignment_head_config: raw.alignment_head_config,
            vocab_size: raw.vocab_size,
            tie_word_embeddings: raw.tie_word_embeddings,
            pad_token_id: raw.pad_token_id,
            bos_token_id: raw.bos_token_id,
            eos_token_id: raw.eos_token_id,
            decoder_start_token_id: raw.decoder_start_token_id,
            quantization,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), CohereConfigError> {
        let arch_match = self.architectures.iter().any(|a| a == ARCHITECTURE);
        if self.model_type != MODEL_TYPE && !arch_match {
            return Err(CohereConfigError::Invalid {
                field: "model_type".to_owned(),
                reason: format!(
                    "expected model_type='{MODEL_TYPE}' or architecture '{ARCHITECTURE}', got model_type='{}' architectures={:?}",
                    self.model_type, self.architectures
                ),
            });
        }
        if self.vocab_size == 0 || self.vocab_size != self.decoder_config.vocab_size {
            return Err(CohereConfigError::Invalid {
                field: "vocab_size".to_owned(),
                reason: format!(
                    "top-level vocab_size ({}) must match decoder_config.vocab_size ({})",
                    self.vocab_size, self.decoder_config.vocab_size
                ),
            });
        }
        if !self.tie_word_embeddings {
            return Err(CohereConfigError::Invalid {
                field: "tie_word_embeddings".to_owned(),
                reason: "expected tie_word_embeddings = true".to_owned(),
            });
        }
        for (field, id) in [
            ("pad_token_id", self.pad_token_id),
            ("bos_token_id", self.bos_token_id),
            ("eos_token_id", self.eos_token_id),
            ("decoder_start_token_id", self.decoder_start_token_id),
            (
                "decoder_config.pad_token_id",
                self.decoder_config.pad_token_id,
            ),
            (
                "decoder_config.bos_token_id",
                self.decoder_config.bos_token_id,
            ),
            (
                "decoder_config.eos_token_id",
                self.decoder_config.eos_token_id,
            ),
        ] {
            if (id as usize) >= self.vocab_size {
                return Err(CohereConfigError::Invalid {
                    field: field.to_owned(),
                    reason: format!("token id {id} must be < vocab_size ({})", self.vocab_size),
                });
            }
        }
        self.encoder_config.validate()?;
        self.decoder_config
            .validate(self.encoder_config.hidden_size)?;
        self.alignment_head_config
            .validate(self.encoder_config.num_hidden_layers)?;
        Ok(())
    }
}

/// `generation_config.json` parameters for `cohere_asr_v2`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct CohereAsrV2GenerationConfig {
    #[serde(default = "default_max_length")]
    pub max_length: usize,
    #[serde(default)]
    pub pad_token_id: Option<u32>,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub eos_token_id: Option<u32>,
    #[serde(default)]
    pub decoder_start_token_id: Option<u32>,
}

impl Default for CohereAsrV2GenerationConfig {
    fn default() -> Self {
        Self {
            max_length: DEFAULT_MAX_LENGTH,
            pad_token_id: None,
            bos_token_id: None,
            eos_token_id: None,
            decoder_start_token_id: None,
        }
    }
}

impl CohereAsrV2GenerationConfig {
    /// Load `generation_config.json` if present, otherwise return defaults.
    pub fn from_dir_or_default(dir: &Path) -> Result<Self, CohereConfigError> {
        let path = dir.join("generation_config.json");
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(&path).map_err(|source| CohereConfigError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let cfg: Self = serde_json::from_str(&raw).map_err(|source| CohereConfigError::Json {
            path: path.display().to_string(),
            source,
        })?;
        if cfg.max_length < 7 {
            return Err(CohereConfigError::Invalid {
                field: "generation_config.max_length".to_owned(),
                reason: format!(
                    "must be >= 7 (6 prompt tokens + >= 1 generated), got {}",
                    cfg.max_length
                ),
            });
        }
        Ok(cfg)
    }
}

/// Feature extractor section inside `processor_config.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct CohereFeatureExtractorConfig {
    #[serde(default = "default_num_mel_bins")]
    pub feature_size: usize,
    #[serde(default = "default_sampling_rate")]
    pub sampling_rate: u32,
    #[serde(default = "default_n_fft")]
    pub n_fft: usize,
    #[serde(default = "default_win_length")]
    pub win_length: usize,
    #[serde(default = "default_hop_length")]
    pub hop_length: usize,
    #[serde(default = "default_preemphasis")]
    pub preemphasis: f32,
    #[serde(default = "default_dither")]
    pub dither: f32,
    #[serde(default = "default_max_audio_clip_s")]
    pub max_audio_clip_s: f64,
    #[serde(default = "default_overlap_chunk_second")]
    pub overlap_chunk_second: f64,
}

impl Default for CohereFeatureExtractorConfig {
    fn default() -> Self {
        Self {
            feature_size: audio::DEFAULT_NUM_MELS,
            sampling_rate: audio::DEFAULT_SAMPLE_RATE_HZ,
            n_fft: audio::DEFAULT_N_FFT,
            win_length: audio::DEFAULT_WIN_LENGTH,
            hop_length: audio::DEFAULT_HOP_LENGTH,
            preemphasis: audio::DEFAULT_PREEMPHASIS,
            dither: audio::DEFAULT_DITHER,
            max_audio_clip_s: audio::DEFAULT_MAX_AUDIO_CLIP_SECS,
            overlap_chunk_second: audio::DEFAULT_OVERLAP_CHUNK_SECS,
        }
    }
}

/// `processor_config.json` parameters for `cohere_asr_v2`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct CohereAsrV2ProcessorConfig {
    #[serde(default)]
    pub feature_extractor: CohereFeatureExtractorConfig,
    #[serde(default = "default_subsampling_factor")]
    pub subsampling_factor: usize,
    #[serde(default = "default_word_boundary_window_frames")]
    pub word_boundary_window_frames: usize,
    #[serde(default = "default_word_boundary_penalty")]
    pub word_boundary_penalty: f64,
    #[serde(default = "default_word_boundary_min_duration_frames")]
    pub word_boundary_min_duration_frames: usize,
}

impl Default for CohereAsrV2ProcessorConfig {
    fn default() -> Self {
        Self {
            feature_extractor: CohereFeatureExtractorConfig::default(),
            subsampling_factor: 8,
            word_boundary_window_frames: DEFAULT_WORD_BOUNDARY_WINDOW_FRAMES,
            word_boundary_penalty: DEFAULT_WORD_BOUNDARY_PENALTY,
            word_boundary_min_duration_frames: DEFAULT_WORD_BOUNDARY_MIN_DURATION_FRAMES,
        }
    }
}

impl CohereAsrV2ProcessorConfig {
    /// Load `processor_config.json` if present, otherwise return defaults.
    pub fn from_dir_or_default(dir: &Path) -> Result<Self, CohereConfigError> {
        let path = dir.join("processor_config.json");
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(&path).map_err(|source| CohereConfigError::Io {
            path: path.display().to_string(),
            source,
        })?;
        let cfg: Self = serde_json::from_str(&raw).map_err(|source| CohereConfigError::Json {
            path: path.display().to_string(),
            source,
        })?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), CohereConfigError> {
        let fe = &self.feature_extractor;
        if fe.sampling_rate == 0 {
            return Err(CohereConfigError::Invalid {
                field: "processor_config.feature_extractor.sampling_rate".to_owned(),
                reason: "must be > 0".to_owned(),
            });
        }
        if fe.hop_length == 0 {
            return Err(CohereConfigError::Invalid {
                field: "processor_config.feature_extractor.hop_length".to_owned(),
                reason: "must be > 0".to_owned(),
            });
        }
        if fe.n_fft == 0 {
            return Err(CohereConfigError::Invalid {
                field: "processor_config.feature_extractor.n_fft".to_owned(),
                reason: "must be > 0".to_owned(),
            });
        }
        if fe.win_length == 0 || fe.win_length > fe.n_fft {
            return Err(CohereConfigError::Invalid {
                field: "processor_config.feature_extractor.win_length".to_owned(),
                reason: format!("must be in 1..={} (n_fft), got {}", fe.n_fft, fe.win_length),
            });
        }
        if fe.feature_size == 0 {
            return Err(CohereConfigError::Invalid {
                field: "processor_config.feature_extractor.feature_size".to_owned(),
                reason: "must be > 0".to_owned(),
            });
        }
        if !fe.max_audio_clip_s.is_finite() || fe.max_audio_clip_s <= 0.0 {
            return Err(CohereConfigError::Invalid {
                field: "processor_config.feature_extractor.max_audio_clip_s".to_owned(),
                reason: format!("must be finite and > 0, got {}", fe.max_audio_clip_s),
            });
        }
        if !fe.overlap_chunk_second.is_finite() || fe.overlap_chunk_second < 0.0 {
            return Err(CohereConfigError::Invalid {
                field: "processor_config.feature_extractor.overlap_chunk_second".to_owned(),
                reason: format!("must be finite and >= 0, got {}", fe.overlap_chunk_second),
            });
        }
        if self.subsampling_factor != 8 {
            return Err(CohereConfigError::Invalid {
                field: "processor_config.subsampling_factor".to_owned(),
                reason: format!("expected 8, got {}", self.subsampling_factor),
            });
        }
        if !self.word_boundary_penalty.is_finite() || self.word_boundary_penalty < 0.0 {
            return Err(CohereConfigError::Invalid {
                field: "processor_config.word_boundary_penalty".to_owned(),
                reason: format!(
                    "must be finite and >= 0, got {}",
                    self.word_boundary_penalty
                ),
            });
        }
        Ok(())
    }
}

/// `tokenizer_config.json` / `alignment_tokenizer/tokenizer_config.json` parser
/// that safely saturates `model_max_length ~ 10^30 > u64::MAX`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Deserialize)]
pub struct CohereAsrV2TokenizerConfig {
    #[serde(default, deserialize_with = "deserialize_clamped_max_length")]
    pub model_max_length: Option<usize>,
    #[serde(default)]
    pub unk_token: Option<String>,
    #[serde(default)]
    pub pad_token: Option<String>,
    #[serde(default)]
    pub bos_token: Option<String>,
    #[serde(default)]
    pub eos_token: Option<String>,
}

impl CohereAsrV2TokenizerConfig {
    pub fn from_file(path: &Path) -> Result<Self, CohereConfigError> {
        let raw = fs::read_to_string(path).map_err(|source| CohereConfigError::Io {
            path: path.display().to_string(),
            source,
        })?;
        serde_json::from_str(&raw).map_err(|source| CohereConfigError::Json {
            path: path.display().to_string(),
            source,
        })
    }
}

/// Custom deserializer that handles arbitrarily large non-negative `model_max_length`
/// values such as `1000000000000000019884624838656` (`~10^30 > u64::MAX`) without
/// overflowing `u64` / `usize`.
pub fn deserialize_clamped_max_length<'de, D>(deserializer: D) -> Result<Option<usize>, D::Error>
where
    D: Deserializer<'de>,
{
    let opt: Option<Value> = Option::deserialize(deserializer)?;
    let Some(val) = opt else {
        return Ok(None);
    };
    match val {
        Value::Null => Ok(None),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                return Ok(Some(usize::try_from(u).unwrap_or(usize::MAX)));
            }
            if let Some(i) = n.as_i64() {
                if i < 0 {
                    return Err(serde::de::Error::custom(format!(
                        "model_max_length must be non-negative, got {i}"
                    )));
                }
                return Ok(Some(usize::try_from(i as u64).unwrap_or(usize::MAX)));
            }
            // Arbitrary-precision JSON integer > u64::MAX (or large float).
            let raw = n.to_string();
            if raw.starts_with('-') {
                return Err(serde::de::Error::custom(format!(
                    "model_max_length must be non-negative, got {raw}"
                )));
            }
            if let Ok(wide) = raw.parse::<u128>() {
                return Ok(Some(usize::try_from(wide).unwrap_or(usize::MAX)));
            }
            if let Some(f) = n.as_f64() {
                if f.is_finite() && f >= 0.0 {
                    return Ok(Some(usize::MAX));
                }
            }
            Err(serde::de::Error::custom(format!(
                "invalid model_max_length number '{raw}'"
            )))
        }
        other => Err(serde::de::Error::custom(format!(
            "expected integer or null for model_max_length, got {other}"
        ))),
    }
}

/// Return `true` iff `dir/config.json` identifies a `cohere_asr_v2` checkpoint.
pub fn is_cohere_asr_v2_directory(dir: &Path) -> bool {
    let path = dir.join("config.json");
    let Ok(raw) = fs::read_to_string(path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<Value>(&raw) else {
        return false;
    };
    if val.get("model_type").and_then(Value::as_str) == Some(MODEL_TYPE) {
        return true;
    }
    val.get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some(ARCHITECTURE)))
}

fn default_true() -> bool {
    true
}
fn default_silu() -> String {
    "silu".to_owned()
}
fn default_rope_type() -> String {
    "default".to_owned()
}
fn default_rope_theta() -> f64 {
    DEFAULT_ROPE_THETA
}
fn default_partial_rotary_factor() -> f64 {
    1.0
}
fn default_conv_kernel_size() -> usize {
    9
}
fn default_rms_norm_eps() -> f64 {
    DEFAULT_RMS_NORM_EPS
}
fn default_subsampling_factor() -> usize {
    8
}
fn default_subsampling_conv_channels() -> usize {
    256
}
fn default_subsampling_conv_kernel_size() -> usize {
    3
}
fn default_subsampling_conv_stride() -> usize {
    2
}
fn default_num_mel_bins() -> usize {
    audio::DEFAULT_NUM_MELS
}
fn default_ffn_residual_scale() -> f32 {
    0.5
}
fn default_max_position_embeddings() -> usize {
    4096
}
fn default_alignment_hidden_size() -> usize {
    256
}
fn default_alignment_kernel_size() -> usize {
    5
}
fn default_word_boundary_dilations() -> Vec<usize> {
    vec![1, 2, 4, 8]
}
fn default_alignment_hidden_act() -> String {
    DEFAULT_ALIGNMENT_HIDDEN_ACT.to_owned()
}
fn default_max_length() -> usize {
    DEFAULT_MAX_LENGTH
}
fn default_sampling_rate() -> u32 {
    audio::DEFAULT_SAMPLE_RATE_HZ
}
fn default_n_fft() -> usize {
    audio::DEFAULT_N_FFT
}
fn default_win_length() -> usize {
    audio::DEFAULT_WIN_LENGTH
}
fn default_hop_length() -> usize {
    audio::DEFAULT_HOP_LENGTH
}
fn default_preemphasis() -> f32 {
    audio::DEFAULT_PREEMPHASIS
}
fn default_dither() -> f32 {
    audio::DEFAULT_DITHER
}
fn default_max_audio_clip_s() -> f64 {
    audio::DEFAULT_MAX_AUDIO_CLIP_SECS
}
fn default_overlap_chunk_second() -> f64 {
    audio::DEFAULT_OVERLAP_CHUNK_SECS
}
fn default_word_boundary_window_frames() -> usize {
    DEFAULT_WORD_BOUNDARY_WINDOW_FRAMES
}
fn default_word_boundary_penalty() -> f64 {
    DEFAULT_WORD_BOUNDARY_PENALTY
}
fn default_word_boundary_min_duration_frames() -> usize {
    DEFAULT_WORD_BOUNDARY_MIN_DURATION_FRAMES
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nano_config_json() -> &'static str {
        r#"{
            "architectures": ["CohereAsrV2ForConditionalGeneration"],
            "model_type": "cohere_asr_v2",
            "encoder_config": {
                "hidden_size": 768,
                "num_hidden_layers": 24,
                "num_attention_heads": 8,
                "intermediate_size": 2304,
                "hidden_act": "silu",
                "attention_bias": false,
                "mlp_bias": true,
                "rms_norm_eps": 2.44140625e-10,
                "rope_parameters": { "rope_type": "default", "rope_theta": 10000.0 },
                "convolution_bias": true,
                "conv_kernel_size": 9,
                "subsampling_factor": 8,
                "subsampling_conv_channels": 256,
                "subsampling_conv_kernel_size": 3,
                "subsampling_conv_stride": 2,
                "num_mel_bins": 128,
                "attention_output_bias": true,
                "feed_forward_residual_scale": 0.5,
                "qk_norm": true,
                "subsampling_act": "silu"
            },
            "decoder_config": {
                "vocab_size": 16384,
                "hidden_size": 1024,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "intermediate_size": 3072,
                "hidden_act": "silu",
                "rms_norm_eps": 2.44140625e-10,
                "rope_parameters": { "rope_type": "default", "rope_theta": 10000.0 },
                "attention_bias": false,
                "mlp_bias": false,
                "max_position_embeddings": 4096,
                "pad_token_id": 2,
                "bos_token_id": 4,
                "eos_token_id": 3,
                "encoder_hidden_size": 768
            },
            "vocab_size": 16384,
            "tie_word_embeddings": true,
            "pad_token_id": 2,
            "bos_token_id": 4,
            "eos_token_id": 3,
            "decoder_start_token_id": 13764,
            "alignment_head_config": {
                "word_timestamp_layer": 8,
                "vocab_size": 14965,
                "word_boundary_layer": 18,
                "hidden_size": 256,
                "kernel_size": 5,
                "word_boundary_dilations": [1, 2, 4, 8]
            }
        }"#
    }

    #[test]
    fn parses_nano_and_defaults_alignment_gelu_and_head_dim() {
        let cfg = CohereAsrV2Config::from_json_str(nano_config_json(), "nano").unwrap();
        assert_eq!(cfg.encoder_config.resolved_head_dim(), 96);
        assert_eq!(cfg.encoder_config.pre_encode_out_in_features(), 4096);
        assert_eq!(cfg.alignment_head_config.hidden_act, "gelu");
        assert_eq!(
            cfg.alignment_head_config.conv_activation().unwrap(),
            ConvActivation::GeluExact
        );
        assert_eq!(cfg.decoder_start_token_id, 13764);
    }

    #[test]
    fn parses_model_max_length_above_u64_max() {
        let raw = r#"{
            "model_max_length": 1000000000000000019884624838656,
            "unk_token": "<unk>"
        }"#;
        let cfg: CohereAsrV2TokenizerConfig = serde_json::from_str(raw).unwrap();
        assert_eq!(cfg.model_max_length, Some(usize::MAX));
        assert_eq!(cfg.unk_token.as_deref(), Some("<unk>"));

        let negative = r#"{ "model_max_length": -1 }"#;
        assert!(serde_json::from_str::<CohereAsrV2TokenizerConfig>(negative).is_err());
    }

    #[test]
    fn parses_quantization_overrides() {
        let mut val: Value = serde_json::from_str(nano_config_json()).unwrap();
        val["quantization"] = serde_json::json!({
            "bits": 4,
            "group_size": 64,
            "encoder.layers.0.conv.pointwise_conv1": { "bits": 6, "group_size": 64 },
            "encoder.pre_encode.out": false
        });
        let cfg = CohereAsrV2Config::from_json_str(&val.to_string(), "quant").unwrap();
        let q = cfg.quantization.as_ref().unwrap();
        assert_eq!(q.bits, 4);
        assert_eq!(q.group_size, 64);
        assert_eq!(
            q.for_module("encoder.layers.0.conv.pointwise_conv1")
                .unwrap()
                .bits,
            6
        );
        assert!(q.for_module("encoder.pre_encode.out").is_none());
        assert_eq!(
            q.for_module("encoder.layers.0.feed_forward1.gate_proj")
                .unwrap()
                .bits,
            4
        );
    }

    #[test]
    fn rejects_invalid_config_fields() {
        // Even conv_kernel_size
        let mut bad: Value = serde_json::from_str(nano_config_json()).unwrap();
        bad["encoder_config"]["conv_kernel_size"] = serde_json::json!(8);
        assert!(CohereAsrV2Config::from_json_str(&bad.to_string(), "bad_k").is_err());

        // Mismatched encoder_hidden_size
        let mut bad: Value = serde_json::from_str(nano_config_json()).unwrap();
        bad["decoder_config"]["encoder_hidden_size"] = serde_json::json!(1280);
        assert!(CohereAsrV2Config::from_json_str(&bad.to_string(), "bad_enc_h").is_err());

        // Out-of-range word_boundary_layer
        let mut bad: Value = serde_json::from_str(nano_config_json()).unwrap();
        bad["alignment_head_config"]["word_boundary_layer"] = serde_json::json!(24);
        assert!(CohereAsrV2Config::from_json_str(&bad.to_string(), "bad_bnd").is_err());

        // Negative rms_norm_eps
        let mut bad: Value = serde_json::from_str(nano_config_json()).unwrap();
        bad["encoder_config"]["rms_norm_eps"] = serde_json::json!(-1e-5);
        assert!(CohereAsrV2Config::from_json_str(&bad.to_string(), "bad_eps").is_err());

        // Out-of-range special token IDs (`>= vocab_size`)
        let mut bad: Value = serde_json::from_str(nano_config_json()).unwrap();
        bad["decoder_start_token_id"] = serde_json::json!(16384);
        assert!(CohereAsrV2Config::from_json_str(&bad.to_string(), "bad_start_id").is_err());

        // max_position_embeddings < 7
        let mut bad: Value = serde_json::from_str(nano_config_json()).unwrap();
        bad["decoder_config"]["max_position_embeddings"] = serde_json::json!(6);
        assert!(CohereAsrV2Config::from_json_str(&bad.to_string(), "bad_max_pos").is_err());

        // partial_rotary_factor < 1.0 (kernels only support full-head RoPE)
        let mut bad: Value = serde_json::from_str(nano_config_json()).unwrap();
        bad["encoder_config"]["rope_parameters"]["partial_rotary_factor"] = serde_json::json!(0.5);
        assert!(CohereAsrV2Config::from_json_str(&bad.to_string(), "bad_partial_rope").is_err());

        // decoder head_dim > 256 (exceeds GPU kernel limit)
        let mut bad: Value = serde_json::from_str(nano_config_json()).unwrap();
        bad["decoder_config"]["num_attention_heads"] = serde_json::json!(4);
        bad["decoder_config"]["num_key_value_heads"] = serde_json::json!(4);
        bad["decoder_config"]["head_dim"] = serde_json::json!(384);
        bad["decoder_config"]["hidden_size"] = serde_json::json!(1536);
        assert!(CohereAsrV2Config::from_json_str(&bad.to_string(), "bad_dec_head_dim").is_err());
    }

    #[test]
    fn rejects_invalid_processor_feature_extractor_fields() {
        let valid = CohereAsrV2ProcessorConfig::default();
        assert!(valid.validate().is_ok());

        let mut bad = valid.clone();
        bad.feature_extractor.sampling_rate = 0;
        assert!(bad.validate().is_err());

        let mut bad = valid.clone();
        bad.feature_extractor.hop_length = 0;
        assert!(bad.validate().is_err());

        let mut bad = valid.clone();
        bad.feature_extractor.n_fft = 0;
        assert!(bad.validate().is_err());

        let mut bad = valid.clone();
        bad.feature_extractor.win_length = 513;
        assert!(bad.validate().is_err());

        let mut bad = valid.clone();
        bad.feature_extractor.feature_size = 0;
        assert!(bad.validate().is_err());

        let mut bad = valid.clone();
        bad.feature_extractor.max_audio_clip_s = 0.0;
        assert!(bad.validate().is_err());

        let mut bad = valid;
        bad.feature_extractor.overlap_chunk_second = -1.0;
        assert!(bad.validate().is_err());
    }
}
