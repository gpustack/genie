#![forbid(unsafe_code)]

//! Configuration parsing and strict geometry validation for canonical HF/MLX
//! `mistral_large5` checkpoints (including optional 30-layer Pixtral vision
//! and native 3-token MoE-MTP sections).

use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use blocks::gguf::{GgufFile, GgufMetadataValue, GgufShardSet, MmprojHeaderMetadata};
use serde::Deserialize;
use serde_json::Value as JsonValue;

/// Canonical multimodal architecture name in `config.json`.
pub const ARCHITECTURE: &str = "MistralLarge5ForConditionalGeneration";
/// Canonical text-only architecture name in `config.json`.
pub const TEXT_ONLY_ARCHITECTURE: &str = "MistralLarge5ForCausalLM";
/// Canonical `model_type` in `config.json`.
pub const MODEL_TYPE: &str = "mistral_large5";
/// Canonical vision `model_type` in `vision_config`.
pub const VISION_MODEL_TYPE: &str = "pixtral";
/// Canonical GGUF `general.architecture` for `NemoChonk-Nano-95B`.
pub const NEMOCHONK_GGUF_ARCHITECTURE: &str = "nemochonk";
/// Canonical GGUF `clip.projector_type` for companion Pixtral `mmproj` files.
pub const PIXTRAL_MMPROJ_PROJECTOR_TYPE: &str = "pixtral";
/// Upstream `llama.cpp` enum discriminant for sigmoid MoE expert gating.
const LLAMA_EXPERT_GATING_FUNC_SIGMOID: u32 = 2;

/// Native OCP `MXFP4` quantization mode string.
pub const MXFP4_QUANT_MODE: &str = "mxfp4";
/// Native OCP `MXFP4` bit width.
pub const MXFP4_BITS: usize = 4;
/// Native OCP `MXFP4` scale group size (`32` elements per `UE8M0` byte).
pub const MXFP4_GROUP_SIZE: usize = 32;
/// Standard MLX affine quantization mode string.
pub const QUANT_MODE_AFFINE: &str = "affine";
/// Standard MLX affine quantization group size.
pub const QUANT_GROUP_64: usize = 64;

/// Default residual stream count for `mistral_large5` wide residual (`3`).
pub const DEFAULT_NUM_RESIDUAL_STREAMS: usize = 3;
/// Default maximum forget factor for wide-residual retention (`0.1`).
pub const DEFAULT_WIDE_RESIDUAL_MAX_FORGET: f32 = 0.1;
/// Default GDP Householder rank (`3`).
pub const DEFAULT_LINEAR_NUM_HOUSEHOLDER: usize = 3;
/// Default GDP causal depthwise conv1d kernel size (`4`).
pub const DEFAULT_LINEAR_CONV_KERNEL_DIM: usize = 4;
/// Default DSA sparse top-k key count (`2048`).
pub const DEFAULT_INDEX_TOPK: usize = 2048;
/// Default DSA indexer head count (`4`).
pub const DEFAULT_INDEX_N_HEADS: usize = 4;
/// Default DSA indexer head dimension (`128`).
pub const DEFAULT_INDEX_HEAD_DIM: usize = 128;
/// Default DSA indexer LayerNorm epsilon (`1e-6`).
pub const DEFAULT_INDEXER_NORM_EPS: f32 = 1e-6;
/// Default trunk RMSNorm epsilon (`1e-5`).
pub const DEFAULT_RMS_NORM_EPS: f32 = 1e-5;
/// Default LatentMoE routed scaling factor (`3.16`).
pub const DEFAULT_ROUTED_SCALING_FACTOR: f32 = 3.16;
/// Default clamped squared-ReLU tanh clamp scale (`16.0`).
pub const DEFAULT_ACTIVATION_TANH_CLAMP_SCALE: f32 = 16.0;
/// Default native MTP speculative depth (`3`).
pub const DEFAULT_MTP_DEPTH: usize = 3;
/// Default Pixtral 2D RoPE base frequency (`10000.0`).
pub const DEFAULT_VISION_ROPE_THETA: f32 = 10_000.0;

/// Default Tekken `n4-v6` control token IDs.
pub const DEFAULT_BOS_TOKEN_ID: u32 = 1;
pub const DEFAULT_EOS_TOKEN_ID: u32 = 2;
pub const DEFAULT_PAD_TOKEN_ID: u32 = 11;
pub const DEFAULT_IMAGE_TOKEN_ID: u32 = 10;
pub const DEFAULT_IMAGE_BREAK_TOKEN_ID: u32 = 12;
pub const DEFAULT_IMAGE_END_TOKEN_ID: u32 = 13;

/// Errors returned while reading or validating `mistral_large5` config files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MistralLarge5ConfigError {
    Io { path: PathBuf, reason: String },
    Json { path: PathBuf, reason: String },
    MissingField { field: String },
    Invalid { field: String, reason: String },
}

impl fmt::Display for MistralLarge5ConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, reason } => {
                write!(formatter, "cannot read {}: {reason}", path.display())
            }
            Self::Json { path, reason } => {
                write!(formatter, "invalid JSON in {}: {reason}", path.display())
            }
            Self::MissingField { field } => {
                write!(formatter, "missing required config field `{field}`")
            }
            Self::Invalid { field, reason } => {
                write!(formatter, "invalid `{field}`: {reason}")
            }
        }
    }
}

impl std::error::Error for MistralLarge5ConfigError {}

/// Per-layer attention type in `text_config.layer_types`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MistralLarge5LayerType {
    /// Rank-`H` Gated DeltaProduct (GDP) linear attention (`32` layers in 40L trunk).
    LinearAttention,
    /// NoPE Sparse-MQA + token-level DSA indexer full attention (`8` layers in 40L trunk).
    FullAttention,
}

impl MistralLarge5LayerType {
    fn parse(raw: &str, index: usize) -> Result<Self, MistralLarge5ConfigError> {
        match raw {
            "linear_attention" => Ok(Self::LinearAttention),
            "full_attention" => Ok(Self::FullAttention),
            other => Err(MistralLarge5ConfigError::Invalid {
                field: format!("text_config.layer_types[{index}]"),
                reason: format!(
                    "expected \"linear_attention\" or \"full_attention\", got {other:?}"
                ),
            }),
        }
    }
}

/// Per-layer FFN type in `text_config.ffn_layer_types`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FfnLayerType {
    /// No FFN sublayer attached to this folded layer (`8` layers in 40L trunk).
    None,
    /// Dense 2-matrix clamped squared-ReLU FFN (`4` layers in 40L trunk).
    Dense,
    /// Shortcut 512-expert LatentMoE + 1 shared expert (`28` layers in 40L trunk).
    Moe,
}

impl FfnLayerType {
    fn parse(raw: &str, index: usize) -> Result<Self, MistralLarge5ConfigError> {
        match raw {
            "none" => Ok(Self::None),
            "dense" => Ok(Self::Dense),
            "moe" => Ok(Self::Moe),
            other => Err(MistralLarge5ConfigError::Invalid {
                field: format!("text_config.ffn_layer_types[{index}]"),
                reason: format!("expected \"none\", \"dense\", or \"moe\", got {other:?}"),
            }),
        }
    }
}

/// Per-module quantization override inside `quantization` (`affine` or `mxfp4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MistralLarge5ModuleQuantization {
    pub bits: usize,
    pub group_size: usize,
    pub mode: String,
}

impl MistralLarge5ModuleQuantization {
    fn validate(&self, field: &str) -> Result<(), MistralLarge5ConfigError> {
        match self.mode.as_str() {
            QUANT_MODE_AFFINE => {
                if !matches!(self.bits, 3 | 4 | 5 | 6 | 8) {
                    return Err(MistralLarge5ConfigError::Invalid {
                        field: format!("{field}.bits"),
                        reason: format!(
                            "affine quantization supports bits in {{3, 4, 5, 6, 8}}, got {}",
                            self.bits
                        ),
                    });
                }
                if self.group_size != QUANT_GROUP_64 {
                    return Err(MistralLarge5ConfigError::Invalid {
                        field: format!("{field}.group_size"),
                        reason: format!(
                            "affine quantization requires group_size == {QUANT_GROUP_64}, got {}",
                            self.group_size
                        ),
                    });
                }
            }
            MXFP4_QUANT_MODE => {
                if self.bits != MXFP4_BITS {
                    return Err(MistralLarge5ConfigError::Invalid {
                        field: format!("{field}.bits"),
                        reason: format!(
                            "mxfp4 quantization requires bits == {MXFP4_BITS}, got {}",
                            self.bits
                        ),
                    });
                }
                if self.group_size != MXFP4_GROUP_SIZE {
                    return Err(MistralLarge5ConfigError::Invalid {
                        field: format!("{field}.group_size"),
                        reason: format!(
                            "mxfp4 quantization requires group_size == {MXFP4_GROUP_SIZE}, got {}",
                            self.group_size
                        ),
                    });
                }
            }
            other => {
                return Err(MistralLarge5ConfigError::Invalid {
                    field: format!("{field}.mode"),
                    reason: format!(
                        "unsupported quantization mode {other:?} (expected \"affine\" or \"mxfp4\")"
                    ),
                });
            }
        }
        Ok(())
    }
}

/// Top-level `quantization` section supporting mixed `affine` + `mxfp4` checkpoints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MistralLarge5QuantizationConfig {
    pub default_bits: usize,
    pub default_group_size: usize,
    pub default_mode: String,
    /// Per-tensor or per-prefix overrides (e.g. `switch_mlp.w1` -> `mxfp4`).
    pub overrides: BTreeMap<String, MistralLarge5ModuleQuantization>,
}

/// Optional native MoE-MTP (`mtp_layers.0`, depth 3) configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MistralLarge5MtpConfig {
    pub num_nextn_predict_layers: usize,
    pub depth: usize,
    pub shortcut_moe: bool,
    pub index_topk: usize,
}

/// Optional 30-layer Pixtral vision encoder configuration (`vision_config`).
#[derive(Debug, Clone, PartialEq)]
pub struct MistralLarge5VisionConfig {
    pub model_type: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub max_image_size: usize,
    pub spatial_merge_size: usize,
    pub rope_theta: f32,
    pub hidden_act: String,
    pub adapter_bias: bool,
    pub rms_norm_eps: f32,
}

impl MistralLarge5VisionConfig {
    /// Merged channel width feeding `patch_merger.merging_layer` (`merge^2 * hidden_size`).
    pub const fn merged_hidden_size(&self) -> usize {
        self.spatial_merge_size * self.spatial_merge_size * self.hidden_size
    }

    /// Build the matching [`vision::VisionProcessorConfig`] for downscale-only Pixtral planning.
    pub const fn processor_config(&self) -> vision::VisionProcessorConfig {
        vision::VisionProcessorConfig::pixtral(
            self.max_image_size as u32,
            self.patch_size as u32,
            self.spatial_merge_size as u32,
        )
    }

    /// Parse and validate a Pixtral vision encoder configuration from a companion
    /// `mmproj-*.gguf` header (`clip.projector_type == "pixtral"`).
    pub fn from_mmproj_metadata(
        meta: &MmprojHeaderMetadata,
        file: &GgufFile,
        expected_text_hidden_size: usize,
    ) -> Result<Self, MistralLarge5ConfigError> {
        if meta.projector_type != PIXTRAL_MMPROJ_PROJECTOR_TYPE {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "clip.projector_type".to_string(),
                reason: format!(
                    "expected {PIXTRAL_MMPROJ_PROJECTOR_TYPE:?}, got {:?}",
                    meta.projector_type
                ),
            });
        }
        if !meta.has_vision_encoder {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "clip.has_vision_encoder".to_string(),
                reason: "must be true for Pixtral mmproj".to_string(),
            });
        }
        if !meta.use_silu || file.metadata_bool("clip.use_gelu").unwrap_or(false) {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "clip.use_silu".to_string(),
                reason: "Pixtral mmproj requires clip.use_silu == true and clip.use_gelu != true"
                    .to_string(),
            });
        }
        if meta.projection_dim != expected_text_hidden_size {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "clip.vision.projection_dim".to_string(),
                reason: format!(
                    "mmproj projection_dim ({}) does not match text hidden_size ({expected_text_hidden_size})",
                    meta.projection_dim
                ),
            });
        }
        let hidden_size = meta.embedding_length;
        let intermediate_size = meta.feed_forward_length;
        let num_hidden_layers = meta.block_count;
        let num_attention_heads = meta.head_count;
        if hidden_size == 0
            || intermediate_size == 0
            || num_hidden_layers == 0
            || num_attention_heads == 0
            || !hidden_size.is_multiple_of(num_attention_heads)
        {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "clip.vision.*".to_string(),
                reason: format!(
                    "invalid ViT dimensions: hidden={hidden_size}, inter={intermediate_size}, layers={num_hidden_layers}, heads={num_attention_heads}"
                ),
            });
        }
        let head_dim = hidden_size / num_attention_heads;
        if head_dim == 0 || !head_dim.is_multiple_of(4) {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "clip.vision.head_dim".to_string(),
                reason: format!("head_dim ({head_dim}) must be a positive multiple of 4"),
            });
        }
        let patch_size = meta.patch_size;
        let max_image_size = file
            .metadata_u32("clip.vision.preproc_image_size")
            .map(|v| v as usize)
            .unwrap_or(meta.image_size);
        let spatial_merge_size = meta
            .spatial_merge_size
            .unwrap_or_else(|| meta.projector_scale_factor.max(1));
        if patch_size == 0 || max_image_size == 0 || spatial_merge_size == 0 {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "clip.vision.patch_size".to_string(),
                reason: "patch_size, image_size, and spatial_merge_size must be > 0".to_string(),
            });
        }
        let rope_theta = file
            .metadata_f32("clip.rope.freq_base")
            .unwrap_or(DEFAULT_VISION_ROPE_THETA);
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "clip.rope.freq_base".to_string(),
                reason: format!("expected positive finite float, got {rope_theta}"),
            });
        }
        let rms_norm_eps = meta.layer_norm_epsilon;
        if !rms_norm_eps.is_finite() || rms_norm_eps <= 0.0 {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "clip.vision.attention.layer_norm_epsilon".to_string(),
                reason: format!("expected positive finite float, got {rms_norm_eps}"),
            });
        }
        for bias_name in ["mm.1.bias", "mm.2.bias", "mm.patch_merger.bias"] {
            if file.tensor(bias_name).is_some() {
                return Err(MistralLarge5ConfigError::Invalid {
                    field: bias_name.to_string(),
                    reason:
                        "Pixtral mmproj projector biases are unsupported (adapter_bias == false)"
                            .to_string(),
                });
            }
        }
        Ok(Self {
            model_type: VISION_MODEL_TYPE.to_string(),
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            head_dim,
            patch_size,
            max_image_size,
            spatial_merge_size,
            rope_theta,
            hidden_act: "silu".to_string(),
            adapter_bias: false,
            rms_norm_eps,
        })
    }
}

/// Validated text trunk configuration for `mistral_large5`.
#[derive(Debug, Clone, PartialEq)]
pub struct MistralLarge5TextConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<MistralLarge5LayerType>,
    pub ffn_layer_types: Vec<FfnLayerType>,
    pub num_residual_streams: usize,
    pub wide_residual_max_forget: f32,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_householder: usize,
    pub linear_conv_kernel_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub v_head_dim: usize,
    pub index_topk: usize,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub indexer_norm_eps: f32,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_shared_experts: usize,
    pub moe_latent_size: usize,
    pub moe_intermediate_size: usize,
    pub intermediate_size: usize,
    pub routed_scaling_factor: f32,
    pub activation_tanh_clamp_scale: f32,
    pub scoring_func: String,
    pub router_bias_space: String,
    pub norm_topk_prob: bool,
    pub use_load_balancing_bias: bool,
    pub shortcut_moe_pos1: bool,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub tie_word_embeddings: bool,
    pub unemb_logits_in_fp32: bool,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub mtp_config: Option<MistralLarge5MtpConfig>,
}

impl MistralLarge5TextConfig {
    /// Count of GDP `linear_attention` layers (`32` in the 40L trunk).
    pub fn linear_layer_count(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&t| t == MistralLarge5LayerType::LinearAttention)
            .count()
    }

    /// Count of NoPE Sparse-MQA `full_attention` layers (`8` in the 40L trunk).
    pub fn full_attention_layer_count(&self) -> usize {
        self.layer_types
            .iter()
            .filter(|&&t| t == MistralLarge5LayerType::FullAttention)
            .count()
    }

    /// Count of LatentMoE layers (`28` in the 40L trunk).
    pub fn moe_layer_count(&self) -> usize {
        self.ffn_layer_types
            .iter()
            .filter(|&&t| t == FfnLayerType::Moe)
            .count()
    }

    /// Count of dense FFN layers (`4` in the 40L trunk).
    pub fn dense_ffn_layer_count(&self) -> usize {
        self.ffn_layer_types
            .iter()
            .filter(|&&t| t == FfnLayerType::Dense)
            .count()
    }

    /// Total GDP convolution channel count:
    /// `H * (dk + steps * (dk + dv))` (`24 * (128 + 3 * 192) = 16,896`).
    pub const fn gdp_conv_channels(&self) -> usize {
        self.linear_num_key_heads
            * (self.linear_key_head_dim
                + self.linear_num_householder
                    * (self.linear_key_head_dim + self.linear_value_head_dim))
    }

    /// Output dimension of GDP `wqkv_gate` projection (`gdp_conv_channels + H * dv`).
    pub const fn gdp_wqkv_gate_dim(&self) -> usize {
        self.gdp_conv_channels() + self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// Output dimension of GDP `w_decay_beta` projection (`H * (1 + steps)`).
    pub const fn gdp_decay_beta_dim(&self) -> usize {
        self.linear_num_key_heads * (1 + self.linear_num_householder)
    }

    /// GDP recurrent state elements per linear-attention layer (`H * dv * dk`).
    pub const fn gdp_state_elems_per_layer(&self) -> usize {
        self.linear_num_key_heads * self.linear_value_head_dim * self.linear_key_head_dim
    }

    /// GDP conv1d history elements per linear-attention layer (`channels * (kernel - 1)`).
    pub const fn gdp_conv_history_elems_per_layer(&self) -> usize {
        self.gdp_conv_channels() * self.linear_conv_kernel_dim.saturating_sub(1)
    }

    /// Total FP32 GDP state + conv history bytes across all linear layers.
    pub fn total_gdp_state_bytes(&self) -> usize {
        let per_layer = (self.gdp_state_elems_per_layer()
            + self.gdp_conv_history_elems_per_layer())
            * std::mem::size_of::<f32>();
        per_layer * self.linear_layer_count()
    }

    /// Output dimension of full-attention `qkv_proj` (`(num_q_heads + 2 * num_kv_heads) * head_dim`).
    pub const fn full_attn_qkv_dim(&self) -> usize {
        (self.num_attention_heads + 2 * self.num_key_value_heads) * self.head_dim
    }

    /// Output dimension of full-attention `Q` projection (`num_attention_heads * head_dim`).
    pub const fn full_attn_q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    /// Output dimension of GDP `o_proj` input (`linear_num_value_heads * linear_value_head_dim`).
    pub const fn gdp_o_in_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// Map a trunk layer index to its compact full-attention index (`0..full_attention_layer_count`),
    /// or `None` if `layer` is a linear-attention layer.
    pub fn full_attention_index(&self, layer: usize) -> Option<usize> {
        if self.layer_types.get(layer).copied() != Some(MistralLarge5LayerType::FullAttention) {
            return None;
        }
        Some(
            self.layer_types[..layer]
                .iter()
                .filter(|&&t| t == MistralLarge5LayerType::FullAttention)
                .count(),
        )
    }

    /// Map a trunk layer index to its compact linear-attention index (`0..linear_layer_count`),
    /// or `None` if `layer` is a full-attention layer.
    pub fn linear_attention_index(&self, layer: usize) -> Option<usize> {
        if self.layer_types.get(layer).copied() != Some(MistralLarge5LayerType::LinearAttention) {
            return None;
        }
        Some(
            self.layer_types[..layer]
                .iter()
                .filter(|&&t| t == MistralLarge5LayerType::LinearAttention)
                .count(),
        )
    }

    /// Map a trunk layer index to its compact MoE layer index (`0..moe_layer_count`),
    /// or `None` if `layer` is not an MoE layer.
    pub fn moe_layer_index(&self, layer: usize) -> Option<usize> {
        if self.ffn_layer_types.get(layer).copied() != Some(FfnLayerType::Moe) {
            return None;
        }
        Some(
            self.ffn_layer_types[..layer]
                .iter()
                .filter(|&&t| t == FfnLayerType::Moe)
                .count(),
        )
    }

    /// Per-token DSA indexer FP16 key bytes across all full-attention layers.
    pub fn dsa_indexer_bytes_per_token(&self) -> usize {
        self.full_attention_layer_count() * self.index_head_dim * std::mem::size_of::<u16>()
    }

    /// Per-expert native OCP MXFP4 byte size (`w1 + w2` packed nibbles + per-32 scales).
    pub const fn mxfp4_bytes_per_expert(&self) -> usize {
        let w1_packed = self.moe_intermediate_size * (self.moe_latent_size / 2);
        let w1_scales = self.moe_intermediate_size * (self.moe_latent_size / MXFP4_GROUP_SIZE);
        let w2_packed = self.moe_latent_size * (self.moe_intermediate_size / 2);
        let w2_scales = self.moe_latent_size * (self.moe_intermediate_size / MXFP4_GROUP_SIZE);
        w1_packed + w1_scales + w2_packed + w2_scales
    }

    /// Per-expert group-64 MLX affine byte size (`w1 + w2` packed `u32` + BF16/F16 scales & biases).
    pub const fn affine_g64_bf16_bytes_per_expert(&self, bits: usize) -> usize {
        let w1_words = (self.moe_latent_size * bits) / 32;
        let w1_groups = self.moe_latent_size / QUANT_GROUP_64;
        let w2_words = (self.moe_intermediate_size * bits) / 32;
        let w2_groups = self.moe_intermediate_size / QUANT_GROUP_64;
        let w1_bytes = self.moe_intermediate_size * (w1_words * 4 + w1_groups * 4);
        let w2_bytes = self.moe_latent_size * (w2_words * 4 + w2_groups * 4);
        w1_bytes + w2_bytes
    }

    /// Per-expert group-64 3-bit affine (`Q3G64`) byte size (`w1 + w2` + BF16 scales & biases).
    pub const fn q3_g64_bytes_per_expert(&self) -> usize {
        self.affine_g64_bf16_bytes_per_expert(3)
    }
}

/// Optional `generation_config.json` defaults for `mistral_large5`.
#[derive(Debug, Clone, PartialEq)]
pub struct MistralLarge5GenerationConfig {
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: Option<u32>,
    pub do_sample: Option<bool>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
}

impl Default for MistralLarge5GenerationConfig {
    fn default() -> Self {
        Self {
            bos_token_id: DEFAULT_BOS_TOKEN_ID,
            eos_token_ids: vec![DEFAULT_EOS_TOKEN_ID],
            pad_token_id: Some(DEFAULT_PAD_TOKEN_ID),
            do_sample: Some(true),
            temperature: Some(1.0),
            top_p: Some(1.0),
            min_p: Some(0.005),
        }
    }
}

/// Top-level validated `mistral_large5` configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct MistralLarge5Config {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub text_config: MistralLarge5TextConfig,
    pub vision_config: Option<MistralLarge5VisionConfig>,
    pub quantization: Option<MistralLarge5QuantizationConfig>,
    pub generation_config: MistralLarge5GenerationConfig,
    pub image_token_index: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
}

impl MistralLarge5Config {
    /// Load and validate `config.json` (plus optional `generation_config.json`) from `dir`.
    pub fn from_dir(dir: &Path) -> Result<Self, MistralLarge5ConfigError> {
        let config_path = dir.join("config.json");
        let raw = fs::read_to_string(&config_path).map_err(|err| MistralLarge5ConfigError::Io {
            path: config_path.clone(),
            reason: err.to_string(),
        })?;
        let mut cfg = Self::from_json_str(&raw, &config_path)?;
        let gen_path = dir.join("generation_config.json");
        if gen_path.is_file() {
            let gen_raw =
                fs::read_to_string(&gen_path).map_err(|err| MistralLarge5ConfigError::Io {
                    path: gen_path.clone(),
                    reason: err.to_string(),
                })?;
            cfg.generation_config = parse_generation_config(&gen_raw, &gen_path, &cfg.text_config)?;
        }
        Ok(cfg)
    }

    /// Parse and validate a `config.json` string (accepting both wrapped `text_config`
    /// and flat text-only `mistral_large5` layouts).
    pub fn from_json_str(raw: &str, path: &Path) -> Result<Self, MistralLarge5ConfigError> {
        let doc: JsonValue =
            serde_json::from_str(raw).map_err(|err| MistralLarge5ConfigError::Json {
                path: path.to_path_buf(),
                reason: err.to_string(),
            })?;
        let root = doc
            .as_object()
            .ok_or_else(|| MistralLarge5ConfigError::Invalid {
                field: "root".to_string(),
                reason: "config.json must be a JSON object".to_string(),
            })?;

        let model_type = root
            .get("model_type")
            .and_then(JsonValue::as_str)
            .unwrap_or_default()
            .to_string();
        let architectures: Vec<String> = root
            .get("architectures")
            .and_then(JsonValue::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(JsonValue::as_str)
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .unwrap_or_default();

        if model_type != MODEL_TYPE
            && !architectures
                .iter()
                .any(|a| a == ARCHITECTURE || a == TEXT_ONLY_ARCHITECTURE)
        {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "model_type".to_string(),
                reason: format!("expected {MODEL_TYPE:?}, got {model_type:?}"),
            });
        }

        let text_obj = match root.get("text_config") {
            Some(v) => v
                .as_object()
                .ok_or_else(|| MistralLarge5ConfigError::Invalid {
                    field: "text_config".to_string(),
                    reason: "must be a JSON object".to_string(),
                })?,
            None => root,
        };

        let text_config = parse_text_config(text_obj, root)?;
        let vision_config = match root.get("vision_config") {
            Some(v) if !v.is_null() => Some(parse_vision_config(v)?),
            _ => None,
        };
        let quantization = match root
            .get("quantization")
            .or_else(|| root.get("quantization_config"))
            .or_else(|| text_obj.get("quantization"))
        {
            Some(v) if !v.is_null() => Some(parse_quantization_config(v)?),
            _ => None,
        };

        let image_token_index = match opt_u32(root, "image_token_index", "")? {
            Some(v) => v,
            None => opt_u32(text_obj, "image_token_index", "text_config.")?
                .unwrap_or(DEFAULT_IMAGE_TOKEN_ID),
        };
        let image_break_token_id = match opt_u32(root, "image_break_token_id", "")? {
            Some(v) => v,
            None => opt_u32(text_obj, "image_break_token_id", "text_config.")?
                .unwrap_or(DEFAULT_IMAGE_BREAK_TOKEN_ID),
        };
        let image_end_token_id = match opt_u32(root, "image_end_token_id", "")? {
            Some(v) => v,
            None => opt_u32(text_obj, "image_end_token_id", "text_config.")?
                .unwrap_or(DEFAULT_IMAGE_END_TOKEN_ID),
        };

        let generation_config = MistralLarge5GenerationConfig {
            bos_token_id: text_config.bos_token_id,
            eos_token_ids: vec![text_config.eos_token_id],
            pad_token_id: Some(text_config.pad_token_id),
            ..MistralLarge5GenerationConfig::default()
        };

        Ok(Self {
            model_type: MODEL_TYPE.to_string(),
            architectures,
            text_config,
            vision_config,
            quantization,
            generation_config,
            image_token_index,
            image_break_token_id,
            image_end_token_id,
        })
    }

    /// Multimodal delimiter token IDs (`[IMG]`, `[IMG_BREAK]`, `[IMG_END]`).
    pub const fn image_token_ids(&self) -> vision::ImageTokenIds {
        vision::ImageTokenIds::new(
            self.image_token_index,
            self.image_break_token_id,
            self.image_end_token_id,
        )
    }

    /// Whether `config.json` declares a Pixtral vision encoder.
    pub const fn has_vision(&self) -> bool {
        self.vision_config.is_some()
    }

    /// Whether `config.json` declares native MoE-MTP layers.
    pub const fn has_mtp(&self) -> bool {
        self.text_config.mtp_config.is_some()
    }

    /// Native MTP speculative draft depth (`0` when MTP is absent).
    pub const fn mtp_depth(&self) -> usize {
        match &self.text_config.mtp_config {
            Some(mtp) => mtp.depth,
            None => 0,
        }
    }

    /// Estimate conservative worst-case per-expert bytes for trunk routed MoE
    /// banks from `quantization` config.
    ///
    /// When multiple per-module overrides match trunk experts (e.g. mixed
    /// precision across layers), takes the maximum per-expert footprint so
    /// capacity planning and UMA admission remain conservative. When no expert
    /// override is present and top-level `quantization` is `(affine, 4)`, uses
    /// `mxfp4_bytes_per_expert()` because dynamic 4-bit MLX checkpoints
    /// advertise top-level affine 4-bit defaults while storing routed experts
    /// in native OCP MXFP4.
    pub fn estimated_trunk_bytes_per_expert(&self) -> usize {
        let tc = &self.text_config;
        let Some(quant) = &self.quantization else {
            return tc.mxfp4_bytes_per_expert();
        };
        let override_bytes = |ov: &MistralLarge5ModuleQuantization| match ov.mode.as_str() {
            MXFP4_QUANT_MODE => tc.mxfp4_bytes_per_expert(),
            QUANT_MODE_AFFINE => tc.affine_g64_bf16_bytes_per_expert(ov.bits),
            _ => tc.mxfp4_bytes_per_expert(),
        };
        if let Some(max_bytes) = quant
            .overrides
            .iter()
            .filter_map(|(k, v)| {
                let is_mtp = k.starts_with("mtp.") || k.contains(".mtp.");
                let is_expert = k.contains(".switch_mlp.") || k.contains(".experts.");
                (!is_mtp && is_expert).then(|| override_bytes(v))
            })
            .max()
        {
            return max_bytes;
        }
        match (quant.default_mode.as_str(), quant.default_bits) {
            (MXFP4_QUANT_MODE, _) => tc.mxfp4_bytes_per_expert(),
            // Dynamic 4-bit MLX checkpoints advertise top-level affine 4-bit defaults while
            // storing routed experts in native OCP MXFP4.
            (QUANT_MODE_AFFINE, 4) => tc.mxfp4_bytes_per_expert(),
            (QUANT_MODE_AFFINE, bits) => tc.affine_g64_bf16_bytes_per_expert(bits),
            _ => tc.mxfp4_bytes_per_expert(),
        }
    }

    /// Estimate conservative worst-case per-expert bytes for native MTP routed
    /// MoE banks from `quantization` config.
    pub fn estimated_mtp_bytes_per_expert(&self) -> usize {
        let tc = &self.text_config;
        if let Some(quant) = &self.quantization {
            let override_bytes = |ov: &MistralLarge5ModuleQuantization| match ov.mode.as_str() {
                MXFP4_QUANT_MODE => tc.mxfp4_bytes_per_expert(),
                QUANT_MODE_AFFINE => tc.affine_g64_bf16_bytes_per_expert(ov.bits),
                _ => tc.mxfp4_bytes_per_expert(),
            };
            if let Some(max_bytes) = quant
                .overrides
                .iter()
                .filter_map(|(k, v)| {
                    let is_mtp = k.starts_with("mtp.") || k.contains(".mtp.");
                    let is_expert = k.contains(".switch_mlp.") || k.contains(".experts.");
                    (is_mtp && is_expert).then(|| override_bytes(v))
                })
                .max()
            {
                return max_bytes;
            }
        }
        self.estimated_trunk_bytes_per_expert()
    }

    /// Parse and validate a `nemochonk` (`NemoChonk-Nano-95B`) GGUF v3 backbone
    /// from an already-opened [`GgufShardSet`].
    pub fn from_gguf_shard_set(shards: &GgufShardSet) -> Result<Self, MistralLarge5ConfigError> {
        let primary = shards.primary();
        let arch = primary
            .metadata_str("general.architecture")
            .ok_or_else(|| MistralLarge5ConfigError::MissingField {
                field: "general.architecture".to_string(),
            })?;
        if arch != NEMOCHONK_GGUF_ARCHITECTURE {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "general.architecture".to_string(),
                reason: format!("expected {NEMOCHONK_GGUF_ARCHITECTURE:?}, got {arch:?}"),
            });
        }
        if shards.tensor("output_norm.weight").is_none()
            || shards.tensor("blk.0.attn_norm.weight").is_none()
        {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "output_norm.weight".to_string(),
                reason: "standalone nemochonk MTP drafter GGUF cannot be opened as a backbone (pair backbone GGUF with SafeTensors DFlash2)".to_string(),
            });
        }

        let block_count = gguf_req_pos_usize(primary, "nemochonk.block_count")?;
        let nextn = gguf_opt_usize(primary, "nemochonk.nextn_predict_layers")?.unwrap_or(0);
        if nextn > 1 || nextn >= block_count {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "nemochonk.nextn_predict_layers".to_string(),
                reason: format!(
                    "requires nextn_predict_layers <= 1 and < block_count ({block_count}), got {nextn}"
                ),
            });
        }
        let num_hidden_layers = block_count - nextn;
        let max_position_embeddings = gguf_req_pos_usize(primary, "nemochonk.context_length")?;
        let hidden_size = gguf_req_pos_usize(primary, "nemochonk.embedding_length")?;
        if !hidden_size.is_multiple_of(4) {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "nemochonk.embedding_length".to_string(),
                reason: format!("hidden_size ({hidden_size}) must be a multiple of 4"),
            });
        }

        let embed_tensor = shards.tensor("token_embd.weight").ok_or_else(|| {
            MistralLarge5ConfigError::MissingField {
                field: "token_embd.weight".to_string(),
            }
        })?;
        if embed_tensor.info.dims.len() != 2 {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "token_embd.weight".to_string(),
                reason: format!(
                    "expected 2D [hidden_size, vocab_size], got {:?}",
                    embed_tensor.info.dims
                ),
            });
        }
        let vocab_size = gguf_opt_usize(primary, "nemochonk.vocab_size")?
            .unwrap_or(embed_tensor.info.dims[1] as usize);
        if vocab_size == 0
            || embed_tensor.info.dims[0] != hidden_size as u64
            || embed_tensor.info.dims[1] != vocab_size as u64
        {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "token_embd.weight".to_string(),
                reason: format!(
                    "dims {:?} disagree with [hidden_size={hidden_size}, vocab_size={vocab_size}]",
                    embed_tensor.info.dims
                ),
            });
        }

        let num_residual_streams = gguf_opt_usize(primary, "nemochonk.hyper_connection.count")?
            .unwrap_or(DEFAULT_NUM_RESIDUAL_STREAMS);
        if num_residual_streams != DEFAULT_NUM_RESIDUAL_STREAMS {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "nemochonk.hyper_connection.count".to_string(),
                reason: format!(
                    "nemochonk requires hyper_connection.count == {DEFAULT_NUM_RESIDUAL_STREAMS}, got {num_residual_streams}"
                ),
            });
        }
        // GGUF pre-bakes `hc_*_mix` diagonals directly in `[0, 1]`; setting
        // `wide_residual_max_forget = 1.0` makes `1 - max_forget * sigmoid(-r) == sigmoid(r)`
        // exact with zero double-transform.
        let wide_residual_max_forget = 1.0f32;

        let rms_norm_eps = gguf_opt_pos_f32(
            primary,
            "nemochonk.attention.layer_norm_rms_epsilon",
            DEFAULT_RMS_NORM_EPS,
        )?;
        let indexer_norm_eps = gguf_opt_pos_f32(
            primary,
            "nemochonk.attention.layer_norm_epsilon",
            DEFAULT_INDEXER_NORM_EPS,
        )?;

        // Pure NoPE trunk: ignore unused boilerplate `nemochonk.rope.freq_base`,
        // fail closed only if `nemochonk.rope.dimension_count` is explicitly non-zero.
        if let Some(rope_dim) = gguf_opt_usize(primary, "nemochonk.rope.dimension_count")? {
            if rope_dim != 0 {
                return Err(MistralLarge5ConfigError::Invalid {
                    field: "nemochonk.rope.dimension_count".to_string(),
                    reason: format!(
                        "nemochonk text trunk is pure NoPE (expected absent or 0, got {rope_dim})"
                    ),
                });
            }
        }

        let num_attention_heads = gguf_req_pos_usize(primary, "nemochonk.attention.head_count")?;
        let kv_heads_per_layer = gguf_req_layer_usize_vec(
            primary,
            "nemochonk.attention.head_count_kv",
            num_hidden_layers,
        )?;
        let mut layer_types = Vec::with_capacity(num_hidden_layers);
        let mut resolved_kv_heads: Option<usize> = None;
        for (l, &kv_h) in kv_heads_per_layer.iter().enumerate() {
            if kv_h == 0 {
                layer_types.push(MistralLarge5LayerType::LinearAttention);
            } else {
                if let Some(prev) = resolved_kv_heads {
                    if prev != kv_h {
                        return Err(MistralLarge5ConfigError::Invalid {
                            field: format!("nemochonk.attention.head_count_kv[{l}]"),
                            reason: format!(
                                "inconsistent full-attention KV head count: expected {prev}, got {kv_h}"
                            ),
                        });
                    }
                } else {
                    resolved_kv_heads = Some(kv_h);
                }
                layer_types.push(MistralLarge5LayerType::FullAttention);
            }
        }
        let num_key_value_heads = resolved_kv_heads.unwrap_or(1);
        if num_key_value_heads != 1 {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "nemochonk.attention.head_count_kv".to_string(),
                reason: format!(
                    "nemochonk requires MQA num_key_value_heads == 1, got {num_key_value_heads}"
                ),
            });
        }

        let head_dim = gguf_req_pos_usize(primary, "nemochonk.attention.key_length")?;
        let v_head_dim =
            gguf_opt_usize(primary, "nemochonk.attention.value_length")?.unwrap_or(head_dim);
        if head_dim != v_head_dim || !matches!(head_dim, 64 | 128 | 256) {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "nemochonk.attention.key_length".to_string(),
                reason: format!(
                    "expected key_length == value_length in {{64, 128, 256}}, got key={head_dim}, value={v_head_dim}"
                ),
            });
        }

        let index_n_heads = gguf_opt_usize(primary, "nemochonk.attention.indexer.head_count")?
            .unwrap_or(DEFAULT_INDEX_N_HEADS);
        let index_head_dim = gguf_opt_usize(primary, "nemochonk.attention.indexer.key_length")?
            .unwrap_or(DEFAULT_INDEX_HEAD_DIM);
        let index_topk = gguf_opt_usize(primary, "nemochonk.attention.indexer.top_k")?
            .unwrap_or(DEFAULT_INDEX_TOPK);
        if index_n_heads == 0 || index_head_dim == 0 || index_topk == 0 {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "nemochonk.attention.indexer.*".to_string(),
                reason: "indexer head_count, key_length, and top_k must be > 0".to_string(),
            });
        }

        let linear_conv_kernel_dim = gguf_opt_usize(primary, "nemochonk.ssm.conv_kernel")?
            .unwrap_or(DEFAULT_LINEAR_CONV_KERNEL_DIM);
        if linear_conv_kernel_dim != DEFAULT_LINEAR_CONV_KERNEL_DIM {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "nemochonk.ssm.conv_kernel".to_string(),
                reason: format!(
                    "nemochonk requires conv_kernel == {DEFAULT_LINEAR_CONV_KERNEL_DIM}, got {linear_conv_kernel_dim}"
                ),
            });
        }
        let linear_num_key_heads = gguf_req_pos_usize(primary, "nemochonk.ssm.group_count")?;
        let linear_num_value_heads = gguf_opt_usize(primary, "nemochonk.ssm.time_step_rank")?
            .unwrap_or(linear_num_key_heads);
        if linear_num_value_heads != linear_num_key_heads {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "nemochonk.ssm.time_step_rank".to_string(),
                reason: format!(
                    "must equal nemochonk.ssm.group_count ({linear_num_key_heads}), got {linear_num_value_heads}"
                ),
            });
        }
        let linear_key_head_dim = gguf_req_pos_usize(primary, "nemochonk.ssm.state_size")?;
        if !linear_key_head_dim.is_multiple_of(4) {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "nemochonk.ssm.state_size".to_string(),
                reason: format!(
                    "linear_key_head_dim ({linear_key_head_dim}) must be a multiple of 4"
                ),
            });
        }
        let ssm_inner_size = gguf_req_pos_usize(primary, "nemochonk.ssm.inner_size")?;
        if !ssm_inner_size.is_multiple_of(linear_num_value_heads) {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "nemochonk.ssm.inner_size".to_string(),
                reason: format!(
                    "inner_size ({ssm_inner_size}) must be divisible by time_step_rank ({linear_num_value_heads})"
                ),
            });
        }
        let linear_value_head_dim = ssm_inner_size / linear_num_value_heads;
        let first_gdp = layer_types
            .iter()
            .position(|&t| t == MistralLarge5LayerType::LinearAttention);
        let linear_num_householder = if let Some(l0) = first_gdp {
            let v_name = format!("blk.{l0}.attn_v.weight");
            let v_info =
                shards
                    .tensor(&v_name)
                    .ok_or_else(|| MistralLarge5ConfigError::MissingField {
                        field: v_name.clone(),
                    })?;
            if v_info.info.dims.len() != 2
                || v_info.info.dims[0] != hidden_size as u64
                || !(v_info.info.dims[1] as usize).is_multiple_of(ssm_inner_size)
            {
                return Err(MistralLarge5ConfigError::Invalid {
                    field: v_name,
                    reason: format!(
                        "dims {:?} incompatible with [hidden_size={hidden_size}, steps * inner_size({ssm_inner_size})]",
                        v_info.info.dims
                    ),
                });
            }
            let steps = (v_info.info.dims[1] as usize) / ssm_inner_size;
            if steps == 0 || steps > 24 {
                return Err(MistralLarge5ConfigError::Invalid {
                    field: "linear_num_householder".to_string(),
                    reason: format!("derived linear_num_householder ({steps}) must be in 1..=24"),
                });
            }
            // Cross-check `attn_k`, `ssm_beta`, and `ssm_conv1d` shapes on the first GDP layer.
            let expected_k = linear_num_key_heads * steps * linear_key_head_dim;
            let k_name = format!("blk.{l0}.attn_k.weight");
            if let Some(k_info) = shards.tensor(&k_name) {
                if k_info.info.dims != [hidden_size as u64, expected_k as u64] {
                    return Err(MistralLarge5ConfigError::Invalid {
                        field: k_name,
                        reason: format!(
                            "expected dims [{hidden_size}, {expected_k}], got {:?}",
                            k_info.info.dims
                        ),
                    });
                }
            }
            let expected_beta = linear_num_key_heads * steps;
            let beta_name = format!("blk.{l0}.ssm_beta.weight");
            if let Some(b_info) = shards.tensor(&beta_name) {
                if b_info.info.dims != [hidden_size as u64, expected_beta as u64] {
                    return Err(MistralLarge5ConfigError::Invalid {
                        field: beta_name,
                        reason: format!(
                            "expected dims [{hidden_size}, {expected_beta}], got {:?}",
                            b_info.info.dims
                        ),
                    });
                }
            }
            let expected_conv_ch = linear_num_key_heads * linear_key_head_dim
                + steps * (linear_num_key_heads * linear_key_head_dim + ssm_inner_size);
            let conv_name = format!("blk.{l0}.ssm_conv1d.weight");
            if let Some(c_info) = shards.tensor(&conv_name) {
                if c_info.info.dims != [linear_conv_kernel_dim as u64, expected_conv_ch as u64] {
                    return Err(MistralLarge5ConfigError::Invalid {
                        field: conv_name,
                        reason: format!(
                            "expected dims [{linear_conv_kernel_dim}, {expected_conv_ch}], got {:?}",
                            c_info.info.dims
                        ),
                    });
                }
            }
            steps
        } else {
            DEFAULT_LINEAR_NUM_HOUSEHOLDER
        };

        let dense_lens =
            gguf_req_layer_usize_vec(primary, "nemochonk.feed_forward_length", num_hidden_layers)?;
        let moe_lens = gguf_opt_layer_usize_vec(
            primary,
            "nemochonk.expert_feed_forward_length",
            num_hidden_layers,
        )?
        .unwrap_or_else(|| vec![0usize; num_hidden_layers]);
        let mut ffn_layer_types = Vec::with_capacity(num_hidden_layers);
        let mut resolved_dense_inter: Option<usize> = None;
        let mut resolved_moe_inter: Option<usize> = None;
        for l in 0..num_hidden_layers {
            match (dense_lens[l], moe_lens[l]) {
                (0, 0) => ffn_layer_types.push(FfnLayerType::None),
                (d, 0) => {
                    if let Some(prev) = resolved_dense_inter {
                        if prev != d {
                            return Err(MistralLarge5ConfigError::Invalid {
                                field: format!("nemochonk.feed_forward_length[{l}]"),
                                reason: format!("inconsistent dense FFN length {d} vs {prev}"),
                            });
                        }
                    } else {
                        resolved_dense_inter = Some(d);
                    }
                    ffn_layer_types.push(FfnLayerType::Dense);
                }
                (0, m) => {
                    if let Some(prev) = resolved_moe_inter {
                        if prev != m {
                            return Err(MistralLarge5ConfigError::Invalid {
                                field: format!("nemochonk.expert_feed_forward_length[{l}]"),
                                reason: format!("inconsistent MoE FFN length {m} vs {prev}"),
                            });
                        }
                    } else {
                        resolved_moe_inter = Some(m);
                    }
                    ffn_layer_types.push(FfnLayerType::Moe);
                }
                (d, m) => {
                    return Err(MistralLarge5ConfigError::Invalid {
                        field: format!("nemochonk.feed_forward_length[{l}]"),
                        reason: format!(
                            "layer {l} cannot declare both dense ({d}) and MoE ({m}) feed_forward_length"
                        ),
                    });
                }
            }
        }
        let moe_intermediate_size =
            resolved_moe_inter.or(resolved_dense_inter).ok_or_else(|| {
                MistralLarge5ConfigError::Invalid {
                    field: "nemochonk.expert_feed_forward_length".to_string(),
                    reason: "at least one Dense or MoE FFN layer must have non-zero width"
                        .to_string(),
                }
            })?;
        let intermediate_size = resolved_dense_inter.unwrap_or(moe_intermediate_size);

        let n_routed_experts = gguf_req_pos_usize(primary, "nemochonk.expert_count")?;
        let num_experts_per_tok = gguf_req_pos_usize(primary, "nemochonk.expert_used_count")?;
        if num_experts_per_tok > n_routed_experts || n_routed_experts > 512 {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "nemochonk.expert_used_count".to_string(),
                reason: format!(
                    "requires 1 <= expert_used_count ({num_experts_per_tok}) <= expert_count ({n_routed_experts}) <= 512"
                ),
            });
        }
        let n_shared_experts =
            gguf_opt_usize(primary, "nemochonk.expert_shared_count")?.unwrap_or(1);
        if n_shared_experts != 1 {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "nemochonk.expert_shared_count".to_string(),
                reason: format!(
                    "nemochonk requires expert_shared_count == 1, got {n_shared_experts}"
                ),
            });
        }
        let moe_latent_size = gguf_req_pos_usize(primary, "nemochonk.moe_latent_size")?;
        if !moe_latent_size.is_multiple_of(QUANT_GROUP_64)
            || !moe_intermediate_size.is_multiple_of(QUANT_GROUP_64)
        {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "nemochonk.moe_latent_size".to_string(),
                reason: format!(
                    "moe_latent_size ({moe_latent_size}) and moe_intermediate_size ({moe_intermediate_size}) must be multiples of {QUANT_GROUP_64}"
                ),
            });
        }
        let routed_scaling_factor = gguf_opt_pos_f32(
            primary,
            "nemochonk.expert_weights_scale",
            DEFAULT_ROUTED_SCALING_FACTOR,
        )?;
        let norm_topk_prob = primary
            .metadata_bool("nemochonk.expert_weights_norm")
            .unwrap_or(true);
        if !norm_topk_prob {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "nemochonk.expert_weights_norm".to_string(),
                reason: "nemochonk requires expert_weights_norm == true".to_string(),
            });
        }
        let gating_func = primary
            .metadata_u32("nemochonk.expert_gating_func")
            .unwrap_or(LLAMA_EXPERT_GATING_FUNC_SIGMOID);
        if gating_func != LLAMA_EXPERT_GATING_FUNC_SIGMOID {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "nemochonk.expert_gating_func".to_string(),
                reason: format!(
                    "expected sigmoid ({LLAMA_EXPERT_GATING_FUNC_SIGMOID}), got {gating_func}"
                ),
            });
        }
        let router_bias_space = primary
            .metadata_str("nemochonk.router_bias_space")
            .unwrap_or("score")
            .to_string();
        if router_bias_space != "score" {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "nemochonk.router_bias_space".to_string(),
                reason: format!("expected \"score\", got {router_bias_space:?}"),
            });
        }

        let bos_token_id = primary
            .metadata_u32("tokenizer.ggml.bos_token_id")
            .unwrap_or(DEFAULT_BOS_TOKEN_ID);
        let eos_token_id = primary
            .metadata_u32("tokenizer.ggml.eos_token_id")
            .unwrap_or(DEFAULT_EOS_TOKEN_ID);
        let pad_token_id = primary
            .metadata_u32("tokenizer.ggml.padding_token_id")
            .unwrap_or(DEFAULT_PAD_TOKEN_ID);

        let mut image_token_index = DEFAULT_IMAGE_TOKEN_ID;
        let mut image_break_token_id = DEFAULT_IMAGE_BREAK_TOKEN_ID;
        let mut image_end_token_id = DEFAULT_IMAGE_END_TOKEN_ID;
        if let Some(tokens) = primary
            .metadata("tokenizer.ggml.tokens")
            .and_then(GgufMetadataValue::as_string_array)
        {
            for (idx, tok) in tokens.iter().enumerate() {
                if tok == "[IMG]" {
                    image_token_index = idx as u32;
                } else if tok == "[IMG_BREAK]" {
                    image_break_token_id = idx as u32;
                } else if tok == "[IMG_END]" {
                    image_end_token_id = idx as u32;
                }
            }
        }

        let tie_word_embeddings = shards.tensor("output.weight").is_none();
        let text_config = MistralLarge5TextConfig {
            vocab_size,
            hidden_size,
            num_hidden_layers,
            layer_types,
            ffn_layer_types,
            num_residual_streams,
            wide_residual_max_forget,
            linear_num_key_heads,
            linear_num_value_heads,
            linear_key_head_dim,
            linear_value_head_dim,
            linear_num_householder,
            linear_conv_kernel_dim,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            v_head_dim,
            index_topk,
            index_n_heads,
            index_head_dim,
            indexer_norm_eps,
            n_routed_experts,
            num_experts_per_tok,
            n_shared_experts,
            moe_latent_size,
            moe_intermediate_size,
            intermediate_size,
            routed_scaling_factor,
            activation_tanh_clamp_scale: DEFAULT_ACTIVATION_TANH_CLAMP_SCALE,
            scoring_func: "sigmoid".to_string(),
            router_bias_space,
            norm_topk_prob,
            use_load_balancing_bias: true,
            shortcut_moe_pos1: true,
            rms_norm_eps,
            max_position_embeddings,
            tie_word_embeddings,
            unemb_logits_in_fp32: true,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            mtp_config: None,
        };

        let generation_config = MistralLarge5GenerationConfig {
            bos_token_id,
            eos_token_ids: vec![eos_token_id],
            pad_token_id: Some(pad_token_id),
            ..MistralLarge5GenerationConfig::default()
        };

        Ok(Self {
            model_type: MODEL_TYPE.to_string(),
            architectures: vec![ARCHITECTURE.to_string()],
            text_config,
            vision_config: None,
            quantization: None,
            generation_config,
            image_token_index,
            image_break_token_id,
            image_end_token_id,
        })
    }

    /// Parse and validate a `nemochonk` GGUF v3 backbone from a single [`GgufFile`].
    pub fn from_gguf(file: &GgufFile) -> Result<Self, MistralLarge5ConfigError> {
        let shards = GgufShardSet::from_files(vec![file.clone()], Vec::new()).map_err(|err| {
            MistralLarge5ConfigError::Invalid {
                field: "gguf".to_string(),
                reason: err.to_string(),
            }
        })?;
        Self::from_gguf_shard_set(&shards)
    }

    /// Parse and validate a `nemochonk` GGUF v3 backbone from a `.gguf` file or directory.
    pub fn from_gguf_file(path: &Path) -> Result<Self, MistralLarge5ConfigError> {
        Self::from_gguf_path(path)
    }

    /// Parse and validate a `nemochonk` GGUF v3 backbone from a `.gguf` file or directory.
    pub fn from_gguf_path(path: &Path) -> Result<Self, MistralLarge5ConfigError> {
        let backbone_paths = discover_nemochonk_backbone_paths(path)?;
        let shards = GgufShardSet::open_explicit(&backbone_paths, &[]).map_err(|err| {
            MistralLarge5ConfigError::Io {
                path: path.to_path_buf(),
                reason: err.to_string(),
            }
        })?;
        Self::from_gguf_shard_set(&shards)
    }
}

/// Return `true` when `file` is a standalone `nemochonk` MTP drafter sidecar
/// (`general.architecture == "nemochonk"` without `output_norm.weight` or `blk.0.attn_norm.weight`).
pub fn is_nemochonk_mtp_only_gguf(file: &GgufFile) -> bool {
    file.metadata_str("general.architecture") == Some(NEMOCHONK_GGUF_ARCHITECTURE)
        && (file.tensor("output_norm.weight").is_none()
            || file.tensor("blk.0.attn_norm.weight").is_none())
}

/// Discover `nemochonk` backbone `.gguf` shard path(s) from a `.gguf` file or directory,
/// filtering out companion `mmproj`, PLE, speculator, and standalone `mtp-NemoChonk-*.gguf` sidecars.
pub(crate) fn discover_nemochonk_backbone_paths(
    path: &Path,
) -> Result<Vec<PathBuf>, MistralLarge5ConfigError> {
    if path.is_file() {
        let discovered = blocks::gguf::discover_gguf_shards(path).map_err(|err| {
            MistralLarge5ConfigError::Io {
                path: path.to_path_buf(),
                reason: err.to_string(),
            }
        })?;
        return Ok(discovered.backbone_shards);
    }
    if !path.is_dir() {
        return Err(MistralLarge5ConfigError::Io {
            path: path.to_path_buf(),
            reason: "path is neither a .gguf file nor a directory".to_string(),
        });
    }
    let mut candidates: Vec<PathBuf> = fs::read_dir(path)
        .map_err(|err| MistralLarge5ConfigError::Io {
            path: path.to_path_buf(),
            reason: err.to_string(),
        })?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        })
        .collect();
    candidates.sort();

    let mut backbones = Vec::new();
    let mut saw_mtp_only = false;
    for cand in candidates {
        let Ok(file) = GgufFile::open(&cand) else {
            continue;
        };
        if file.is_mmproj() || file.is_ple_only() || file.is_speculator_draft() {
            continue;
        }
        if file.metadata_str("general.architecture") != Some(NEMOCHONK_GGUF_ARCHITECTURE) {
            continue;
        }
        if is_nemochonk_mtp_only_gguf(&file) {
            saw_mtp_only = true;
            continue;
        }
        backbones.push(cand);
    }
    if backbones.is_empty() {
        if saw_mtp_only {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "output_norm.weight".to_string(),
                reason: "standalone nemochonk MTP drafter GGUF cannot be opened as a backbone (pair backbone GGUF with SafeTensors DFlash2)".to_string(),
            });
        }
        return Err(MistralLarge5ConfigError::Io {
            path: path.to_path_buf(),
            reason: "no nemochonk backbone .gguf files found in directory".to_string(),
        });
    }
    // If the directory holds multiple split shards for the first backbone, delegate to
    // `discover_gguf_shards` on the first sorted backbone file so split ordering is verified.
    if backbones.len() == 1 {
        return Ok(backbones);
    }
    if let Ok(disc) = blocks::gguf::discover_gguf_shards(&backbones[0]) {
        if !disc.backbone_shards.is_empty() {
            return Ok(disc.backbone_shards);
        }
    }
    Ok(vec![backbones.remove(0)])
}

/// Fast path probe returning `true` when `path` is a `nemochonk` GGUF v3 backbone
/// file or a directory containing one (excluding standalone MTP / `mmproj` sidecars).
pub fn is_mistral_large5_gguf_path(path: &Path) -> bool {
    if path.is_file() {
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            return false;
        };
        if !ext.eq_ignore_ascii_case("gguf") {
            return false;
        }
        let Ok(file) = GgufFile::open(path) else {
            return false;
        };
        return !file.is_mmproj()
            && !file.is_ple_only()
            && !file.is_speculator_draft()
            && file.metadata_str("general.architecture") == Some(NEMOCHONK_GGUF_ARCHITECTURE)
            && !is_nemochonk_mtp_only_gguf(&file);
    }
    if path.is_dir() {
        return discover_nemochonk_backbone_paths(path).is_ok();
    }
    false
}

fn gguf_opt_usize(file: &GgufFile, key: &str) -> Result<Option<usize>, MistralLarge5ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    let n = val
        .as_usize()
        .ok_or_else(|| MistralLarge5ConfigError::Invalid {
            field: key.to_string(),
            reason: format!("expected non-negative integer, got {val:?}"),
        })?;
    Ok(Some(n))
}

fn gguf_req_pos_usize(file: &GgufFile, key: &str) -> Result<usize, MistralLarge5ConfigError> {
    let n = gguf_opt_usize(file, key)?.ok_or_else(|| MistralLarge5ConfigError::MissingField {
        field: key.to_string(),
    })?;
    if n == 0 {
        return Err(MistralLarge5ConfigError::Invalid {
            field: key.to_string(),
            reason: "must be > 0".to_string(),
        });
    }
    Ok(n)
}

fn gguf_opt_pos_f32(
    file: &GgufFile,
    key: &str,
    default: f32,
) -> Result<f32, MistralLarge5ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(default);
    };
    let f = val
        .as_f32()
        .or_else(|| val.as_f64().map(|v| v as f32))
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| MistralLarge5ConfigError::Invalid {
            field: key.to_string(),
            reason: format!("expected positive finite float, got {val:?}"),
        })?;
    Ok(f)
}

fn gguf_opt_layer_usize_vec(
    file: &GgufFile,
    key: &str,
    layers: usize,
) -> Result<Option<Vec<usize>>, MistralLarge5ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    if let Some(arr) = val.as_u32_array() {
        if arr.len() < layers {
            return Err(MistralLarge5ConfigError::Invalid {
                field: key.to_string(),
                reason: format!("array length {} < num_hidden_layers ({layers})", arr.len()),
            });
        }
        return Ok(Some(arr[..layers].iter().map(|&v| v as usize).collect()));
    }
    if let Some(arr) = val.as_i32_array() {
        if arr.len() < layers {
            return Err(MistralLarge5ConfigError::Invalid {
                field: key.to_string(),
                reason: format!("array length {} < num_hidden_layers ({layers})", arr.len()),
            });
        }
        let mut out = Vec::with_capacity(layers);
        for (idx, &v) in arr[..layers].iter().enumerate() {
            if v < 0 {
                return Err(MistralLarge5ConfigError::Invalid {
                    field: format!("{key}[{idx}]"),
                    reason: format!("expected non-negative integer, got {v}"),
                });
            }
            out.push(v as usize);
        }
        return Ok(Some(out));
    }
    if let Some(scalar) = val.as_usize() {
        return Ok(Some(vec![scalar; layers]));
    }
    Err(MistralLarge5ConfigError::Invalid {
        field: key.to_string(),
        reason: format!("expected u32/i32 array or scalar integer, got {val:?}"),
    })
}

fn gguf_req_layer_usize_vec(
    file: &GgufFile,
    key: &str,
    layers: usize,
) -> Result<Vec<usize>, MistralLarge5ConfigError> {
    gguf_opt_layer_usize_vec(file, key, layers)?.ok_or_else(|| {
        MistralLarge5ConfigError::MissingField {
            field: key.to_string(),
        }
    })
}

/// Fast directory probe returning `true` when `path/config.json` identifies a
/// `mistral_large5` checkpoint.
pub fn is_mistral_large5_dir(path: &Path) -> bool {
    let config_path = path.join("config.json");
    let Ok(raw) = fs::read_to_string(&config_path) else {
        return false;
    };
    let Ok(doc) = serde_json::from_str::<JsonValue>(&raw) else {
        return false;
    };
    let Some(root) = doc.as_object() else {
        return false;
    };
    if root.get("model_type").and_then(JsonValue::as_str) == Some(MODEL_TYPE) {
        return true;
    }
    if root
        .get("text_config")
        .and_then(|v| v.get("model_type"))
        .and_then(JsonValue::as_str)
        == Some(MODEL_TYPE)
    {
        return true;
    }
    root.get("architectures")
        .and_then(JsonValue::as_array)
        .is_some_and(|arr| {
            arr.iter().any(|v| {
                matches!(
                    v.as_str(),
                    Some(ARCHITECTURE) | Some(TEXT_ONLY_ARCHITECTURE)
                )
            })
        })
}

fn req_usize(
    obj: &serde_json::Map<String, JsonValue>,
    field: &str,
    prefix: &str,
) -> Result<usize, MistralLarge5ConfigError> {
    let val = obj
        .get(field)
        .ok_or_else(|| MistralLarge5ConfigError::MissingField {
            field: format!("{prefix}{field}"),
        })?;
    let n = val
        .as_u64()
        .ok_or_else(|| MistralLarge5ConfigError::Invalid {
            field: format!("{prefix}{field}"),
            reason: format!("expected non-negative integer, got {val}"),
        })?;
    usize::try_from(n).map_err(|_| MistralLarge5ConfigError::Invalid {
        field: format!("{prefix}{field}"),
        reason: "integer out of platform usize range".to_string(),
    })
}

fn req_pos_usize(
    obj: &serde_json::Map<String, JsonValue>,
    field: &str,
    prefix: &str,
) -> Result<usize, MistralLarge5ConfigError> {
    let n = req_usize(obj, field, prefix)?;
    if n == 0 {
        return Err(MistralLarge5ConfigError::Invalid {
            field: format!("{prefix}{field}"),
            reason: "must be > 0".to_string(),
        });
    }
    Ok(n)
}

fn opt_usize(
    obj: &serde_json::Map<String, JsonValue>,
    field: &str,
    prefix: &str,
) -> Result<Option<usize>, MistralLarge5ConfigError> {
    match obj.get(field) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| MistralLarge5ConfigError::Invalid {
                    field: format!("{prefix}{field}"),
                    reason: format!("expected non-negative integer, got {v}"),
                })?;
            usize::try_from(n)
                .map(Some)
                .map_err(|_| MistralLarge5ConfigError::Invalid {
                    field: format!("{prefix}{field}"),
                    reason: "integer out of platform usize range".to_string(),
                })
        }
    }
}

fn opt_pos_f32(
    obj: &serde_json::Map<String, JsonValue>,
    field: &str,
    prefix: &str,
    default: f32,
) -> Result<f32, MistralLarge5ConfigError> {
    let Some(val) = obj.get(field).filter(|v| !v.is_null()) else {
        return Ok(default);
    };
    let f = val
        .as_f64()
        .map(|v| v as f32)
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| MistralLarge5ConfigError::Invalid {
            field: format!("{prefix}{field}"),
            reason: format!("expected positive finite float, got {val}"),
        })?;
    Ok(f)
}

fn opt_bool(
    obj: &serde_json::Map<String, JsonValue>,
    field: &str,
    prefix: &str,
    default: bool,
) -> Result<bool, MistralLarge5ConfigError> {
    match obj.get(field) {
        None | Some(JsonValue::Null) => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| MistralLarge5ConfigError::Invalid {
                field: format!("{prefix}{field}"),
                reason: format!("expected boolean, got {v}"),
            }),
    }
}

fn opt_u32(
    obj: &serde_json::Map<String, JsonValue>,
    field: &str,
    prefix: &str,
) -> Result<Option<u32>, MistralLarge5ConfigError> {
    match obj.get(field) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => {
            let n = v
                .as_u64()
                .and_then(|u| u32::try_from(u).ok())
                .ok_or_else(|| MistralLarge5ConfigError::Invalid {
                    field: format!("{prefix}{field}"),
                    reason: format!("expected u32 integer, got {v}"),
                })?;
            Ok(Some(n))
        }
    }
}

fn parse_text_config(
    text: &serde_json::Map<String, JsonValue>,
    root: &serde_json::Map<String, JsonValue>,
) -> Result<MistralLarge5TextConfig, MistralLarge5ConfigError> {
    let p = "text_config.";
    let vocab_size = req_pos_usize(text, "vocab_size", p)?;
    let hidden_size = req_pos_usize(text, "hidden_size", p)?;
    let num_hidden_layers = req_pos_usize(text, "num_hidden_layers", p)?;

    let raw_layer_types = text
        .get("layer_types")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| MistralLarge5ConfigError::MissingField {
            field: "text_config.layer_types".to_string(),
        })?;
    if raw_layer_types.len() != num_hidden_layers {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.layer_types".to_string(),
            reason: format!(
                "length ({}) disagrees with num_hidden_layers ({num_hidden_layers})",
                raw_layer_types.len()
            ),
        });
    }
    let mut layer_types = Vec::with_capacity(num_hidden_layers);
    for (idx, val) in raw_layer_types.iter().enumerate() {
        let s = val
            .as_str()
            .ok_or_else(|| MistralLarge5ConfigError::Invalid {
                field: format!("text_config.layer_types[{idx}]"),
                reason: "expected string".to_string(),
            })?;
        layer_types.push(MistralLarge5LayerType::parse(s, idx)?);
    }

    let raw_ffn_types = text
        .get("ffn_layer_types")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| MistralLarge5ConfigError::MissingField {
            field: "text_config.ffn_layer_types".to_string(),
        })?;
    if raw_ffn_types.len() != num_hidden_layers {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.ffn_layer_types".to_string(),
            reason: format!(
                "length ({}) disagrees with num_hidden_layers ({num_hidden_layers})",
                raw_ffn_types.len()
            ),
        });
    }
    let mut ffn_layer_types = Vec::with_capacity(num_hidden_layers);
    for (idx, val) in raw_ffn_types.iter().enumerate() {
        let s = val
            .as_str()
            .ok_or_else(|| MistralLarge5ConfigError::Invalid {
                field: format!("text_config.ffn_layer_types[{idx}]"),
                reason: "expected string".to_string(),
            })?;
        ffn_layer_types.push(FfnLayerType::parse(s, idx)?);
    }

    let num_residual_streams =
        opt_usize(text, "num_residual_streams", p)?.unwrap_or(DEFAULT_NUM_RESIDUAL_STREAMS);
    if num_residual_streams != DEFAULT_NUM_RESIDUAL_STREAMS {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.num_residual_streams".to_string(),
            reason: format!(
                "mistral_large5 requires num_residual_streams == {DEFAULT_NUM_RESIDUAL_STREAMS}, got {num_residual_streams}"
            ),
        });
    }
    let wide_residual_max_forget = opt_pos_f32(
        text,
        "wide_residual_max_forget",
        p,
        DEFAULT_WIDE_RESIDUAL_MAX_FORGET,
    )?;
    if wide_residual_max_forget > 1.0 {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.wide_residual_max_forget".to_string(),
            reason: format!("must be in (0.0, 1.0], got {wide_residual_max_forget}"),
        });
    }

    let linear_num_key_heads = req_pos_usize(text, "linear_num_key_heads", p)?;
    let linear_num_value_heads =
        opt_usize(text, "linear_num_value_heads", p)?.unwrap_or(linear_num_key_heads);
    if linear_num_key_heads != linear_num_value_heads {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.linear_num_value_heads".to_string(),
            reason: format!(
                "must equal linear_num_key_heads ({linear_num_key_heads}), got {linear_num_value_heads}"
            ),
        });
    }
    let linear_key_head_dim = req_pos_usize(text, "linear_key_head_dim", p)?;
    let linear_value_head_dim = req_pos_usize(text, "linear_value_head_dim", p)?;
    let linear_num_householder =
        opt_usize(text, "linear_num_householder", p)?.unwrap_or(DEFAULT_LINEAR_NUM_HOUSEHOLDER);
    if linear_num_householder == 0 || linear_num_householder > 24 {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.linear_num_householder".to_string(),
            reason: format!("must be in 1..=24, got {linear_num_householder}"),
        });
    }
    let linear_conv_kernel_dim =
        opt_usize(text, "linear_conv_kernel_dim", p)?.unwrap_or(DEFAULT_LINEAR_CONV_KERNEL_DIM);
    if linear_conv_kernel_dim == 0 || linear_conv_kernel_dim > 64 {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.linear_conv_kernel_dim".to_string(),
            reason: format!("must be in 1..=64, got {linear_conv_kernel_dim}"),
        });
    }
    if let Some(lb) = text.get("linear_decay_lower_bound") {
        if !lb.is_null() {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "text_config.linear_decay_lower_bound".to_string(),
                reason: "non-null linear_decay_lower_bound is unsupported".to_string(),
            });
        }
    }

    let num_attention_heads = req_pos_usize(text, "num_attention_heads", p)?;
    let num_key_value_heads = req_pos_usize(text, "num_key_value_heads", p)?;
    if num_key_value_heads != 1 {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.num_key_value_heads".to_string(),
            reason: format!(
                "mistral_large5 requires MQA num_key_value_heads == 1, got {num_key_value_heads}"
            ),
        });
    }
    let head_dim = req_pos_usize(text, "head_dim", p)?;
    let v_head_dim = opt_usize(text, "v_head_dim", p)?.unwrap_or(head_dim);
    if v_head_dim != head_dim {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.v_head_dim".to_string(),
            reason: format!("must equal head_dim ({head_dim}), got {v_head_dim}"),
        });
    }

    let index_topk = opt_usize(text, "index_topk", p)?.unwrap_or(DEFAULT_INDEX_TOPK);
    let index_n_heads = opt_usize(text, "index_n_heads", p)?.unwrap_or(DEFAULT_INDEX_N_HEADS);
    let index_head_dim = opt_usize(text, "index_head_dim", p)?.unwrap_or(DEFAULT_INDEX_HEAD_DIM);
    if index_topk == 0 || index_n_heads == 0 || index_head_dim == 0 {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.index_*".to_string(),
            reason: "index_topk, index_n_heads, and index_head_dim must be > 0".to_string(),
        });
    }
    let indexer_norm_eps = opt_pos_f32(text, "indexer_norm_eps", p, DEFAULT_INDEXER_NORM_EPS)?;

    let n_routed_experts = req_pos_usize(text, "n_routed_experts", p)?;
    let num_experts_per_tok = req_pos_usize(text, "num_experts_per_tok", p)?;
    if num_experts_per_tok > n_routed_experts || n_routed_experts > 512 {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.num_experts_per_tok".to_string(),
            reason: format!(
                "requires 1 <= num_experts_per_tok ({num_experts_per_tok}) <= n_routed_experts ({n_routed_experts}) <= 512"
            ),
        });
    }
    let n_shared_experts = opt_usize(text, "n_shared_experts", p)?.unwrap_or(1);
    if n_shared_experts != 1 {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.n_shared_experts".to_string(),
            reason: format!(
                "mistral_large5 requires n_shared_experts == 1, got {n_shared_experts}"
            ),
        });
    }
    let moe_latent_size = req_pos_usize(text, "moe_latent_size", p)?;
    let moe_intermediate_size = req_pos_usize(text, "moe_intermediate_size", p)?;
    if !moe_latent_size.is_multiple_of(MXFP4_GROUP_SIZE)
        || !moe_intermediate_size.is_multiple_of(QUANT_GROUP_64)
    {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.moe_latent_size".to_string(),
            reason: format!(
                "moe_latent_size ({moe_latent_size}) must be a multiple of {MXFP4_GROUP_SIZE} and moe_intermediate_size ({moe_intermediate_size}) a multiple of {QUANT_GROUP_64}"
            ),
        });
    }
    let intermediate_size = req_pos_usize(text, "intermediate_size", p)?;
    let routed_scaling_factor = opt_pos_f32(
        text,
        "routed_scaling_factor",
        p,
        DEFAULT_ROUTED_SCALING_FACTOR,
    )?;
    let activation_tanh_clamp_scale = opt_pos_f32(
        text,
        "activation_tanh_clamp_scale",
        p,
        DEFAULT_ACTIVATION_TANH_CLAMP_SCALE,
    )?;

    let scoring_func = text
        .get("scoring_func")
        .and_then(JsonValue::as_str)
        .unwrap_or("sigmoid")
        .to_string();
    if scoring_func != "sigmoid" {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.scoring_func".to_string(),
            reason: format!("expected \"sigmoid\", got {scoring_func:?}"),
        });
    }
    let router_bias_space = text
        .get("router_bias_space")
        .and_then(JsonValue::as_str)
        .unwrap_or("score")
        .to_string();
    if router_bias_space != "score" {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.router_bias_space".to_string(),
            reason: format!("expected \"score\", got {router_bias_space:?}"),
        });
    }
    let norm_topk_prob = opt_bool(text, "norm_topk_prob", p, true)?;
    if !norm_topk_prob {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.norm_topk_prob".to_string(),
            reason: "mistral_large5 requires norm_topk_prob == true".to_string(),
        });
    }
    let use_load_balancing_bias = opt_bool(text, "use_load_balancing_bias", p, true)?;
    if !use_load_balancing_bias {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.use_load_balancing_bias".to_string(),
            reason: "mistral_large5 requires use_load_balancing_bias == true".to_string(),
        });
    }
    let shortcut_moe_pos1 = opt_bool(text, "shortcut_moe_pos1", p, true)?;
    if !shortcut_moe_pos1 {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.shortcut_moe_pos1".to_string(),
            reason: "mistral_large5 requires shortcut_moe_pos1 == true".to_string(),
        });
    }

    let tie_word_embeddings = opt_bool(text, "tie_word_embeddings", p, false)?;
    if tie_word_embeddings {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.tie_word_embeddings".to_string(),
            reason: "mistral_large5 requires tie_word_embeddings == false".to_string(),
        });
    }
    let unemb_logits_in_fp32 = opt_bool(text, "unemb_logits_in_fp32", p, true)?;
    let rms_norm_eps = opt_pos_f32(text, "rms_norm_eps", p, DEFAULT_RMS_NORM_EPS)?;
    let max_position_embeddings =
        opt_usize(text, "max_position_embeddings", p)?.unwrap_or(1_048_576);
    if max_position_embeddings == 0 {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "text_config.max_position_embeddings".to_string(),
            reason: "must be > 0".to_string(),
        });
    }

    let bos_token_id = match opt_u32(text, "bos_token_id", p)? {
        Some(v) => v,
        None => opt_u32(root, "bos_token_id", "")?.unwrap_or(DEFAULT_BOS_TOKEN_ID),
    };
    let eos_token_id = match opt_u32(text, "eos_token_id", p)? {
        Some(v) => v,
        None => opt_u32(root, "eos_token_id", "")?.unwrap_or(DEFAULT_EOS_TOKEN_ID),
    };
    let pad_token_id = match opt_u32(text, "pad_token_id", p)? {
        Some(v) => v,
        None => opt_u32(root, "pad_token_id", "")?.unwrap_or(DEFAULT_PAD_TOKEN_ID),
    };

    let mtp_config = parse_mtp_config(text, root, index_topk)?;

    Ok(MistralLarge5TextConfig {
        vocab_size,
        hidden_size,
        num_hidden_layers,
        layer_types,
        ffn_layer_types,
        num_residual_streams,
        wide_residual_max_forget,
        linear_num_key_heads,
        linear_num_value_heads,
        linear_key_head_dim,
        linear_value_head_dim,
        linear_num_householder,
        linear_conv_kernel_dim,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        v_head_dim,
        index_topk,
        index_n_heads,
        index_head_dim,
        indexer_norm_eps,
        n_routed_experts,
        num_experts_per_tok,
        n_shared_experts,
        moe_latent_size,
        moe_intermediate_size,
        intermediate_size,
        routed_scaling_factor,
        activation_tanh_clamp_scale,
        scoring_func,
        router_bias_space,
        norm_topk_prob,
        use_load_balancing_bias,
        shortcut_moe_pos1,
        rms_norm_eps,
        max_position_embeddings,
        tie_word_embeddings,
        unemb_logits_in_fp32,
        bos_token_id,
        eos_token_id,
        pad_token_id,
        mtp_config,
    })
}

fn parse_mtp_config(
    text: &serde_json::Map<String, JsonValue>,
    root: &serde_json::Map<String, JsonValue>,
    default_index_topk: usize,
) -> Result<Option<MistralLarge5MtpConfig>, MistralLarge5ConfigError> {
    let explicit_obj = text
        .get("mtp_config")
        .or_else(|| root.get("mtp_config"))
        .filter(|v| !v.is_null());
    let num_nextn = opt_usize(text, "num_nextn_predict_layers", "text_config.")?
        .or(opt_usize(text, "mtp_num_hidden_layers", "text_config.")?)
        .or(opt_usize(root, "num_nextn_predict_layers", "")?);

    if explicit_obj.is_none() && num_nextn.unwrap_or(0) == 0 {
        return Ok(None);
    }

    if let Some(val) = explicit_obj {
        let obj = val
            .as_object()
            .ok_or_else(|| MistralLarge5ConfigError::Invalid {
                field: "mtp_config".to_string(),
                reason: "must be a JSON object".to_string(),
            })?;
        let layers = opt_usize(obj, "num_nextn_predict_layers", "mtp_config.")?
            .or(num_nextn)
            .unwrap_or(1);
        if layers == 0 {
            return Ok(None);
        }
        if layers > 1 {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "mtp_config.num_nextn_predict_layers".to_string(),
                reason: format!("mistral_large5 supports at most 1 MTP layer, got {layers}"),
            });
        }
        let depth = opt_usize(obj, "depth", "mtp_config.")?
            .or(opt_usize(obj, "mtp_depth", "mtp_config.")?)
            .unwrap_or(DEFAULT_MTP_DEPTH);
        if depth == 0 {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "mtp_config.depth".to_string(),
                reason: "must be > 0".to_string(),
            });
        }
        let shortcut_moe = opt_bool(obj, "shortcut_moe", "mtp_config.", true)?;
        if !shortcut_moe {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "mtp_config.shortcut_moe".to_string(),
                reason: "mistral_large5 requires mtp_config.shortcut_moe == true".to_string(),
            });
        }
        let index_topk = opt_usize(obj, "index_topk", "mtp_config.")?.unwrap_or(default_index_topk);
        if index_topk == 0 {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "mtp_config.index_topk".to_string(),
                reason: "must be > 0".to_string(),
            });
        }
        Ok(Some(MistralLarge5MtpConfig {
            num_nextn_predict_layers: layers,
            depth,
            shortcut_moe,
            index_topk,
        }))
    } else {
        let layers = num_nextn.unwrap_or(1);
        if layers > 1 {
            return Err(MistralLarge5ConfigError::Invalid {
                field: "mtp_config.num_nextn_predict_layers".to_string(),
                reason: format!("mistral_large5 supports at most 1 MTP layer, got {layers}"),
            });
        }
        Ok(Some(MistralLarge5MtpConfig {
            num_nextn_predict_layers: layers,
            depth: DEFAULT_MTP_DEPTH,
            shortcut_moe: true,
            index_topk: default_index_topk,
        }))
    }
}

fn parse_vision_config(
    val: &JsonValue,
) -> Result<MistralLarge5VisionConfig, MistralLarge5ConfigError> {
    let obj = val
        .as_object()
        .ok_or_else(|| MistralLarge5ConfigError::Invalid {
            field: "vision_config".to_string(),
            reason: "must be a JSON object".to_string(),
        })?;
    let p = "vision_config.";
    let model_type = obj
        .get("model_type")
        .and_then(JsonValue::as_str)
        .unwrap_or(VISION_MODEL_TYPE)
        .to_string();
    if model_type != VISION_MODEL_TYPE {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "vision_config.model_type".to_string(),
            reason: format!("expected {VISION_MODEL_TYPE:?}, got {model_type:?}"),
        });
    }
    let hidden_size = req_pos_usize(obj, "hidden_size", p)?;
    let intermediate_size = req_pos_usize(obj, "intermediate_size", p)?;
    let num_hidden_layers = req_pos_usize(obj, "num_hidden_layers", p)?;
    let num_attention_heads = req_pos_usize(obj, "num_attention_heads", p)?;
    let head_dim = opt_usize(obj, "head_dim", p)?.unwrap_or(hidden_size / num_attention_heads);
    if head_dim == 0 || head_dim * num_attention_heads != hidden_size || !head_dim.is_multiple_of(4)
    {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "vision_config.head_dim".to_string(),
            reason: format!(
                "head_dim ({head_dim}) must be a multiple of 4 with head_dim * num_attention_heads == hidden_size ({hidden_size})"
            ),
        });
    }
    let patch_size = opt_usize(obj, "patch_size", p)?.unwrap_or(14);
    let max_image_size = opt_usize(obj, "max_image_size", p)?
        .or(opt_usize(obj, "image_size", p)?)
        .unwrap_or(1540);
    let spatial_merge_size = opt_usize(obj, "spatial_merge_size", p)?.unwrap_or(2);
    if patch_size == 0 || max_image_size == 0 || spatial_merge_size == 0 {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "vision_config.patch_size".to_string(),
            reason: "patch_size, max_image_size, and spatial_merge_size must be > 0".to_string(),
        });
    }
    let rope_theta = opt_pos_f32(obj, "rope_theta", p, DEFAULT_VISION_ROPE_THETA)?;
    let hidden_act = obj
        .get("hidden_act")
        .and_then(JsonValue::as_str)
        .unwrap_or("silu")
        .to_string();
    if hidden_act != "silu" {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "vision_config.hidden_act".to_string(),
            reason: format!(
                "mistral_large5 Pixtral vision requires hidden_act == \"silu\", got {hidden_act:?}"
            ),
        });
    }
    let adapter_bias = opt_bool(obj, "adapter_bias", p, false)?;
    if adapter_bias {
        return Err(MistralLarge5ConfigError::Invalid {
            field: "vision_config.adapter_bias".to_string(),
            reason: "mistral_large5 Pixtral vision requires adapter_bias == false".to_string(),
        });
    }
    let rms_norm_eps = opt_pos_f32(obj, "rms_norm_eps", p, DEFAULT_RMS_NORM_EPS)?;

    Ok(MistralLarge5VisionConfig {
        model_type,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        head_dim,
        patch_size,
        max_image_size,
        spatial_merge_size,
        rope_theta,
        hidden_act,
        adapter_bias,
        rms_norm_eps,
    })
}

fn parse_quantization_config(
    val: &JsonValue,
) -> Result<MistralLarge5QuantizationConfig, MistralLarge5ConfigError> {
    let obj = val
        .as_object()
        .ok_or_else(|| MistralLarge5ConfigError::Invalid {
            field: "quantization".to_string(),
            reason: "must be a JSON object".to_string(),
        })?;
    let default_mode = obj
        .get("mode")
        .and_then(JsonValue::as_str)
        .unwrap_or(QUANT_MODE_AFFINE)
        .to_string();
    let default_bits = opt_usize(obj, "bits", "quantization.")?.unwrap_or(4);
    let default_group_size = opt_usize(obj, "group_size", "quantization.")?.unwrap_or_else(|| {
        if default_mode == MXFP4_QUANT_MODE {
            MXFP4_GROUP_SIZE
        } else {
            QUANT_GROUP_64
        }
    });
    MistralLarge5ModuleQuantization {
        bits: default_bits,
        group_size: default_group_size,
        mode: default_mode.clone(),
    }
    .validate("quantization")?;

    let mut overrides = BTreeMap::new();
    for (k, v) in obj {
        if matches!(k.as_str(), "bits" | "group_size" | "mode" | "quant_method") {
            continue;
        }
        if let Some(sub) = v.as_object() {
            let mode = sub
                .get("mode")
                .and_then(JsonValue::as_str)
                .unwrap_or(&default_mode)
                .to_string();
            let bits =
                opt_usize(sub, "bits", &format!("quantization.{k}."))?.unwrap_or(default_bits);
            let group_size = opt_usize(sub, "group_size", &format!("quantization.{k}."))?
                .unwrap_or_else(|| {
                    if mode == MXFP4_QUANT_MODE {
                        MXFP4_GROUP_SIZE
                    } else {
                        default_group_size
                    }
                });
            let entry = MistralLarge5ModuleQuantization {
                bits,
                group_size,
                mode,
            };
            entry.validate(&format!("quantization.{k}"))?;
            overrides.insert(k.clone(), entry);
        }
    }

    Ok(MistralLarge5QuantizationConfig {
        default_bits,
        default_group_size,
        default_mode,
        overrides,
    })
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum EosField {
    Single(u32),
    Many(Vec<u32>),
}

#[derive(Debug, Deserialize)]
struct RawGenerationConfig {
    bos_token_id: Option<u32>,
    eos_token_id: Option<EosField>,
    pad_token_id: Option<u32>,
    do_sample: Option<bool>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    min_p: Option<f32>,
}

fn parse_generation_config(
    raw: &str,
    path: &Path,
    text: &MistralLarge5TextConfig,
) -> Result<MistralLarge5GenerationConfig, MistralLarge5ConfigError> {
    let parsed: RawGenerationConfig =
        serde_json::from_str(raw).map_err(|err| MistralLarge5ConfigError::Json {
            path: path.to_path_buf(),
            reason: err.to_string(),
        })?;
    let eos_token_ids = match parsed.eos_token_id {
        Some(EosField::Single(id)) => vec![id],
        Some(EosField::Many(ids)) if !ids.is_empty() => ids,
        _ => vec![text.eos_token_id],
    };
    Ok(MistralLarge5GenerationConfig {
        bos_token_id: parsed.bos_token_id.unwrap_or(text.bos_token_id),
        eos_token_ids,
        pad_token_id: parsed.pad_token_id.or(Some(text.pad_token_id)),
        do_sample: parsed.do_sample,
        temperature: parsed.temperature,
        top_p: parsed.top_p,
        min_p: parsed.min_p,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config_json() -> String {
        r#"{
            "architectures": ["MistralLarge5ForConditionalGeneration"],
            "model_type": "mistral_large5",
            "image_token_index": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "text_config": {
                "model_type": "mistral_large5",
                "vocab_size": 262144,
                "hidden_size": 3072,
                "num_hidden_layers": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "ffn_layer_types": ["dense", "dense", "none", "moe"],
                "num_residual_streams": 3,
                "wide_residual_max_forget": 0.1,
                "linear_num_key_heads": 24,
                "linear_num_value_heads": 24,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 64,
                "linear_num_householder": 3,
                "linear_conv_kernel_dim": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 1,
                "head_dim": 256,
                "v_head_dim": 256,
                "index_topk": 2048,
                "index_n_heads": 4,
                "index_head_dim": 128,
                "indexer_norm_eps": 1e-6,
                "n_routed_experts": 512,
                "num_experts_per_tok": 10,
                "n_shared_experts": 1,
                "moe_latent_size": 768,
                "moe_intermediate_size": 4096,
                "intermediate_size": 12288,
                "routed_scaling_factor": 3.16,
                "activation_tanh_clamp_scale": 16.0,
                "scoring_func": "sigmoid",
                "router_bias_space": "score",
                "norm_topk_prob": true,
                "use_load_balancing_bias": true,
                "shortcut_moe_pos1": true,
                "rms_norm_eps": 1e-5,
                "tie_word_embeddings": false,
                "unemb_logits_in_fp32": true,
                "mtp_config": {
                    "num_nextn_predict_layers": 1,
                    "depth": 3,
                    "shortcut_moe": true,
                    "index_topk": 2048
                }
            },
            "vision_config": {
                "model_type": "pixtral",
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "num_hidden_layers": 30,
                "num_attention_heads": 16,
                "head_dim": 128,
                "patch_size": 14,
                "image_size": 1540,
                "spatial_merge_size": 2,
                "rope_theta": 10000.0
            },
            "quantization": {
                "bits": 4,
                "group_size": 64,
                "mode": "affine",
                "language_model.model.layers.3.mlp.switch_mlp.w1": {
                    "bits": 4,
                    "group_size": 32,
                    "mode": "mxfp4"
                }
            }
        }"#
        .to_string()
    }

    #[test]
    fn parses_canonical_wrapped_and_flat_configs() {
        let cfg =
            MistralLarge5Config::from_json_str(&sample_config_json(), Path::new("config.json"))
                .expect("valid wrapped config");
        assert_eq!(cfg.text_config.linear_layer_count(), 3);
        assert_eq!(cfg.text_config.full_attention_layer_count(), 1);
        assert_eq!(cfg.text_config.moe_layer_count(), 1);
        assert_eq!(cfg.text_config.dense_ffn_layer_count(), 2);
        assert_eq!(cfg.text_config.gdp_conv_channels(), 16_896);
        assert_eq!(cfg.text_config.gdp_wqkv_gate_dim(), 18_432);
        assert_eq!(cfg.text_config.gdp_decay_beta_dim(), 96);
        assert_eq!(cfg.text_config.full_attn_qkv_dim(), 18 * 256);
        assert_eq!(cfg.text_config.full_attention_index(3), Some(0));
        assert_eq!(cfg.text_config.moe_layer_index(3), Some(0));
        assert_eq!(cfg.mtp_depth(), 3);
        assert!(cfg.has_vision());
        assert_eq!(
            cfg.vision_config.as_ref().unwrap().merged_hidden_size(),
            8192
        );
        let q = cfg.quantization.as_ref().expect("quantization");
        assert_eq!(q.default_mode, "affine");
        assert_eq!(
            q.overrides["language_model.model.layers.3.mlp.switch_mlp.w1"].mode,
            "mxfp4"
        );

        // Flat text-only layout also parses cleanly.
        let flat_val: JsonValue = serde_json::from_str(&sample_config_json()).unwrap();
        let flat_raw = serde_json::to_string(&flat_val["text_config"]).unwrap();
        let flat = MistralLarge5Config::from_json_str(&flat_raw, Path::new("flat.json"))
            .expect("valid flat config");
        assert!(!flat.has_vision());
        assert_eq!(flat.text_config.num_hidden_layers, 4);
    }

    #[test]
    fn rejects_invalid_geometry_and_quantization() {
        for (path_key, bad_val) in [
            ("num_key_value_heads", serde_json::json!(2)),
            ("num_residual_streams", serde_json::json!(4)),
            ("tie_word_embeddings", serde_json::json!(true)),
            ("scoring_func", serde_json::json!("softmax")),
            ("router_bias_space", serde_json::json!("logit")),
            ("norm_topk_prob", serde_json::json!(false)),
            ("shortcut_moe_pos1", serde_json::json!(false)),
            ("head_dim", serde_json::json!(128)), // disagrees with v_head_dim=256
            ("linear_num_value_heads", serde_json::json!(12)),
        ] {
            let mut doc: JsonValue = serde_json::from_str(&sample_config_json()).unwrap();
            doc["text_config"][path_key] = bad_val;
            let raw = serde_json::to_string(&doc).unwrap();
            assert!(
                MistralLarge5Config::from_json_str(&raw, Path::new("bad.json")).is_err(),
                "expected rejection for bad `{path_key}`"
            );
        }

        // Fail-closed MTP config rejections.
        for (mtp_key, bad_val) in [
            ("num_nextn_predict_layers", serde_json::json!(2)),
            ("shortcut_moe", serde_json::json!(false)),
        ] {
            let mut doc: JsonValue = serde_json::from_str(&sample_config_json()).unwrap();
            doc["text_config"]["mtp_config"][mtp_key] = bad_val;
            let raw = serde_json::to_string(&doc).unwrap();
            assert!(
                MistralLarge5Config::from_json_str(&raw, Path::new("bad_mtp.json")).is_err(),
                "expected rejection for bad mtp_config.`{mtp_key}`"
            );
        }

        // Fail-closed Pixtral vision config rejections.
        for (vis_key, bad_val) in [
            ("hidden_act", serde_json::json!("gelu")),
            ("adapter_bias", serde_json::json!(true)),
        ] {
            let mut doc: JsonValue = serde_json::from_str(&sample_config_json()).unwrap();
            doc["vision_config"][vis_key] = bad_val;
            let raw = serde_json::to_string(&doc).unwrap();
            assert!(
                MistralLarge5Config::from_json_str(&raw, Path::new("bad_vis.json")).is_err(),
                "expected rejection for bad vision_config.`{vis_key}`"
            );
        }

        // Bad mxfp4 group_size rejected.
        let mut doc: JsonValue = serde_json::from_str(&sample_config_json()).unwrap();
        doc["quantization"]["language_model.model.layers.3.mlp.switch_mlp.w1"]["group_size"] =
            serde_json::json!(64);
        let raw = serde_json::to_string(&doc).unwrap();
        assert!(MistralLarge5Config::from_json_str(&raw, Path::new("bad_q.json")).is_err());

        // Unsupported affine bit width (e.g. 2-bit) rejected.
        let mut doc2: JsonValue = serde_json::from_str(&sample_config_json()).unwrap();
        doc2["quantization"]["bits"] = serde_json::json!(2);
        let raw2 = serde_json::to_string(&doc2).unwrap();
        assert!(MistralLarge5Config::from_json_str(&raw2, Path::new("bad_bits.json")).is_err());
    }

    #[test]
    fn parses_q3_g64_config_and_computes_exact_expert_bytes() {
        let mut doc: JsonValue = serde_json::from_str(&sample_config_json()).unwrap();
        doc["quantization"] = serde_json::json!({
            "bits": 3,
            "group_size": 64,
            "mode": "affine",
            "language_model.model.layers.0.mlp.w1": { "bits": 8, "group_size": 64, "mode": "affine" },
            "language_model.mtp.layers.0.mlp.switch_mlp.w1": { "bits": 4, "group_size": 32, "mode": "mxfp4" },
            "language_model.mtp.layers.0.mlp.switch_mlp.w2": { "bits": 4, "group_size": 32, "mode": "mxfp4" }
        });
        let raw = serde_json::to_string(&doc).unwrap();
        let cfg = MistralLarge5Config::from_json_str(&raw, Path::new("q3.json"))
            .expect("valid Q3G64 config");
        let tc = &cfg.text_config;
        assert_eq!(tc.q3_g64_bytes_per_expert(), 2_752_512);
        assert_eq!(cfg.estimated_trunk_bytes_per_expert(), 2_752_512);
        assert_eq!(
            cfg.estimated_mtp_bytes_per_expert(),
            tc.mxfp4_bytes_per_expert()
        );
    }

    #[test]
    fn mixed_expert_overrides_use_conservative_max_and_opt_u32_fails_closed() {
        let mut doc: JsonValue = serde_json::from_str(&sample_config_json()).unwrap();
        doc["quantization"] = serde_json::json!({
            "bits": 4,
            "group_size": 64,
            "mode": "affine",
            "language_model.model.layers.0.mlp.switch_mlp.w1": { "bits": 4, "group_size": 32, "mode": "mxfp4" },
            "language_model.model.layers.1.mlp.switch_mlp.w1": { "bits": 8, "group_size": 64, "mode": "affine" }
        });
        let raw = serde_json::to_string(&doc).unwrap();
        let cfg = MistralLarge5Config::from_json_str(&raw, Path::new("mixed_experts.json"))
            .expect("valid mixed expert config");
        assert_eq!(
            cfg.estimated_trunk_bytes_per_expert(),
            cfg.text_config.affine_g64_bf16_bytes_per_expert(8),
            "mixed expert overrides must report conservative worst-case max"
        );

        let mut bad_tok: JsonValue = serde_json::from_str(&sample_config_json()).unwrap();
        bad_tok["text_config"]["bos_token_id"] = serde_json::json!(-5);
        let raw_bad = serde_json::to_string(&bad_tok).unwrap();
        assert!(
            MistralLarge5Config::from_json_str(&raw_bad, Path::new("bad_bos.json")).is_err(),
            "malformed negative bos_token_id must fail closed"
        );
    }
}
