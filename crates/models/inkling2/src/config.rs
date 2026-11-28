//! `Inkling2Loop` model configuration parsed and validated from Hugging Face and
//! `mlx-community` `config.json` files.

use std::collections::BTreeSet;
use std::fmt;
use std::path::Path;

use blocks::looped::LoopSchedule;
use blocks::moe::{MoeActivation, MoeRouterConfig};
use blocks::swa::SwaWindowConfig;
use serde::Deserialize;

/// Supported Hugging Face `architectures` declarations for `Inkling2Loop`.
pub const ARCHITECTURES: &[&str] = &[
    "Inkling2LoopForConditionalGeneration",
    "Inkling2LoopForCausalLM",
];

/// Top-level `model_type` for `Inkling2Loop` checkpoints.
pub const MODEL_TYPE: &str = "inkling2_loop";

/// Nested `text_config.model_type` for `Inkling2Loop` checkpoints.
pub const TEXT_MODEL_TYPE: &str = "inkling2_loop_text";

/// Nested `vision_config.model_type` for `Inkling2Loop` checkpoints.
pub const VISION_MODEL_TYPE: &str = "inkling2_vision";

/// Stop token identifier(s) declared in `config.json` (scalar or list).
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

/// Looped middle-cycle configuration (`text_config.loop_config`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Inkling2LoopConfig {
    /// Inclusive start physical layer of the looped core (e.g. `6`).
    pub core_start: usize,
    /// Exclusive end physical layer of the looped core (e.g. `18`).
    pub core_end: usize,
    /// Number of middle-cycle passes (e.g. `3`).
    pub num_passes: usize,
    /// Bottleneck rank of the tanh message controllers (e.g. `64`).
    pub gate_rank: usize,
    /// Whether dynamic variable-pass looping is enabled (`false` for `Inkling-2-Mini`).
    #[serde(default)]
    pub is_varloop: bool,
}

fn default_rms_norm_eps() -> f32 {
    1e-6
}

fn default_true() -> bool {
    true
}

fn default_sconv_kernel_size() -> usize {
    4
}

fn default_route_scale() -> f32 {
    1.0
}

/// Language-model backbone configuration (`text_config`).
#[derive(Debug, Clone, Deserialize)]
pub struct Inkling2TextConfig {
    #[serde(default)]
    pub model_type: String,
    #[serde(default, alias = "max_position_embeddings")]
    pub model_max_length: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    #[serde(default)]
    pub unpadded_vocab_size: Option<usize>,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    #[serde(default)]
    pub q_bias: bool,
    #[serde(default)]
    pub o_bias: bool,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f32,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_true")]
    pub use_value_norm_no_gamma: bool,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub local_layer_ids: Vec<usize>,
    #[serde(default = "default_sconv_kernel_size")]
    pub sconv_kernel_size: usize,
    #[serde(default)]
    pub final_logit_softcapping: Option<f32>,
    #[serde(default)]
    pub swa_head_dim: Option<usize>,
    #[serde(default)]
    pub swa_num_attention_heads: Option<usize>,
    #[serde(default)]
    pub swa_num_key_value_heads: Option<usize>,
    pub sliding_window_size: usize,
    pub n_layers_per_attn_res_block: usize,
    #[serde(default = "default_true")]
    pub attn_res_normalize_values: bool,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub n_shared_experts: usize,
    pub intermediate_size: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    #[serde(default = "default_route_scale")]
    pub route_scale: f32,
    #[serde(default = "default_true")]
    pub use_gate_bias: bool,
    pub loop_config: Inkling2LoopConfig,
    #[serde(default)]
    pub eos_token_id: Option<DeclaredStops>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
}

impl Inkling2TextConfig {
    /// Active output vocabulary size (`unpadded_vocab_size` when declared, otherwise `vocab_size`).
    pub fn effective_vocab_size(&self) -> usize {
        self.unpadded_vocab_size.unwrap_or(self.vocab_size)
    }

    /// Concatenated query projection width (`num_attention_heads * head_dim`).
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    /// Concatenated key/value projection width (`num_key_value_heads * head_dim`).
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    /// Concatenated relative-position query width (`num_attention_heads * d_rel`).
    pub fn r_dim(&self) -> usize {
        self.num_attention_heads * self.d_rel
    }

    /// Whether `physical_layer` uses sliding-window local attention (`true`) vs global attention (`false`).
    pub fn is_local_layer(&self, physical_layer: usize) -> bool {
        self.local_layer_ids.contains(&physical_layer)
    }
}

/// Optional multimodal vision encoder configuration (`vision_config`).
#[derive(Debug, Clone, Deserialize)]
pub struct Inkling2VisionConfig {
    #[serde(default)]
    pub model_type: String,
    pub text_hidden_size: usize,
    pub temporal_patch_size: usize,
    pub native_patch_size: usize,
    pub adapter_merge_size: usize,
    pub projection_hidden_dim: usize,
    #[serde(default)]
    pub projector_bias: bool,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub mlp_ratio: f32,
    pub posemb_grid_size: usize,
    pub layer_norm_eps: f32,
}

impl Inkling2VisionConfig {
    /// Width of one visual attention head (`hidden_size / num_attention_heads`).
    pub const fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// Intermediate MLP width (`round(hidden_size * mlp_ratio)`).
    pub fn intermediate_size(&self) -> usize {
        ((self.hidden_size as f64) * f64::from(self.mlp_ratio)).round() as usize
    }

    /// Flattened RGB patch vector length (`3 * native_patch_size * native_patch_size`).
    pub const fn patch_dim(&self) -> usize {
        3 * self.native_patch_size * self.native_patch_size
    }

    /// Spatial-merge concatenated hidden width (`hidden_size * adapter_merge_size^2`).
    pub const fn merged_hidden_size(&self) -> usize {
        self.hidden_size * self.adapter_merge_size * self.adapter_merge_size
    }
}

/// Optional DSpark Multi-Token Prediction drafter configuration (`mtp_config`).
#[derive(Debug, Clone, Deserialize)]
pub struct Inkling2MtpConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    #[serde(default)]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub q_bias: bool,
    #[serde(default)]
    pub o_bias: bool,
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    #[serde(default)]
    pub local_layer_ids: Vec<usize>,
    pub sliding_window_size: usize,
    pub block_size: usize,
    pub markov_rank: usize,
    #[serde(default)]
    pub markov_head_type: String,
    #[serde(default)]
    pub target_layer_ids: Vec<usize>,
}

#[derive(Debug, Deserialize)]
struct RawTopConfig {
    #[serde(default)]
    architectures: Vec<String>,
    #[serde(default)]
    model_type: String,
    #[serde(default)]
    eos_token_id: Option<DeclaredStops>,
    #[serde(default)]
    image_token_id: Option<u32>,
    #[serde(default)]
    text_config: Option<serde_json::Value>,
    #[serde(default)]
    vision_config: Option<serde_json::Value>,
    #[serde(default)]
    mtp_config: Option<serde_json::Value>,
}

/// Why an `Inkling2Loop` `config.json` document could not be parsed or accepted.
#[derive(Debug)]
pub enum ConfigError {
    /// Failed to read `config.json` from disk.
    Io {
        path: std::path::PathBuf,
        source: std::io::Error,
    },
    /// Malformed JSON syntax or missing required field.
    Json(serde_json::Error),
    /// Unsupported `architectures` entry.
    UnsupportedArchitecture(String),
    /// Unsupported `model_type`.
    UnsupportedModelType(String),
    /// Inconsistent or unusable architectural parameter.
    Invalid(String),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(formatter, "cannot read {}: {source}", path.display())
            }
            Self::Json(err) => write!(formatter, "config.json is not valid: {err}"),
            Self::UnsupportedArchitecture(arch) => {
                write!(
                    formatter,
                    "architecture '{arch}' is not supported by inkling2"
                )
            }
            Self::UnsupportedModelType(kind) => {
                write!(
                    formatter,
                    "model_type '{kind}' is not supported by inkling2"
                )
            }
            Self::Invalid(reason) => write!(formatter, "config.json is invalid: {reason}"),
        }
    }
}

impl std::error::Error for ConfigError {}

/// Validated `Inkling2Loop` configuration.
#[derive(Debug, Clone)]
pub struct Inkling2Config {
    /// Declared Hugging Face architectures.
    pub architectures: Vec<String>,
    /// Declared top-level `model_type`.
    pub model_type: String,
    /// Validated `Inkling2Loop` text backbone configuration.
    pub text: Inkling2TextConfig,
    /// Optional validated multimodal vision tower configuration.
    pub vision: Option<Inkling2VisionConfig>,
    /// Optional validated DSpark MTP drafter configuration.
    pub mtp: Option<Inkling2MtpConfig>,
    /// Top-level stop token declaration.
    pub eos_token_id: Option<DeclaredStops>,
    /// Optional multimodal image placeholder token ID.
    pub image_token_id: Option<u32>,
}

impl Inkling2Config {
    /// Read, parse, and validate `config.json` from `path` (accepts either a directory or file path).
    pub fn from_path(path: &Path) -> Result<Self, ConfigError> {
        let file_path = if path.is_dir() {
            path.join("config.json")
        } else {
            path.to_path_buf()
        };
        let document = std::fs::read_to_string(&file_path).map_err(|source| ConfigError::Io {
            path: file_path,
            source,
        })?;
        Self::from_json(&document)
    }

    /// Parse and validate a `config.json` string.
    pub fn from_json(document: &str) -> Result<Self, ConfigError> {
        let value: serde_json::Value = serde_json::from_str(document).map_err(ConfigError::Json)?;
        let raw: RawTopConfig = serde_json::from_value(value.clone()).map_err(ConfigError::Json)?;

        if !raw.architectures.is_empty()
            && !raw
                .architectures
                .iter()
                .any(|arch| ARCHITECTURES.contains(&arch.as_str()))
        {
            return Err(ConfigError::UnsupportedArchitecture(
                raw.architectures.join(", "),
            ));
        }

        let is_flat_text = raw.text_config.is_none();
        if raw.model_type.is_empty() {
            return Err(ConfigError::Invalid(
                "missing required 'model_type' field".to_string(),
            ));
        }
        if raw.model_type != MODEL_TYPE && !(is_flat_text && raw.model_type == TEXT_MODEL_TYPE) {
            return Err(ConfigError::UnsupportedModelType(raw.model_type));
        }

        let text_body = raw.text_config.unwrap_or(value);
        let text: Inkling2TextConfig =
            serde_json::from_value(text_body).map_err(ConfigError::Json)?;

        let vision = match raw.vision_config {
            Some(v) => Some(serde_json::from_value::<Inkling2VisionConfig>(v).map_err(
                |error| ConfigError::Invalid(format!("vision_config is malformed: {error}")),
            )?),
            None => None,
        };

        let mtp =
            match raw.mtp_config {
                Some(m) => Some(serde_json::from_value::<Inkling2MtpConfig>(m).map_err(
                    |error| ConfigError::Invalid(format!("mtp_config is malformed: {error}")),
                )?),
                None => None,
            };

        let config = Self {
            architectures: raw.architectures,
            model_type: raw.model_type,
            text,
            vision,
            mtp,
            eos_token_id: raw.eos_token_id,
            image_token_id: raw.image_token_id,
        };
        config.validate()?;
        Ok(config)
    }

    /// Build the validated [`LoopSchedule`] from `text.loop_config`.
    pub fn loop_schedule(&self) -> Result<LoopSchedule, ConfigError> {
        LoopSchedule::new(
            self.text.num_hidden_layers,
            self.text.loop_config.core_start,
            self.text.loop_config.core_end,
            self.text.loop_config.num_passes,
        )
        .map_err(|err| ConfigError::Invalid(err.to_string()))
    }

    /// Build the validated [`SwaWindowConfig`] for local sliding-window layers.
    pub fn swa_window_config(&self) -> Result<SwaWindowConfig, ConfigError> {
        let head_dim = self.text.swa_head_dim.unwrap_or(self.text.head_dim);
        let kv_heads = self
            .text
            .swa_num_key_value_heads
            .unwrap_or(self.text.num_key_value_heads);
        SwaWindowConfig::new(self.text.sliding_window_size, head_dim, kv_heads)
            .map_err(|err| ConfigError::Invalid(err.to_string()))
    }

    /// Build the validated [`MoeRouterConfig`] for routed sparse MoE layers.
    pub fn moe_router_config(&self) -> Result<MoeRouterConfig, ConfigError> {
        let cfg = MoeRouterConfig {
            num_experts: self.text.n_routed_experts,
            top_k: self.text.num_experts_per_tok,
            route_scale: self.text.route_scale,
            norm_topk_prob: true,
        };
        cfg.validate()
            .map_err(|err| ConfigError::Invalid(err.to_string()))?;
        Ok(cfg)
    }

    /// Build the softcapped `SITU` [`MoeActivation`] configured for this checkpoint.
    pub fn moe_activation(&self) -> MoeActivation {
        MoeActivation::Situ {
            gate_softcap: self.text.mlp_gate_softcap,
            up_softcap: self.text.mlp_up_softcap,
        }
    }

    /// Whether `physical_layer` is declared in `local_layer_ids` (SWA).
    pub fn is_local_layer(&self, physical_layer: usize) -> bool {
        self.text.is_local_layer(physical_layer)
    }

    /// Union of top-level and `text_config` stop token IDs.
    pub fn stop_ids(&self) -> BTreeSet<u32> {
        let mut set = self
            .eos_token_id
            .as_ref()
            .map(DeclaredStops::to_set)
            .unwrap_or_default();
        if let Some(text_stops) = &self.text.eos_token_id {
            set.extend(text_stops.to_set());
        }
        set
    }

    fn validate(&self) -> Result<(), ConfigError> {
        let invalid = |msg: &str| Err(ConfigError::Invalid(msg.to_string()));
        let t = &self.text;

        if !t.model_type.is_empty() && t.model_type != TEXT_MODEL_TYPE && t.model_type != MODEL_TYPE
        {
            return Err(ConfigError::UnsupportedModelType(t.model_type.clone()));
        }

        for (field, val) in [
            ("hidden_size", t.hidden_size),
            ("num_hidden_layers", t.num_hidden_layers),
            ("vocab_size", t.vocab_size),
            ("num_attention_heads", t.num_attention_heads),
            ("num_key_value_heads", t.num_key_value_heads),
            ("head_dim", t.head_dim),
            ("d_rel", t.d_rel),
            ("rel_extent", t.rel_extent),
            ("log_scaling_n_floor", t.log_scaling_n_floor),
            ("sconv_kernel_size", t.sconv_kernel_size),
            ("sliding_window_size", t.sliding_window_size),
            ("n_layers_per_attn_res_block", t.n_layers_per_attn_res_block),
            ("n_routed_experts", t.n_routed_experts),
            ("num_experts_per_tok", t.num_experts_per_tok),
            ("intermediate_size", t.intermediate_size),
            ("loop_config.gate_rank", t.loop_config.gate_rank),
        ] {
            if val == 0 {
                return Err(ConfigError::Invalid(format!("{field} must be non-zero")));
            }
        }

        if t.q_bias || t.o_bias {
            return invalid("q_bias and o_bias are not supported by Inkling2Loop");
        }
        if t.n_shared_experts != 0 {
            return invalid("non-zero n_shared_experts is not supported by Inkling2Loop");
        }
        if t.loop_config.is_varloop {
            return invalid("loop_config.is_varloop = true is not supported");
        }
        if !t.use_value_norm_no_gamma {
            return invalid("use_value_norm_no_gamma = false is not supported");
        }

        if !t.num_attention_heads.is_multiple_of(t.num_key_value_heads) {
            return invalid("num_attention_heads must be divisible by num_key_value_heads");
        }
        if let Some(swa_hd) = t.swa_head_dim {
            if swa_hd != t.head_dim {
                return invalid("swa_head_dim must match head_dim");
            }
        }
        if let Some(swa_qh) = t.swa_num_attention_heads {
            if swa_qh != t.num_attention_heads {
                return invalid("swa_num_attention_heads must match num_attention_heads");
            }
        }
        if let Some(swa_kvh) = t.swa_num_key_value_heads {
            if swa_kvh != t.num_key_value_heads {
                return invalid("swa_num_key_value_heads must match num_key_value_heads");
            }
        }

        if let Some(unpadded) = t.unpadded_vocab_size {
            if unpadded == 0 || unpadded > t.vocab_size {
                return invalid("unpadded_vocab_size must be in 1..=vocab_size");
            }
        }

        let mut seen_local = BTreeSet::new();
        for &layer_id in &t.local_layer_ids {
            if layer_id >= t.num_hidden_layers {
                return Err(ConfigError::Invalid(format!(
                    "local_layer_ids entry {layer_id} exceeds num_hidden_layers ({})",
                    t.num_hidden_layers
                )));
            }
            if !seen_local.insert(layer_id) {
                return Err(ConfigError::Invalid(format!(
                    "duplicate layer {layer_id} in local_layer_ids"
                )));
            }
        }

        for (field, val) in [
            ("rms_norm_eps", t.rms_norm_eps),
            ("qk_l2_clip_threshold", t.qk_l2_clip_threshold),
            ("rel_l2_clip_threshold", t.rel_l2_clip_threshold),
            ("mlp_gate_softcap", t.mlp_gate_softcap),
            ("mlp_up_softcap", t.mlp_up_softcap),
            ("route_scale", t.route_scale),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(ConfigError::Invalid(format!(
                    "{field} must be finite and strictly positive"
                )));
            }
        }
        if !t.log_scaling_alpha.is_finite() || t.log_scaling_alpha < 0.0 {
            return invalid("log_scaling_alpha must be finite and non-negative");
        }
        if let Some(cap) = t.final_logit_softcapping {
            if !cap.is_finite() || cap <= 0.0 {
                return invalid("final_logit_softcapping must be finite and strictly positive");
            }
        }

        let schedule = self.loop_schedule()?;
        let total_visits = schedule
            .total_virtual_layers()
            .map_err(|e| ConfigError::Invalid(e.to_string()))?;
        self.swa_window_config()?;
        self.moe_router_config()?;
        self.moe_activation()
            .validate()
            .map_err(|e| ConfigError::Invalid(e.to_string()))?;

        if let Some(img_tok) = self.image_token_id {
            if (img_tok as usize) >= t.vocab_size {
                return invalid("image_token_id must be less than vocab_size");
            }
        }

        if let Some(vis) = &self.vision {
            if !vis.model_type.is_empty() && vis.model_type != VISION_MODEL_TYPE {
                return Err(ConfigError::Invalid(format!(
                    "unsupported vision_config.model_type '{}'",
                    vis.model_type
                )));
            }
            if vis.text_hidden_size != t.hidden_size {
                return invalid(
                    "vision_config.text_hidden_size must match text_config.hidden_size",
                );
            }
            if vis.hidden_size == 0
                || vis.num_hidden_layers == 0
                || vis.num_attention_heads == 0
                || !vis.hidden_size.is_multiple_of(vis.num_attention_heads)
                || vis.native_patch_size == 0
                || vis.temporal_patch_size == 0
                || vis.adapter_merge_size == 0
                || !vis.mlp_ratio.is_finite()
                || vis.mlp_ratio <= 0.0
                || !vis.layer_norm_eps.is_finite()
                || vis.layer_norm_eps <= 0.0
            {
                return invalid("vision_config has zero or unusable geometry");
            }
        }

        if let Some(mtp) = &self.mtp {
            if mtp.hidden_size != t.hidden_size {
                return invalid("mtp_config.hidden_size must match text_config.hidden_size");
            }
            if mtp.num_hidden_layers == 0
                || mtp.num_attention_heads == 0
                || mtp.num_key_value_heads == 0
                || !mtp
                    .num_attention_heads
                    .is_multiple_of(mtp.num_key_value_heads)
                || mtp.head_dim == 0
                || mtp.intermediate_size == 0
                || mtp.sliding_window_size == 0
                || mtp.block_size < 2
                || mtp.markov_rank == 0
                || !mtp.rope_theta.is_finite()
                || mtp.rope_theta <= 0.0
                || !mtp.rms_norm_eps.is_finite()
                || mtp.rms_norm_eps <= 0.0
            {
                return invalid("mtp_config has zero or invalid dimensions");
            }
            for &lid in &mtp.local_layer_ids {
                if lid >= mtp.num_hidden_layers {
                    return invalid("mtp_config.local_layer_ids entry exceeds num_hidden_layers");
                }
            }
            for &visit_id in &mtp.target_layer_ids {
                if visit_id > total_visits {
                    return invalid(
                        "mtp_config.target_layer_ids entry exceeds total virtual visits",
                    );
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HF_INKLING2_MINI_CONFIG: &str = r#"{
      "dtype": "bfloat16",
      "architectures": ["Inkling2LoopForConditionalGeneration"],
      "model_type": "inkling2_loop",
      "eos_token_id": 200006,
      "text_config": {
        "model_type": "inkling2_loop_text",
        "model_max_length": 1048576,
        "torch_dtype": "bfloat16",
        "hidden_size": 2304,
        "num_hidden_layers": 24,
        "vocab_size": 201024,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "d_rel": 16,
        "rel_extent": 1024,
        "q_bias": false,
        "o_bias": false,
        "log_scaling_n_floor": 8192,
        "log_scaling_alpha": 0.1,
        "rms_norm_eps": 1e-06,
        "use_value_norm_no_gamma": true,
        "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0,
        "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
        "sconv_kernel_size": 4,
        "unpadded_vocab_size": 200058,
        "final_logit_softcapping": 30.0,
        "swa_head_dim": 128,
        "swa_num_attention_heads": 24,
        "swa_num_key_value_heads": 8,
        "sliding_window_size": 1024,
        "n_layers_per_attn_res_block": 6,
        "attn_res_normalize_values": true,
        "n_routed_experts": 128,
        "num_experts_per_tok": 8,
        "n_shared_experts": 0,
        "intermediate_size": 1152,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "use_gate_bias": true,
        "loop_config": {
          "core_start": 6,
          "core_end": 18,
          "num_passes": 3,
          "gate_rank": 64,
          "is_varloop": false
        }
      },
      "vision_config": {
        "model_type": "inkling2_vision",
        "text_hidden_size": 2304,
        "temporal_patch_size": 2,
        "native_patch_size": 20,
        "adapter_merge_size": 2,
        "projection_hidden_dim": 4096,
        "projector_bias": false,
        "hidden_size": 1024,
        "num_hidden_layers": 23,
        "num_attention_heads": 16,
        "mlp_ratio": 4.0,
        "posemb_grid_size": 32,
        "layer_norm_eps": 1e-05
      },
      "mtp_config": {
        "hidden_size": 2304,
        "num_hidden_layers": 3,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 9216,
        "max_position_embeddings": 1048576,
        "torch_dtype": "bfloat16",
        "q_bias": false,
        "o_bias": false,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0,
        "local_layer_ids": [0, 2],
        "sliding_window_size": 1024,
        "block_size": 8,
        "markov_rank": 256,
        "markov_head_type": "rnn_hidden",
        "target_layer_ids": [5, 23, 41, 48]
      }
    }"#;

    #[test]
    fn parses_official_hf_and_mlx_inkling2_mini_configs_and_builds_block_primitives() {
        let cfg = Inkling2Config::from_json(HF_INKLING2_MINI_CONFIG).expect("HF config parses");
        assert_eq!(cfg.model_type, "inkling2_loop");
        assert_eq!(cfg.text.hidden_size, 2304);
        assert_eq!(cfg.text.num_hidden_layers, 24);
        assert_eq!(cfg.text.vocab_size, 201_024);
        assert_eq!(cfg.text.effective_vocab_size(), 200_058);
        assert_eq!(cfg.stop_ids(), BTreeSet::from([200_006]));
        assert!(cfg.is_local_layer(0));
        assert!(!cfg.is_local_layer(5));
        assert!(cfg.is_local_layer(6));
        assert!(!cfg.is_local_layer(11));
        assert!(!cfg.is_local_layer(17));
        assert!(!cfg.is_local_layer(23));

        let sched = cfg.loop_schedule().unwrap();
        assert_eq!(sched.total_virtual_layers().unwrap(), 48);
        assert_eq!(sched.layer_visit_count(6).unwrap(), 3);
        assert_eq!(sched.layer_visit_count(5).unwrap(), 1);

        let swa = cfg.swa_window_config().unwrap();
        assert_eq!(swa.window_size, 1024);
        assert_eq!(swa.head_dim, 128);
        assert_eq!(swa.num_kv_heads, 8);

        let router = cfg.moe_router_config().unwrap();
        assert_eq!(router.num_experts, 128);
        assert_eq!(router.top_k, 8);
        assert_eq!(router.route_scale, 8.0);

        assert_eq!(
            cfg.moe_activation(),
            MoeActivation::Situ {
                gate_softcap: 4.0,
                up_softcap: 25.0,
            }
        );

        let mtp = cfg.mtp.as_ref().expect("mtp_config present");
        assert_eq!(mtp.block_size, 8);
        assert_eq!(mtp.markov_rank, 256);
        assert_eq!(mtp.target_layer_ids, vec![5, 23, 41, 48]);

        // MLX config adds `quantization` and `quantization_config` blocks at top level.
        let mut mlx_val: serde_json::Value = serde_json::from_str(HF_INKLING2_MINI_CONFIG).unwrap();
        mlx_val["quantization"] =
            serde_json::json!({"group_size": 64, "bits": 4, "mode": "affine"});
        mlx_val["quantization_config"] =
            serde_json::json!({"group_size": 64, "bits": 4, "mode": "affine"});
        let mlx_cfg = Inkling2Config::from_json(&mlx_val.to_string()).expect("MLX config parses");
        assert_eq!(mlx_cfg.text.loop_config.gate_rank, 64);
    }

    #[test]
    fn rejects_malformed_and_inconsistent_configs_with_descriptive_errors() {
        let base: serde_json::Value = serde_json::from_str(HF_INKLING2_MINI_CONFIG).unwrap();

        let mut bad_arch = base.clone();
        bad_arch["architectures"] = serde_json::json!(["Qwen3_5ForConditionalGeneration"]);
        assert!(matches!(
            Inkling2Config::from_json(&bad_arch.to_string()),
            Err(ConfigError::UnsupportedArchitecture(_))
        ));

        let mut bad_type = base.clone();
        bad_type["model_type"] = serde_json::json!("qwen3_5");
        assert!(matches!(
            Inkling2Config::from_json(&bad_type.to_string()),
            Err(ConfigError::UnsupportedModelType(_))
        ));

        let mut bad_loop = base.clone();
        bad_loop["text_config"]["loop_config"]["core_end"] = serde_json::json!(30);
        assert!(matches!(
            Inkling2Config::from_json(&bad_loop.to_string()),
            Err(ConfigError::Invalid(msg)) if msg.contains("core_end")
        ));

        let mut bad_local = base.clone();
        bad_local["text_config"]["local_layer_ids"] = serde_json::json!([0, 24]);
        assert!(matches!(
            Inkling2Config::from_json(&bad_local.to_string()),
            Err(ConfigError::Invalid(msg)) if msg.contains("local_layer_ids")
        ));

        let mut bad_topk = base.clone();
        bad_topk["text_config"]["num_experts_per_tok"] = serde_json::json!(256);
        assert!(matches!(
            Inkling2Config::from_json(&bad_topk.to_string()),
            Err(ConfigError::Invalid(msg)) if msg.contains("top_k")
        ));

        let mut bad_swa = base.clone();
        bad_swa["text_config"]["swa_head_dim"] = serde_json::json!(64);
        assert!(matches!(
            Inkling2Config::from_json(&bad_swa.to_string()),
            Err(ConfigError::Invalid(msg)) if msg.contains("swa_head_dim")
        ));

        let mut bad_mtp_tap = base;
        bad_mtp_tap["mtp_config"]["target_layer_ids"] = serde_json::json!([5, 49]);
        assert!(matches!(
            Inkling2Config::from_json(&bad_mtp_tap.to_string()),
            Err(ConfigError::Invalid(msg)) if msg.contains("target_layer_ids")
        ));
    }
}
