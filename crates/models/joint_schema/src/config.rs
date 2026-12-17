//! Configuration and fast header-only structural detection for `JointSchemaHead`.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::JointSchemaError;
use crate::weights::validate_safetensors_header;

/// Configuration file name for a Clef/SystemOne joint schema decision head.
pub const JOINT_HEAD_CONFIG_FILE: &str = "joint_head_config.json";

/// Weights file name for a Clef/SystemOne joint schema decision head.
pub const JOINT_HEAD_WEIGHTS_FILE: &str = "joint_head.safetensors";

/// Number of question type embeddings (`noul = 0`, `choice = 1`, `score = 2`).
pub const NUM_QUESTION_TYPES: usize = 3;

/// PyTorch `nn.LayerNorm` default epsilon used across `JointSchemaHead`.
pub const LAYER_NORM_EPS: f32 = 1e-5;

/// Hyperparameters deserialized from `joint_head_config.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct JointHeadConfig {
    /// Backbone hidden dimension (`4096` for `Cloudflare/clef-flash`).
    pub hidden_size: usize,
    /// Internal head width (`1024` for `Cloudflare/clef-flash`).
    pub width: usize,
    /// Number of `EvidenceRoutingLayer` cross-attention blocks (`2`).
    pub routing_layers: usize,
    /// Number of pre-LN `TransformerDecoderLayer` blocks (`4`).
    pub layers: usize,
    /// Number of attention heads (`16`).
    pub heads: usize,
    /// Feed-forward intermediate width (`4096`).
    pub feedforward: usize,
}

impl JointHeadConfig {
    /// Open and validate `joint_head_config.json` inside `dir`.
    pub fn open(dir: &Path) -> Result<Self, JointSchemaError> {
        let path = dir.join(JOINT_HEAD_CONFIG_FILE);
        let raw = std::fs::read_to_string(&path).map_err(|err| JointSchemaError::io(&path, err))?;
        let config: Self = serde_json::from_str(&raw)
            .map_err(|err| JointSchemaError::json(&path, err.to_string()))?;
        config.validate()?;
        Ok(config)
    }

    /// Parse and validate a `JointHeadConfig` from raw JSON text.
    pub fn from_json_str(raw: &str) -> Result<Self, JointSchemaError> {
        let config: Self = serde_json::from_str(raw)
            .map_err(|err| JointSchemaError::InvalidConfig(format!("invalid JSON: {err}")))?;
        config.validate()?;
        Ok(config)
    }

    /// Validate all structural dimensions and overflow invariants.
    pub fn validate(&self) -> Result<(), JointSchemaError> {
        let checks = [
            ("hidden_size", self.hidden_size),
            ("width", self.width),
            ("routing_layers", self.routing_layers),
            ("layers", self.layers),
            ("heads", self.heads),
            ("feedforward", self.feedforward),
        ];
        for (name, value) in checks {
            if value == 0 {
                return Err(JointSchemaError::InvalidConfig(format!(
                    "{name} must be greater than zero"
                )));
            }
        }
        if !self.width.is_multiple_of(self.heads) {
            return Err(JointSchemaError::InvalidConfig(format!(
                "width ({}) must be divisible by heads ({})",
                self.width, self.heads
            )));
        }
        if self.hidden_size > metal::nn::VISION_MERGER_WIDTH {
            return Err(JointSchemaError::InvalidConfig(format!(
                "hidden_size ({}) exceeds LayerNorm kernel limit ({})",
                self.hidden_size,
                metal::nn::VISION_MERGER_WIDTH
            )));
        }
        if self.width > metal::nn::VISION_MERGER_WIDTH {
            return Err(JointSchemaError::InvalidConfig(format!(
                "width ({}) exceeds LayerNorm kernel limit ({})",
                self.width,
                metal::nn::VISION_MERGER_WIDTH
            )));
        }
        if self.width.checked_mul(4).is_none() {
            return Err(JointSchemaError::InvalidConfig(format!(
                "width ({}) * 4 overflows usize",
                self.width
            )));
        }
        Ok(())
    }

    /// Verify that `self.hidden_size` matches the attached backbone's `hidden_size`.
    pub fn validate_hidden_size(
        &self,
        backbone_hidden_size: usize,
    ) -> Result<(), JointSchemaError> {
        if self.hidden_size != backbone_hidden_size {
            return Err(JointSchemaError::InvalidConfig(format!(
                "joint head hidden_size ({}) does not match backbone hidden_size ({backbone_hidden_size})",
                self.hidden_size
            )));
        }
        Ok(())
    }

    /// Extract the backbone text `hidden_size` from `config.json` (preferring
    /// `text_config.hidden_size`, falling back to top-level `hidden_size`) and
    /// validate it against `self.hidden_size`.
    pub fn validate_against_backbone_config(
        &self,
        backbone_config: &serde_json::Value,
    ) -> Result<(), JointSchemaError> {
        let raw_hidden = backbone_config
            .get("text_config")
            .and_then(|tc| tc.get("hidden_size"))
            .or_else(|| backbone_config.get("hidden_size"))
            .ok_or_else(|| {
                JointSchemaError::InvalidConfig(
                    "backbone config.json is missing text_config.hidden_size or hidden_size"
                        .to_owned(),
                )
            })?;
        let hidden = raw_hidden
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(|| {
                JointSchemaError::InvalidConfig(format!(
                    "backbone config.json hidden_size must be a non-negative integer, got {raw_hidden}"
                ))
            })?;
        self.validate_hidden_size(hidden)
    }

    /// Attention head dimension (`width / heads`).
    pub const fn head_dim(&self) -> usize {
        self.width / self.heads
    }

    /// Expected tensor names and shapes in `joint_head.safetensors`.
    pub fn expected_tensors(&self) -> Vec<(String, Vec<usize>)> {
        let h = self.hidden_size;
        let w = self.width;
        let ff = self.feedforward;
        let qkv = w * 3;
        let mut tensors = Vec::with_capacity(22 + self.routing_layers * 14 + self.layers * 18);

        let top_level: [(&str, Vec<usize>); 22] = [
            ("hidden_norm.weight", vec![h]),
            ("hidden_norm.bias", vec![h]),
            ("memory_projection.weight", vec![w, h]),
            ("question_projection.weight", vec![w, h]),
            ("option_question_projection.weight", vec![w, h]),
            ("global_projection.weight", vec![w, h]),
            ("option_context_projection.weight", vec![w, h]),
            ("option_lexical_projection.weight", vec![w, h]),
            ("type_embedding.weight", vec![NUM_QUESTION_TYPES, w]),
            ("option_summary_norm.weight", vec![w]),
            ("option_summary_norm.bias", vec![w]),
            ("field_norm.weight", vec![w]),
            ("field_norm.bias", vec![w]),
            ("option_norm.weight", vec![w]),
            ("option_norm.bias", vec![w]),
            ("residual_scorer.0.weight", vec![w, w * 4]),
            ("residual_scorer.0.bias", vec![w]),
            ("residual_scorer.3.weight", vec![1, w]),
            ("residual_scorer.3.bias", vec![1]),
            ("prior_logit_scale", vec![]),
            ("joint_logit_scale", vec![]),
            ("residual_gate", vec![]),
        ];
        for (name, shape) in top_level {
            tensors.push((name.to_owned(), shape));
        }

        for idx in 0..self.routing_layers {
            let prefix = format!("evidence_layers.{idx}");
            let layer_tensors: [(&str, Vec<usize>); 14] = [
                ("query_norm.weight", vec![w]),
                ("query_norm.bias", vec![w]),
                ("memory_norm.weight", vec![w]),
                ("memory_norm.bias", vec![w]),
                ("attention.in_proj_weight", vec![qkv, w]),
                ("attention.in_proj_bias", vec![qkv]),
                ("attention.out_proj.weight", vec![w, w]),
                ("attention.out_proj.bias", vec![w]),
                ("feedforward_norm.weight", vec![w]),
                ("feedforward_norm.bias", vec![w]),
                ("feedforward.0.weight", vec![ff, w]),
                ("feedforward.0.bias", vec![ff]),
                ("feedforward.3.weight", vec![w, ff]),
                ("feedforward.3.bias", vec![w]),
            ];
            for (suffix, shape) in layer_tensors {
                tensors.push((format!("{prefix}.{suffix}"), shape));
            }
        }

        for idx in 0..self.layers {
            let prefix = format!("layers.{idx}");
            let layer_tensors: [(&str, Vec<usize>); 18] = [
                ("norm1.weight", vec![w]),
                ("norm1.bias", vec![w]),
                ("norm2.weight", vec![w]),
                ("norm2.bias", vec![w]),
                ("norm3.weight", vec![w]),
                ("norm3.bias", vec![w]),
                ("self_attn.in_proj_weight", vec![qkv, w]),
                ("self_attn.in_proj_bias", vec![qkv]),
                ("self_attn.out_proj.weight", vec![w, w]),
                ("self_attn.out_proj.bias", vec![w]),
                ("multihead_attn.in_proj_weight", vec![qkv, w]),
                ("multihead_attn.in_proj_bias", vec![qkv]),
                ("multihead_attn.out_proj.weight", vec![w, w]),
                ("multihead_attn.out_proj.bias", vec![w]),
                ("linear1.weight", vec![ff, w]),
                ("linear1.bias", vec![ff]),
                ("linear2.weight", vec![w, ff]),
                ("linear2.bias", vec![w]),
            ];
            for (suffix, shape) in layer_tensors {
                tensors.push((format!("{prefix}.{suffix}"), shape));
            }
        }

        tensors
    }
}

/// Result of fast structural detection of a Clef decision head in a model directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JointHeadDetection {
    /// Neither `joint_head_config.json` nor `joint_head.safetensors` is present.
    Absent,
    /// Both files are present and pass config + safetensors header validation.
    Present(JointHeadConfig),
    /// Only one of the two required files exists (refuse silent fallback to `Generation`).
    Incomplete(String),
}

/// Inspect `dir` for a valid `JointSchemaHead` without reading tensor payloads.
///
/// Reads only `joint_head_config.json` and the JSON header prefix (~12 KiB) of
/// `joint_head.safetensors`, validating file bounds, expected tensor names and
/// shapes for `(routing_layers, layers)`, and `BF16` dtypes.
pub fn detect_joint_head(dir: &Path) -> Result<JointHeadDetection, JointSchemaError> {
    let config_path = dir.join(JOINT_HEAD_CONFIG_FILE);
    let weights_path = dir.join(JOINT_HEAD_WEIGHTS_FILE);

    let has_config = config_path
        .try_exists()
        .map_err(|err| JointSchemaError::io(&config_path, err))?;
    let has_weights = weights_path
        .try_exists()
        .map_err(|err| JointSchemaError::io(&weights_path, err))?;

    match (has_config, has_weights) {
        (false, false) => Ok(JointHeadDetection::Absent),
        (true, false) => Ok(JointHeadDetection::Incomplete(format!(
            "found {JOINT_HEAD_CONFIG_FILE} without {JOINT_HEAD_WEIGHTS_FILE} in {}",
            dir.display()
        ))),
        (false, true) => Ok(JointHeadDetection::Incomplete(format!(
            "found {JOINT_HEAD_WEIGHTS_FILE} without {JOINT_HEAD_CONFIG_FILE} in {}",
            dir.display()
        ))),
        (true, true) => {
            let config = JointHeadConfig::open(dir)?;
            validate_safetensors_header(&weights_path, &config)?;
            Ok(JointHeadDetection::Present(config))
        }
    }
}

/// Return the on-disk byte size of `joint_head.safetensors` in `dir`, if present.
pub fn joint_head_weights_size_bytes(dir: &Path) -> Option<u64> {
    let path = dir.join(JOINT_HEAD_WEIGHTS_FILE);
    std::fs::metadata(path)
        .ok()
        .filter(|meta| meta.is_file())
        .map(|meta| meta.len())
}
