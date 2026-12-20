#![forbid(unsafe_code)]

//! Alignment-safe `#![forbid(unsafe_code)]` safetensors weight loader for
//! `muse_glimmer`.
//!
//! Reads safetensors headers directly with `std::fs::File`, supports both
//! upstream (`model.language_model.*`, `lm_head.*`) and MLX
//! (`language_model.model.*`, `language_model.lm_head.*`) prefixes, detects
//! unaligned shards (`data_base % 16 != 0`) with an explicit `genie: warning:`
//! log, and streams tensors through `metal::io::PreadTransport` /
//! `AnyIoTransport` directly into fresh aligned `MTLBuffer`s with zero
//! double-residency.
//!
//! Per-layer sandwich norms apply [`blocks::NormWeightCentering`] (`+1.0` on
//! raw HF zero-centered checkpoints, `+0.0` on pre-sanitized Genie MLX
//! checkpoints) with a multi-layer [`blocks::norm_weight_centering_warning`]
//! diagnostic check, while final `model.language_model.norm.weight` and ViT
//! `LayerNorm` weights remain strictly unshifted.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use blocks::{norm_weight_centering_warning, NormWeightCentering};
use metal::ane_ffn::QuantizedTriple;
use metal::io::{
    AnyIoTransport, ExpertIoTransport, IoBatchOp, IoError, PreadTransport, ShardReadSpan,
};
use metal::nn::{
    Buffer, Device, EmbedWeight, EmbedWeightFormat, GpuError, LinearWeight, WeightFormat,
};
use serde_json::Value as JsonValue;

use crate::config::{MuseGlimmerConfig, QUANT_GROUP_64};

/// Required byte alignment for packed/vectorized GPU weight buffers.
pub const WEIGHT_BUFFER_ALIGNMENT: usize = 16;
/// Required byte alignment for quantized scale/bias buffers.
pub const SCALE_BUFFER_ALIGNMENT: usize = 4;

/// Supported safetensors scalar dtypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    F32,
    Bf16,
    F16,
    U32,
}

impl Dtype {
    fn from_safetensors_str(s: &str) -> Result<Self, MuseGlimmerWeightError> {
        match s {
            "F32" => Ok(Self::F32),
            "BF16" => Ok(Self::Bf16),
            "F16" => Ok(Self::F16),
            "U32" => Ok(Self::U32),
            other => Err(MuseGlimmerWeightError::UnsupportedDtype(other.to_string())),
        }
    }

    pub const fn item_bytes(self) -> usize {
        match self {
            Self::F32 | Self::U32 => 4,
            Self::Bf16 | Self::F16 => 2,
        }
    }
}

/// Quantization bit-width for affine group-64 MLX projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantBits {
    Q4,
    Q5,
    Q6,
    Q8,
}

impl QuantBits {
    pub const fn bits(self) -> usize {
        match self {
            Self::Q4 => 4,
            Self::Q5 => 5,
            Self::Q6 => 6,
            Self::Q8 => 8,
        }
    }

    pub const fn weight_format(self) -> WeightFormat {
        match self {
            Self::Q4 => WeightFormat::Q4G64,
            Self::Q5 => WeightFormat::Q5G64,
            Self::Q6 => WeightFormat::Q6G64,
            Self::Q8 => WeightFormat::Q8G64,
        }
    }

    pub const fn embed_format(self) -> EmbedWeightFormat {
        match self {
            Self::Q4 => EmbedWeightFormat::Q4G64,
            Self::Q5 => EmbedWeightFormat::Q5G64,
            Self::Q6 => EmbedWeightFormat::Q6G64,
            Self::Q8 => EmbedWeightFormat::Q8G64,
        }
    }

    /// Packed `u32` word count per row for `in_features` columns (`in_features % 64 == 0`).
    pub const fn packed_words_per_row(self, in_features: usize) -> usize {
        (in_features * self.bits()) / 32
    }

    /// Detect bit-width from `(in_features, packed_u32_words)`.
    pub fn detect(in_features: usize, packed_words: usize) -> Option<Self> {
        [Self::Q4, Self::Q5, Self::Q6, Self::Q8]
            .into_iter()
            .find(|&candidate| {
                in_features.is_multiple_of(QUANT_GROUP_64)
                    && candidate.packed_words_per_row(in_features) == packed_words
            })
    }
}

/// Errors produced while indexing, validating, or uploading checkpoint weights.
#[derive(Debug)]
pub enum MuseGlimmerWeightError {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Json {
        path: PathBuf,
        source: serde_json::Error,
    },
    InvalidSafetensors(String),
    MissingTensor(String),
    ShapeMismatch {
        tensor: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    UnsupportedDtype(String),
    UnsupportedQuantization(String),
    Transport(IoError),
    Gpu(GpuError),
}

impl fmt::Display for MuseGlimmerWeightError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(f, "weight I/O error on '{}': {source}", path.display())
            }
            Self::Json { path, source } => {
                write!(f, "weight JSON error on '{}': {source}", path.display())
            }
            Self::InvalidSafetensors(msg) => write!(f, "invalid safetensors file: {msg}"),
            Self::MissingTensor(name) => write!(f, "missing required tensor '{name}'"),
            Self::ShapeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "tensor '{tensor}' shape mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::UnsupportedDtype(dtype) => write!(f, "unsupported tensor dtype '{dtype}'"),
            Self::UnsupportedQuantization(msg) => write!(f, "unsupported quantization: {msg}"),
            Self::Transport(err) => write!(f, "weight transport error: {err}"),
            Self::Gpu(err) => write!(f, "weight GPU error: {err}"),
        }
    }
}

impl std::error::Error for MuseGlimmerWeightError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Json { source, .. } => Some(source),
            Self::Transport(err) => Some(err),
            Self::Gpu(err) => Some(err),
            _ => None,
        }
    }
}

impl From<IoError> for MuseGlimmerWeightError {
    fn from(err: IoError) -> Self {
        Self::Transport(err)
    }
}

impl From<GpuError> for MuseGlimmerWeightError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

/// Metadata for a single tensor in an indexed safetensors shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    pub name: String,
    pub shard_index: usize,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Absolute byte offset inside the shard file (`data_base + data_offsets[0]`).
    pub file_offset: u64,
    pub byte_len: usize,
}

/// Per-shard alignment summary recorded during indexing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardInfo {
    pub path: PathBuf,
    pub file_name: String,
    pub file_len: u64,
    pub data_base: u64,
    pub is_aligned_16: bool,
}

/// Resolved tensor naming prefixes for a `muse_glimmer` checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorPrefixes {
    /// Prefix for `embed_tokens`, `layers.*`, `norm` (e.g. `"model.language_model."` or `"language_model.model."`).
    pub text_model: String,
    /// Prefix for `lm_head` (e.g. `""` or `"language_model."`).
    pub lm_head: String,
    /// Optional prefix for `vision_tower.*`, `vision_adapter.*`, `vision_projection.*` (e.g. `"model."` or `""`).
    pub vision_root: Option<String>,
}

/// Indexed safetensors directory for `muse_glimmer`.
#[derive(Debug)]
pub struct MuseGlimmerWeights {
    pub root: PathBuf,
    pub shards: Vec<ShardInfo>,
    pub tensors: BTreeMap<String, TensorMeta>,
    pub prefixes: TensorPrefixes,
    pub alignment_warnings: Vec<String>,
}

impl MuseGlimmerWeights {
    /// Index all safetensors shards in `dir` without loading weight payloads into RAM.
    pub fn open_dir(dir: &Path) -> Result<Self, MuseGlimmerWeightError> {
        let index_path = dir.join("model.safetensors.index.json");
        let shard_paths: Vec<PathBuf> = if index_path.is_file() {
            let raw =
                fs::read_to_string(&index_path).map_err(|source| MuseGlimmerWeightError::Io {
                    path: index_path.clone(),
                    source,
                })?;
            let doc: JsonValue =
                serde_json::from_str(&raw).map_err(|source| MuseGlimmerWeightError::Json {
                    path: index_path.clone(),
                    source,
                })?;
            let weight_map = doc
                .get("weight_map")
                .and_then(JsonValue::as_object)
                .ok_or_else(|| {
                    MuseGlimmerWeightError::InvalidSafetensors(
                        "model.safetensors.index.json missing weight_map object".into(),
                    )
                })?;
            let mut unique: Vec<String> = Vec::with_capacity(weight_map.len());
            for (tensor_name, val) in weight_map {
                let rel = val.as_str().ok_or_else(|| {
                    MuseGlimmerWeightError::InvalidSafetensors(format!(
                        "model.safetensors.index.json weight_map entry '{tensor_name}' must be a string"
                    ))
                })?;
                let rel_path = Path::new(rel);
                if rel.is_empty()
                    || rel_path.is_absolute()
                    || !rel_path
                        .components()
                        .all(|component| matches!(component, Component::Normal(_)))
                {
                    return Err(MuseGlimmerWeightError::InvalidSafetensors(format!(
                        "model.safetensors.index.json weight_map entry '{tensor_name}' has invalid relative shard path '{rel}'"
                    )));
                }
                unique.push(rel.to_string());
            }
            unique.sort();
            unique.dedup();
            if unique.is_empty() {
                return Err(MuseGlimmerWeightError::InvalidSafetensors(
                    "model.safetensors.index.json weight_map is empty".into(),
                ));
            }
            // Note: lexical `Component::Normal(_)` validation above rejects `..`,
            // `.`, and absolute paths while preserving Hugging Face Hub cache
            // snapshots whose shard symlinks point into sibling `../../blobs/`.
            unique.into_iter().map(|rel| dir.join(rel)).collect()
        } else {
            let single = dir.join("model.safetensors");
            if single.is_file() {
                vec![single]
            } else {
                let mut found: Vec<PathBuf> = fs::read_dir(dir)
                    .map_err(|source| MuseGlimmerWeightError::Io {
                        path: dir.to_path_buf(),
                        source,
                    })?
                    .filter_map(|entry| entry.ok().map(|e| e.path()))
                    .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
                    .collect();
                found.sort();
                if found.is_empty() {
                    return Err(MuseGlimmerWeightError::InvalidSafetensors(format!(
                        "no .safetensors files found in '{}'",
                        dir.display()
                    )));
                }
                found
            }
        };

        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensors = BTreeMap::new();
        let mut alignment_warnings = Vec::new();

        for (shard_index, shard_path) in shard_paths.into_iter().enumerate() {
            let (info, entries) = parse_safetensors_header(&shard_path, shard_index)?;
            let mut has_unaligned_tensor = !info.is_aligned_16;
            for meta in entries {
                if meta.name.ends_with(".weight")
                    && meta.shape.len() >= 2
                    && !meta
                        .file_offset
                        .is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64)
                {
                    has_unaligned_tensor = true;
                }
                tensors.insert(meta.name.clone(), meta);
            }
            if has_unaligned_tensor {
                let msg = format!(
                    "genie: warning: muse_glimmer: shard '{}' has unaligned data_base={} (mod 16 = {}); using PreadTransport aligned fallback with zero double-residency",
                    info.file_name,
                    info.data_base,
                    info.data_base % 16
                );
                eprintln!("{msg}");
                alignment_warnings.push(msg);
            }
            shards.push(info);
        }

        let prefixes = detect_prefixes(&tensors)?;
        Ok(Self {
            root: dir.to_path_buf(),
            shards,
            tensors,
            prefixes,
            alignment_warnings,
        })
    }

    /// Return the resolved shard paths in shard-index order.
    pub fn shard_paths(&self) -> Vec<PathBuf> {
        self.shards.iter().map(|s| s.path.clone()).collect()
    }

    /// Return emitted `genie: warning:` messages for unaligned shards.
    pub fn alignment_warnings(&self) -> &[String] {
        &self.alignment_warnings
    }

    /// Look up a tensor metadata entry by exact key.
    pub fn tensor(&self, name: &str) -> Result<&TensorMeta, MuseGlimmerWeightError> {
        self.tensors
            .get(name)
            .ok_or_else(|| MuseGlimmerWeightError::MissingTensor(name.to_string()))
    }

    /// Resolve a text-backbone tensor name (under `model.language_model.` or `language_model.model.`).
    pub fn text_key(&self, suffix: &str) -> String {
        format!("{}{suffix}", self.prefixes.text_model)
    }

    /// Resolve the untied `lm_head` tensor name (`lm_head.<suffix>` or `language_model.lm_head.<suffix>`).
    pub fn lm_head_key(&self, suffix: &str) -> String {
        format!("{}lm_head.{suffix}", self.prefixes.lm_head)
    }

    /// Resolve a vision tensor name if the checkpoint has a vision prefix.
    pub fn vision_key(&self, suffix: &str) -> Option<String> {
        self.prefixes
            .vision_root
            .as_ref()
            .map(|root| format!("{root}{suffix}"))
    }

    /// Read raw bytes of one tensor directly via `File::seek` + `read_exact` (used for tiny 1D norms/biases and CPU reference).
    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, MuseGlimmerWeightError> {
        let meta = self.tensor(name)?;
        let shard = &self.shards[meta.shard_index];
        let mut file = File::open(&shard.path).map_err(|source| MuseGlimmerWeightError::Io {
            path: shard.path.clone(),
            source,
        })?;
        file.seek(SeekFrom::Start(meta.file_offset))
            .map_err(|source| MuseGlimmerWeightError::Io {
                path: shard.path.clone(),
                source,
            })?;
        let mut out = vec![0u8; meta.byte_len];
        file.read_exact(&mut out)
            .map_err(|source| MuseGlimmerWeightError::Io {
                path: shard.path.clone(),
                source,
            })?;
        Ok(out)
    }

    /// Decode a 1D or ND `BF16` / `F16` / `F32` tensor into host `Vec<f32>`.
    pub fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>, MuseGlimmerWeightError> {
        let meta = self.tensor(name)?;
        let raw = self.read_tensor_bytes(name)?;
        decode_bytes_to_f32(meta.dtype, &raw)
    }

    /// Inspect whether vision weights are present and unquantized (`BF16`/`F32`).
    ///
    /// Returns `Ok(true)` when the vision tower can be loaded, or `Ok(false)`
    /// with a `genie: warning:` diagnostic string when vision tensors are
    /// absent or quantized (triggering clean text-only fallback).
    pub fn check_vision_eligibility(&self, cfg: &MuseGlimmerConfig) -> (bool, Option<String>) {
        let Some(vision_cfg) = &cfg.vision_config else {
            return (false, None);
        };
        let Some(root) = &self.prefixes.vision_root else {
            return (
                false,
                Some(
                    "genie: warning: muse_glimmer: vision_config is present but checkpoint omits vision_tower tensors; falling back to text-only mode".to_string(),
                ),
            );
        };
        let vision_prefixes = [
            format!("{root}vision_tower."),
            format!("{root}vision_adapter."),
            format!("{root}vision_projection."),
        ];
        for (name, meta) in &self.tensors {
            if !vision_prefixes.iter().any(|p| name.starts_with(p)) {
                continue;
            }
            if name.ends_with(".scales")
                || name.ends_with(".biases")
                || !matches!(meta.dtype, Dtype::Bf16 | Dtype::F32 | Dtype::F16)
            {
                return (
                    false,
                    Some(format!(
                        "genie: warning: muse_glimmer: vision tensor '{name}' has unsupported dtype {:?} (quantized vision weights are unsupported); falling back to text-only mode",
                        meta.dtype
                    )),
                );
            }
        }
        let required = [
            format!("{root}vision_tower.patch_embedder.patch_embedding.weight"),
            format!("{root}vision_tower.patch_embedder.position_embedding_table.weight"),
            format!("{root}vision_tower.ln_pre.weight"),
            format!("{root}vision_tower.ln_pre.bias"),
            format!("{root}vision_tower.ln_post.weight"),
            format!("{root}vision_tower.ln_post.bias"),
            format!("{root}vision_adapter.fc1.weight"),
            format!("{root}vision_adapter.fc2.weight"),
            format!("{root}vision_projection.weight"),
        ];
        for key in required {
            if !self.tensors.contains_key(&key) {
                return (
                    false,
                    Some(format!(
                        "genie: warning: muse_glimmer: vision checkpoint missing required tensor '{key}'; falling back to text-only mode"
                    )),
                );
            }
        }
        for i in 0..vision_cfg.num_hidden_layers {
            let key = format!("{root}vision_tower.layers.{i}.attn.q_proj.weight");
            if !self.tensors.contains_key(&key) {
                return (
                    false,
                    Some(format!(
                        "genie: warning: muse_glimmer: vision checkpoint missing layer {i} tensor '{key}'; falling back to text-only mode"
                    )),
                );
            }
        }
        (true, None)
    }

    /// Detect the [`WeightFormat`] of a linear projection stem (e.g., `...q_proj`).
    pub fn detect_linear_format(
        &self,
        stem: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<WeightFormat, MuseGlimmerWeightError> {
        let weight_key = format!("{stem}.weight");
        let meta = self.tensor(&weight_key)?;
        let scales_key = format!("{stem}.scales");
        let biases_key = format!("{stem}.biases");
        if self.tensors.contains_key(&scales_key) && self.tensors.contains_key(&biases_key) {
            if meta.dtype != Dtype::U32 || meta.shape.len() != 2 || meta.shape[0] != out_features {
                return Err(MuseGlimmerWeightError::ShapeMismatch {
                    tensor: weight_key,
                    expected: vec![out_features, in_features],
                    actual: meta.shape.clone(),
                });
            }
            let bits = QuantBits::detect(in_features, meta.shape[1]).ok_or_else(|| {
                MuseGlimmerWeightError::UnsupportedQuantization(format!(
                    "tensor '{weight_key}' packed shape {:?} does not match Q{{4,5,6,8}}G64 for in_features={in_features}",
                    meta.shape
                ))
            })?;
            Ok(bits.weight_format())
        } else {
            if meta.shape != [out_features, in_features] {
                return Err(MuseGlimmerWeightError::ShapeMismatch {
                    tensor: weight_key,
                    expected: vec![out_features, in_features],
                    actual: meta.shape.clone(),
                });
            }
            match meta.dtype {
                Dtype::Bf16 => Ok(WeightFormat::Bf16),
                Dtype::F32 => Ok(WeightFormat::F32),
                other => Err(MuseGlimmerWeightError::UnsupportedDtype(format!(
                    "{weight_key}: {other:?}"
                ))),
            }
        }
    }

    /// Collect all linear [`WeightFormat`]s and the embedding [`EmbedWeightFormat`] present in the text model.
    pub fn text_weight_formats(
        &self,
        cfg: &MuseGlimmerConfig,
    ) -> Result<(Vec<WeightFormat>, EmbedWeightFormat), MuseGlimmerWeightError> {
        let tc = &cfg.text_config;
        let mut formats = Vec::new();
        let mut push_unique = |fmt: WeightFormat| {
            if !formats.contains(&fmt) {
                formats.push(fmt);
            }
        };

        let embed_stem = self.text_key("embed_tokens");
        let embed_linear_fmt =
            self.detect_linear_format(&embed_stem, tc.vocab_size, tc.hidden_size)?;
        let embed_fmt = match embed_linear_fmt {
            WeightFormat::Q4G64 => EmbedWeightFormat::Q4G64,
            WeightFormat::Q5G64 => EmbedWeightFormat::Q5G64,
            WeightFormat::Q6G64 => EmbedWeightFormat::Q6G64,
            WeightFormat::Q8G64 => EmbedWeightFormat::Q8G64,
            WeightFormat::Bf16 => EmbedWeightFormat::Bf16,
            WeightFormat::F32 => EmbedWeightFormat::F32,
            other => {
                return Err(MuseGlimmerWeightError::UnsupportedQuantization(format!(
                    "unsupported embed_tokens format {other:?}"
                )));
            }
        };

        let lm_head_stem = format!("{}lm_head", self.prefixes.lm_head);
        push_unique(self.detect_linear_format(&lm_head_stem, tc.vocab_size, tc.hidden_size)?);

        for i in 0..tc.num_hidden_layers {
            let p = self.text_key(&format!("layers.{i}."));
            push_unique(self.detect_linear_format(
                &format!("{p}self_attn.q_proj"),
                tc.q_dim(),
                tc.hidden_size,
            )?);
            push_unique(self.detect_linear_format(
                &format!("{p}self_attn.k_proj"),
                tc.kv_dim(),
                tc.hidden_size,
            )?);
            push_unique(self.detect_linear_format(
                &format!("{p}self_attn.v_proj"),
                tc.kv_dim(),
                tc.hidden_size,
            )?);
            push_unique(self.detect_linear_format(
                &format!("{p}self_attn.gate_proj"),
                tc.q_dim(),
                tc.hidden_size,
            )?);
            push_unique(self.detect_linear_format(
                &format!("{p}self_attn.o_proj"),
                tc.hidden_size,
                tc.q_dim(),
            )?);
            push_unique(self.detect_linear_format(
                &format!("{p}mlp.gate_proj"),
                tc.intermediate_size,
                tc.hidden_size,
            )?);
            push_unique(self.detect_linear_format(
                &format!("{p}mlp.up_proj"),
                tc.intermediate_size,
                tc.hidden_size,
            )?);
            push_unique(self.detect_linear_format(
                &format!("{p}mlp.down_proj"),
                tc.hidden_size,
                tc.intermediate_size,
            )?);
        }

        Ok((formats, embed_fmt))
    }

    /// Estimate total text weight bytes and Q4G64 FFN weight bytes across all layers
    /// without reading tensor payloads, so `MxuOnlyQ4` streaming repack can decide
    /// up-front whether to release row-major Q4 FFN buffers layer-by-layer.
    pub fn estimate_text_and_ffn_q4_bytes(&self, cfg: &MuseGlimmerConfig) -> (usize, usize) {
        let tc = &cfg.text_config;
        let mut text_bytes = 0usize;
        let mut ffn_q4_bytes = 0usize;

        let add_stem = |stem: &str, out_f: usize, in_f: usize, dst_total: &mut usize| -> usize {
            let mut b = 0usize;
            for suffix in [".weight", ".scales", ".biases"] {
                if let Some(meta) = self.tensors.get(&format!("{stem}{suffix}")) {
                    b = b.saturating_add(meta.byte_len);
                }
            }
            *dst_total = dst_total.saturating_add(b);
            let _ = (out_f, in_f);
            b
        };

        let embed_stem = self.text_key("embed_tokens");
        add_stem(&embed_stem, tc.vocab_size, tc.hidden_size, &mut text_bytes);
        let lm_head_stem = format!("{}lm_head", self.prefixes.lm_head);
        add_stem(
            &lm_head_stem,
            tc.vocab_size,
            tc.hidden_size,
            &mut text_bytes,
        );
        if let Some(meta) = self.tensors.get(&self.text_key("norm.weight")) {
            text_bytes = text_bytes.saturating_add(meta.byte_len);
        }

        for i in 0..tc.num_hidden_layers {
            let p = self.text_key(&format!("layers.{i}."));
            for ln in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            ] {
                if let Some(meta) = self.tensors.get(&format!("{p}{ln}")) {
                    text_bytes = text_bytes.saturating_add(meta.byte_len);
                }
            }
            for (suffix, out_f, in_f) in [
                ("self_attn.q_proj", tc.q_dim(), tc.hidden_size),
                ("self_attn.k_proj", tc.kv_dim(), tc.hidden_size),
                ("self_attn.v_proj", tc.kv_dim(), tc.hidden_size),
                ("self_attn.gate_proj", tc.q_dim(), tc.hidden_size),
                ("self_attn.o_proj", tc.hidden_size, tc.q_dim()),
            ] {
                add_stem(&format!("{p}{suffix}"), out_f, in_f, &mut text_bytes);
            }
            for (suffix, out_f, in_f) in [
                ("mlp.gate_proj", tc.intermediate_size, tc.hidden_size),
                ("mlp.up_proj", tc.intermediate_size, tc.hidden_size),
                ("mlp.down_proj", tc.hidden_size, tc.intermediate_size),
            ] {
                let stem = format!("{p}{suffix}");
                let b = add_stem(&stem, out_f, in_f, &mut text_bytes);
                if matches!(
                    self.detect_linear_format(&stem, out_f, in_f),
                    Ok(WeightFormat::Q4G64)
                ) {
                    ffn_q4_bytes = ffn_q4_bytes.saturating_add(b);
                }
            }
        }
        (text_bytes, ffn_q4_bytes)
    }
}

/// Owned GPU linear projection weight (affine `Q{4,5,6,8}G64`, `BF16`, or `F32`).
#[derive(Clone)]
pub enum GpuLinearWeight {
    Affine {
        bits: QuantBits,
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
        out_features: usize,
        in_features: usize,
    },
    Bf16 {
        weight: Buffer,
        out_features: usize,
        in_features: usize,
    },
    F32 {
        weight: Buffer,
        out_features: usize,
        in_features: usize,
    },
}

impl GpuLinearWeight {
    pub const fn out_features(&self) -> usize {
        match self {
            Self::Affine { out_features, .. }
            | Self::Bf16 { out_features, .. }
            | Self::F32 { out_features, .. } => *out_features,
        }
    }

    pub const fn in_features(&self) -> usize {
        match self {
            Self::Affine { in_features, .. }
            | Self::Bf16 { in_features, .. }
            | Self::F32 { in_features, .. } => *in_features,
        }
    }

    pub const fn format(&self) -> WeightFormat {
        match self {
            Self::Affine { bits, .. } => bits.weight_format(),
            Self::Bf16 { .. } => WeightFormat::Bf16,
            Self::F32 { .. } => WeightFormat::F32,
        }
    }

    pub fn as_linear_weight(&self) -> LinearWeight<'_> {
        match self {
            Self::Affine {
                bits: QuantBits::Q4,
                packed,
                scales,
                biases,
                ..
            } => LinearWeight::Q4G64 {
                packed,
                scales,
                biases,
            },
            Self::Affine {
                bits: QuantBits::Q5,
                packed,
                scales,
                biases,
                ..
            } => LinearWeight::Q5G64 {
                packed,
                scales,
                biases,
            },
            Self::Affine {
                bits: QuantBits::Q6,
                packed,
                scales,
                biases,
                ..
            } => LinearWeight::Q6G64 {
                packed,
                scales,
                biases,
            },
            Self::Affine {
                bits: QuantBits::Q8,
                packed,
                scales,
                biases,
                ..
            } => LinearWeight::Q8G64 {
                packed,
                scales,
                biases,
            },
            Self::Bf16 { weight, .. } => LinearWeight::Bf16 { weight },
            Self::F32 { weight, .. } => LinearWeight::F32 { weight },
        }
    }

    pub fn as_embed_weight(&self) -> EmbedWeight<'_> {
        match self {
            Self::Affine {
                bits: QuantBits::Q4,
                packed,
                scales,
                biases,
                ..
            } => EmbedWeight::Q4G64 {
                packed,
                scales,
                biases,
            },
            Self::Affine {
                bits: QuantBits::Q5,
                packed,
                scales,
                biases,
                ..
            } => EmbedWeight::Q5G64 {
                packed,
                scales,
                biases,
            },
            Self::Affine {
                bits: QuantBits::Q6,
                packed,
                scales,
                biases,
                ..
            } => EmbedWeight::Q6G64 {
                packed,
                scales,
                biases,
            },
            Self::Affine {
                bits: QuantBits::Q8,
                packed,
                scales,
                biases,
                ..
            } => EmbedWeight::Q8G64 {
                packed,
                scales,
                biases,
            },
            Self::Bf16 { weight, .. } => EmbedWeight::Bf16 { table: weight },
            Self::F32 { weight, .. } => EmbedWeight::F32 { table: weight },
        }
    }

    /// Export as [`QuantizedTriple`] when `self` is `Q4G64` (eligible for Apple9+ ANE FFN).
    pub fn as_ane_q4_triple(&self) -> Option<QuantizedTriple> {
        match self {
            Self::Affine {
                bits: QuantBits::Q4,
                packed,
                scales,
                biases,
                out_features,
                in_features,
            } => Some(QuantizedTriple {
                packed: packed.clone(),
                scales: scales.clone(),
                biases: biases.clone(),
                out: *out_features,
                input: *in_features,
            }),
            _ => None,
        }
    }

    /// Total GPU buffer bytes owned by this projection.
    pub fn gpu_bytes(&self) -> usize {
        match self {
            Self::Affine {
                packed,
                scales,
                biases,
                ..
            } => packed.len() + scales.len() + biases.len(),
            Self::Bf16 { weight, .. } | Self::F32 { weight, .. } => weight.len(),
        }
    }
}

/// Alignment-safe GPU uploader backed by `PreadTransport` (for unaligned shards)
/// and `AnyIoTransport` (for 16B-aligned shards), keeping zero duplicate shard
/// buffers and zero `unsafe` code.
pub struct MuseGlimmerUploader<'a> {
    device: &'a Device,
    weights: &'a MuseGlimmerWeights,
    aligned_transport: AnyIoTransport,
    pread_transport: PreadTransport,
    dma_fallback_to_pread: bool,
    uploaded_bytes: usize,
    pread_loaded_tensors: usize,
    dma_loaded_tensors: usize,
}

impl<'a> MuseGlimmerUploader<'a> {
    pub fn new(
        device: &'a Device,
        weights: &'a MuseGlimmerWeights,
    ) -> Result<Self, MuseGlimmerWeightError> {
        let shard_paths = weights.shard_paths();
        let pread_transport = PreadTransport::open(&shard_paths)?;
        let aligned_transport = AnyIoTransport::open_auto(device, &shard_paths)?;
        Ok(Self {
            device,
            weights,
            aligned_transport,
            pread_transport,
            dma_fallback_to_pread: false,
            uploaded_bytes: 0,
            pread_loaded_tensors: 0,
            dma_loaded_tensors: 0,
        })
    }

    /// Total GPU bytes uploaded through this uploader.
    pub const fn uploaded_bytes(&self) -> usize {
        self.uploaded_bytes
    }

    /// Number of tensors loaded via `PreadTransport` aligned fallback.
    pub const fn pread_loaded_tensors(&self) -> usize {
        self.pread_loaded_tensors
    }

    /// Number of tensors loaded via `AnyIoTransport` (16B-aligned shards).
    pub const fn dma_loaded_tensors(&self) -> usize {
        self.dma_loaded_tensors
    }

    /// Stream one raw tensor directly into `dst` at `dst_offset` without intermediate copies.
    fn upload_raw_tensor_into(
        &mut self,
        name: &str,
        dst: &Buffer,
        dst_offset: usize,
    ) -> Result<usize, MuseGlimmerWeightError> {
        let meta = self.weights.tensor(name)?;
        let shard = &self.weights.shards[meta.shard_index];
        let span = ShardReadSpan {
            shard_index: meta.shard_index,
            file_offset: meta.file_offset,
            byte_len: meta.byte_len,
            dst_offset,
        };
        let op = IoBatchOp { span, dst };
        if self.dma_fallback_to_pread
            || !shard.is_aligned_16
            || !meta
                .file_offset
                .is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64)
            || !dst_offset.is_multiple_of(WEIGHT_BUFFER_ALIGNMENT)
        {
            self.pread_transport.load_batch_sync(&[op], None)?;
            self.pread_loaded_tensors += 1;
        } else {
            match self.aligned_transport.load_batch_sync(&[op], None) {
                Ok(()) => {
                    self.dma_loaded_tensors += 1;
                }
                Err(err) => {
                    eprintln!(
                        "genie: warning: muse_glimmer: aligned I/O transfer failed for '{name}' ({err}); switching remaining uploads to PreadTransport"
                    );
                    self.dma_fallback_to_pread = true;
                    let retry = IoBatchOp { span, dst };
                    self.pread_transport.load_batch_sync(&[retry], None)?;
                    self.pread_loaded_tensors += 1;
                }
            }
        }
        Ok(meta.byte_len)
    }

    /// Stream one raw tensor directly into a fresh aligned `MTLBuffer` (`byte_offset() == 0`).
    pub fn upload_raw_tensor(&mut self, name: &str) -> Result<Buffer, MuseGlimmerWeightError> {
        let meta = self.weights.tensor(name)?;
        let buf = self.device.buffer(meta.byte_len)?;
        self.upload_raw_tensor_into(name, &buf, 0)?;
        self.uploaded_bytes += buf.len();
        Ok(buf)
    }

    /// Stream a `scales` or `biases` metadata tensor into `dst` at `dst_offset`, converting to `BF16` if needed.
    fn upload_metadata_bf16_into(
        &mut self,
        name: &str,
        dst: &Buffer,
        dst_offset: usize,
    ) -> Result<usize, MuseGlimmerWeightError> {
        let meta = self.weights.tensor(name)?;
        if meta.dtype == Dtype::Bf16 {
            self.upload_raw_tensor_into(name, dst, dst_offset)
        } else {
            let vals = self.weights.read_tensor_f32(name)?;
            let mut bf16_bytes = Vec::with_capacity(vals.len() * 2);
            for v in vals {
                bf16_bytes.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
            dst.clone().write_range(dst_offset, &bf16_bytes)?;
            self.pread_loaded_tensors += 1;
            Ok(bf16_bytes.len())
        }
    }

    /// Upload a `scales` or `biases` metadata tensor, converting `F16`/`F32` to `BF16` if needed.
    fn upload_metadata_bf16(&mut self, name: &str) -> Result<Buffer, MuseGlimmerWeightError> {
        let meta = self.weights.tensor(name)?;
        if meta.dtype == Dtype::Bf16 {
            self.upload_raw_tensor(name)
        } else {
            let vals = self.weights.read_tensor_f32(name)?;
            let mut bf16_bytes = Vec::with_capacity(vals.len() * 2);
            for v in vals {
                bf16_bytes.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
            let buf = self.device.buffer_from_bytes(&bf16_bytes)?;
            self.uploaded_bytes += buf.len();
            self.pread_loaded_tensors += 1;
            Ok(buf)
        }
    }

    /// Upload multiple row-stacked linear projections sharing `in_features` directly
    /// into one contiguous `GpuLinearWeight` (zero temporary copies) when all stems
    /// share the same `WeightFormat`. Returns `Ok(None)` if formats are heterogeneous.
    pub fn upload_linear_concat(
        &mut self,
        stems: &[(&str, usize)],
        in_features: usize,
    ) -> Result<Option<GpuLinearWeight>, MuseGlimmerWeightError> {
        if stems.is_empty() {
            return Ok(None);
        }
        let first_fmt = self
            .weights
            .detect_linear_format(stems[0].0, stems[0].1, in_features)?;
        let mut total_out = stems[0].1;
        for &(stem, out_f) in &stems[1..] {
            let fmt = self
                .weights
                .detect_linear_format(stem, out_f, in_features)?;
            if fmt != first_fmt {
                return Ok(None);
            }
            total_out = total_out.saturating_add(out_f);
        }

        match first_fmt {
            WeightFormat::Q4G64
            | WeightFormat::Q5G64
            | WeightFormat::Q6G64
            | WeightFormat::Q8G64 => {
                let bits = match first_fmt {
                    WeightFormat::Q4G64 => QuantBits::Q4,
                    WeightFormat::Q5G64 => QuantBits::Q5,
                    WeightFormat::Q6G64 => QuantBits::Q6,
                    WeightFormat::Q8G64 => QuantBits::Q8,
                    _ => unreachable!(),
                };
                let groups = in_features / QUANT_GROUP_64;
                let mut total_packed_bytes = 0usize;
                let mut total_meta_bytes = 0usize;
                for &(stem, out_f) in stems {
                    let w_meta = self.weights.tensor(&format!("{stem}.weight"))?;
                    let s_key = format!("{stem}.scales");
                    let b_key = format!("{stem}.biases");
                    let s_meta = self.weights.tensor(&s_key)?;
                    let b_meta = self.weights.tensor(&b_key)?;
                    if s_meta.shape != [out_f, groups] {
                        return Err(MuseGlimmerWeightError::ShapeMismatch {
                            tensor: s_key,
                            expected: vec![out_f, groups],
                            actual: s_meta.shape.clone(),
                        });
                    }
                    if b_meta.shape != [out_f, groups] {
                        return Err(MuseGlimmerWeightError::ShapeMismatch {
                            tensor: b_key,
                            expected: vec![out_f, groups],
                            actual: b_meta.shape.clone(),
                        });
                    }
                    total_packed_bytes += w_meta.byte_len;
                    total_meta_bytes += out_f * groups * 2;
                }
                let packed = self.device.buffer(total_packed_bytes)?;
                let scales = self.device.buffer(total_meta_bytes)?;
                let biases = self.device.buffer(total_meta_bytes)?;
                let mut p_off = 0usize;
                let mut m_off = 0usize;
                for &(stem, _) in stems {
                    p_off +=
                        self.upload_raw_tensor_into(&format!("{stem}.weight"), &packed, p_off)?;
                    let s_len =
                        self.upload_metadata_bf16_into(&format!("{stem}.scales"), &scales, m_off)?;
                    let b_len =
                        self.upload_metadata_bf16_into(&format!("{stem}.biases"), &biases, m_off)?;
                    debug_assert_eq!(s_len, b_len);
                    m_off += s_len;
                }
                self.uploaded_bytes += packed.len() + scales.len() + biases.len();
                Ok(Some(GpuLinearWeight::Affine {
                    bits,
                    packed,
                    scales,
                    biases,
                    out_features: total_out,
                    in_features,
                }))
            }
            WeightFormat::Bf16 | WeightFormat::F32 => {
                let mut total_bytes = 0usize;
                for &(stem, _) in stems {
                    total_bytes += self.weights.tensor(&format!("{stem}.weight"))?.byte_len;
                }
                let weight = self.device.buffer(total_bytes)?;
                let mut off = 0usize;
                for &(stem, _) in stems {
                    off += self.upload_raw_tensor_into(&format!("{stem}.weight"), &weight, off)?;
                }
                self.uploaded_bytes += weight.len();
                if first_fmt == WeightFormat::Bf16 {
                    Ok(Some(GpuLinearWeight::Bf16 {
                        weight,
                        out_features: total_out,
                        in_features,
                    }))
                } else {
                    Ok(Some(GpuLinearWeight::F32 {
                        weight,
                        out_features: total_out,
                        in_features,
                    }))
                }
            }
            other => Err(MuseGlimmerWeightError::UnsupportedQuantization(format!(
                "unsupported linear format {other:?} for concatenated projections"
            ))),
        }
    }

    /// Upload one linear projection (`Q4/Q5/Q6/Q8G64`, `BF16`, or `F32`) with strict shape checks.
    pub fn upload_linear(
        &mut self,
        stem: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<GpuLinearWeight, MuseGlimmerWeightError> {
        let fmt = self
            .weights
            .detect_linear_format(stem, out_features, in_features)?;
        let weight_key = format!("{stem}.weight");
        match fmt {
            WeightFormat::Q4G64
            | WeightFormat::Q5G64
            | WeightFormat::Q6G64
            | WeightFormat::Q8G64 => {
                let bits = match fmt {
                    WeightFormat::Q4G64 => QuantBits::Q4,
                    WeightFormat::Q5G64 => QuantBits::Q5,
                    WeightFormat::Q6G64 => QuantBits::Q6,
                    WeightFormat::Q8G64 => QuantBits::Q8,
                    _ => unreachable!(),
                };
                let groups = in_features / QUANT_GROUP_64;
                let scales_key = format!("{stem}.scales");
                let biases_key = format!("{stem}.biases");
                let s_meta = self.weights.tensor(&scales_key)?;
                let b_meta = self.weights.tensor(&biases_key)?;
                if s_meta.shape != [out_features, groups] {
                    return Err(MuseGlimmerWeightError::ShapeMismatch {
                        tensor: scales_key,
                        expected: vec![out_features, groups],
                        actual: s_meta.shape.clone(),
                    });
                }
                if b_meta.shape != [out_features, groups] {
                    return Err(MuseGlimmerWeightError::ShapeMismatch {
                        tensor: biases_key,
                        expected: vec![out_features, groups],
                        actual: b_meta.shape.clone(),
                    });
                }
                let packed = self.upload_raw_tensor(&weight_key)?;
                let scales = self.upload_metadata_bf16(&scales_key)?;
                let biases = self.upload_metadata_bf16(&biases_key)?;
                Ok(GpuLinearWeight::Affine {
                    bits,
                    packed,
                    scales,
                    biases,
                    out_features,
                    in_features,
                })
            }
            WeightFormat::Bf16 => {
                let weight = self.upload_raw_tensor(&weight_key)?;
                Ok(GpuLinearWeight::Bf16 {
                    weight,
                    out_features,
                    in_features,
                })
            }
            WeightFormat::F32 => {
                let weight = self.upload_raw_tensor(&weight_key)?;
                Ok(GpuLinearWeight::F32 {
                    weight,
                    out_features,
                    in_features,
                })
            }
            other => Err(MuseGlimmerWeightError::UnsupportedQuantization(format!(
                "unsupported linear format {other:?} for '{stem}'"
            ))),
        }
    }

    /// Upload a 1D `f32` vector (norm weight or bias), applying an additive `shift` (`0.0` or `1.0`).
    /// Returns `(gpu_buffer, raw_pre_shift_mean)` so callers can run `norm_weight_centering_warning`.
    pub fn upload_1d_f32(
        &mut self,
        name: &str,
        expected_len: usize,
        shift: f32,
    ) -> Result<(Buffer, f32), MuseGlimmerWeightError> {
        let meta = self.weights.tensor(name)?;
        if meta.shape != [expected_len] {
            return Err(MuseGlimmerWeightError::ShapeMismatch {
                tensor: name.to_string(),
                expected: vec![expected_len],
                actual: meta.shape.clone(),
            });
        }
        let mut vals = self.weights.read_tensor_f32(name)?;
        let mean = if vals.is_empty() {
            0.0
        } else {
            (vals.iter().map(|&v| f64::from(v)).sum::<f64>() / vals.len() as f64) as f32
        };
        if shift != 0.0 {
            for v in &mut vals {
                *v += shift;
            }
        }
        let bytes = f32_slice_to_bytes(&vals);
        let buf = self.device.buffer_from_bytes(&bytes)?;
        self.uploaded_bytes += buf.len();
        self.pread_loaded_tensors += 1;
        Ok((buf, mean))
    }
}

/// Evaluate multi-layer sandwich norm means against `detected` centering and
/// emit a `genie: warning:` diagnostic if the distribution contradicts it.
pub fn check_layer_norm_centering(
    detected: NormWeightCentering,
    raw_means: &[f32],
) -> Option<String> {
    let warning = norm_weight_centering_warning("muse_glimmer", detected, raw_means);
    if let Some(msg) = &warning {
        eprintln!("{msg}");
    }
    warning
}

// ---------------------------------------------------------------------------
// Scalar conversion helpers (pure safe Rust)
// ---------------------------------------------------------------------------

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
pub fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let exp = bits & 0x7f80_0000;
    let frac = bits & 0x007f_ffff;
    if exp == 0x7f80_0000 && frac != 0 {
        // Preserve quiet NaN.
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x0000_7fff + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

#[inline]
pub fn round_f32_to_bf16_f32(value: f32) -> f32 {
    bf16_to_f32(f32_to_bf16_rne(value))
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal f16.
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        if frac == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7fc0_0000 | (frac << 13)
        }
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

pub fn decode_bytes_to_f32(dtype: Dtype, bytes: &[u8]) -> Result<Vec<f32>, MuseGlimmerWeightError> {
    match dtype {
        Dtype::F32 => {
            if !bytes.len().is_multiple_of(4) {
                return Err(MuseGlimmerWeightError::InvalidSafetensors(format!(
                    "F32 byte length {} is not a multiple of 4",
                    bytes.len()
                )));
            }
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect())
        }
        Dtype::Bf16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(MuseGlimmerWeightError::InvalidSafetensors(format!(
                    "BF16 byte length {} is not a multiple of 2",
                    bytes.len()
                )));
            }
            Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
                .collect())
        }
        Dtype::F16 => {
            if !bytes.len().is_multiple_of(2) {
                return Err(MuseGlimmerWeightError::InvalidSafetensors(format!(
                    "F16 byte length {} is not a multiple of 2",
                    bytes.len()
                )));
            }
            Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
                .collect())
        }
        Dtype::U32 => Err(MuseGlimmerWeightError::UnsupportedDtype(
            "cannot decode packed U32 tensor directly as f32".into(),
        )),
    }
}

pub fn f32_slice_to_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

/// Dequantize an MLX affine `Q{4,5,6,8}G64` tensor on CPU for FP64 oracle parity.
pub fn dequantize_affine_g64_to_f32(
    bits: QuantBits,
    packed_bytes: &[u8],
    scales: &[f32],
    biases: &[f32],
    out_features: usize,
    in_features: usize,
) -> Result<Vec<f32>, MuseGlimmerWeightError> {
    let b = bits.bits();
    let groups = in_features / QUANT_GROUP_64;
    let words_per_row = bits.packed_words_per_row(in_features);
    let expected_packed_bytes = out_features * words_per_row * 4;
    if packed_bytes.len() != expected_packed_bytes {
        return Err(MuseGlimmerWeightError::InvalidSafetensors(format!(
            "packed bytes mismatch: expected {expected_packed_bytes}, got {}",
            packed_bytes.len()
        )));
    }
    if scales.len() != out_features * groups || biases.len() != out_features * groups {
        return Err(MuseGlimmerWeightError::InvalidSafetensors(
            "scales/biases length mismatch".into(),
        ));
    }
    let words: Vec<u32> = packed_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    let mask = (1u32 << b) - 1;
    let mut out = vec![0.0f32; out_features * in_features];
    for r in 0..out_features {
        let row_words = &words[r * words_per_row..(r + 1) * words_per_row];
        let row_out = &mut out[r * in_features..(r + 1) * in_features];
        for (c, slot) in row_out.iter_mut().enumerate().take(in_features) {
            let bit_pos = c * b;
            let word_idx = bit_pos / 32;
            let bit_off = bit_pos % 32;
            let mut q = (row_words[word_idx] >> bit_off) & mask;
            if bit_off + b > 32 {
                let rem = 32 - bit_off;
                q |= (row_words[word_idx + 1] << rem) & mask;
            }
            let g = c / QUANT_GROUP_64;
            let s = scales[r * groups + g];
            let bias = biases[r * groups + g];
            *slot = (q as f32) * s + bias;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Internal header & prefix parsing
// ---------------------------------------------------------------------------

fn parse_safetensors_header(
    path: &Path,
    shard_index: usize,
) -> Result<(ShardInfo, Vec<TensorMeta>), MuseGlimmerWeightError> {
    let mut file = File::open(path).map_err(|source| MuseGlimmerWeightError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let file_len = file
        .metadata()
        .map_err(|source| MuseGlimmerWeightError::Io {
            path: path.to_path_buf(),
            source,
        })?
        .len();
    if file_len < 8 {
        return Err(MuseGlimmerWeightError::InvalidSafetensors(format!(
            "shard '{}' is shorter than 8 bytes",
            path.display()
        )));
    }
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|source| MuseGlimmerWeightError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let header_len = u64::from_le_bytes(len_buf);
    let data_base = 8u64.checked_add(header_len).ok_or_else(|| {
        MuseGlimmerWeightError::InvalidSafetensors("safetensors header length overflow".into())
    })?;
    if data_base > file_len {
        return Err(MuseGlimmerWeightError::InvalidSafetensors(format!(
            "shard '{}' header extends past EOF ({data_base} > {file_len})",
            path.display()
        )));
    }
    let header_len_usize = usize::try_from(header_len).map_err(|_| {
        MuseGlimmerWeightError::InvalidSafetensors("safetensors header exceeds usize".into())
    })?;
    let mut hdr_bytes = vec![0u8; header_len_usize];
    file.read_exact(&mut hdr_bytes)
        .map_err(|source| MuseGlimmerWeightError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let doc: HashMap<String, JsonValue> =
        serde_json::from_slice(&hdr_bytes).map_err(|source| MuseGlimmerWeightError::Json {
            path: path.to_path_buf(),
            source,
        })?;

    let mut entries = Vec::with_capacity(doc.len());
    for (name, val) in doc {
        if name == "__metadata__" {
            continue;
        }
        let obj = val.as_object().ok_or_else(|| {
            MuseGlimmerWeightError::InvalidSafetensors(format!(
                "tensor header entry '{name}' is not an object"
            ))
        })?;
        let dtype_str = obj
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| {
                MuseGlimmerWeightError::InvalidSafetensors(format!("tensor '{name}' missing dtype"))
            })?;
        let dtype = Dtype::from_safetensors_str(dtype_str)?;
        let shape: Vec<usize> = obj
            .get("shape")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                MuseGlimmerWeightError::InvalidSafetensors(format!("tensor '{name}' missing shape"))
            })?
            .iter()
            .map(|d| {
                d.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        MuseGlimmerWeightError::InvalidSafetensors(format!(
                            "tensor '{name}' has invalid shape dim"
                        ))
                    })
            })
            .collect::<Result<_, _>>()?;
        let offsets = obj
            .get("data_offsets")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                MuseGlimmerWeightError::InvalidSafetensors(format!(
                    "tensor '{name}' missing data_offsets"
                ))
            })?;
        if offsets.len() != 2 {
            return Err(MuseGlimmerWeightError::InvalidSafetensors(format!(
                "tensor '{name}' data_offsets must have 2 elements"
            )));
        }
        let start = offsets[0].as_u64().ok_or_else(|| {
            MuseGlimmerWeightError::InvalidSafetensors(format!(
                "tensor '{name}' invalid start offset"
            ))
        })?;
        let end = offsets[1].as_u64().ok_or_else(|| {
            MuseGlimmerWeightError::InvalidSafetensors(format!(
                "tensor '{name}' invalid end offset"
            ))
        })?;
        if end < start {
            return Err(MuseGlimmerWeightError::InvalidSafetensors(format!(
                "tensor '{name}' has inverted offsets [{start}, {end})"
            )));
        }
        let byte_len_u64 = end - start;
        let file_offset = data_base.checked_add(start).ok_or_else(|| {
            MuseGlimmerWeightError::InvalidSafetensors(format!("tensor '{name}' offset overflow"))
        })?;
        let file_end = data_base.checked_add(end).ok_or_else(|| {
            MuseGlimmerWeightError::InvalidSafetensors(format!(
                "tensor '{name}' end offset overflow"
            ))
        })?;
        if file_end > file_len {
            return Err(MuseGlimmerWeightError::InvalidSafetensors(format!(
                "tensor '{name}' payload extends past EOF ({file_end} > {file_len})"
            )));
        }
        let expected_elems = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                MuseGlimmerWeightError::InvalidSafetensors(format!(
                    "tensor '{name}' shape overflows usize"
                ))
            })?;
        let expected_bytes = expected_elems
            .checked_mul(dtype.item_bytes())
            .ok_or_else(|| {
                MuseGlimmerWeightError::InvalidSafetensors(format!(
                    "tensor '{name}' byte count overflows usize"
                ))
            })?;
        if byte_len_u64 != expected_bytes as u64 {
            return Err(MuseGlimmerWeightError::InvalidSafetensors(format!(
                "tensor '{name}' byte length {byte_len_u64} != shape*dtype ({expected_bytes})"
            )));
        }
        entries.push(TensorMeta {
            name,
            shard_index,
            dtype,
            shape,
            file_offset,
            byte_len: expected_bytes,
        });
    }

    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("<shard>")
        .to_string();
    let info = ShardInfo {
        path: path.to_path_buf(),
        file_name,
        file_len,
        data_base,
        is_aligned_16: data_base.is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64),
    };
    Ok((info, entries))
}

fn detect_prefixes(
    tensors: &BTreeMap<String, TensorMeta>,
) -> Result<TensorPrefixes, MuseGlimmerWeightError> {
    let (text_model, lm_head) = if tensors.contains_key("model.language_model.embed_tokens.weight")
    {
        ("model.language_model.".to_string(), String::new())
    } else if tensors.contains_key("language_model.model.embed_tokens.weight") {
        (
            "language_model.model.".to_string(),
            "language_model.".to_string(),
        )
    } else if tensors.contains_key("model.embed_tokens.weight") {
        ("model.".to_string(), String::new())
    } else {
        return Err(MuseGlimmerWeightError::MissingTensor(
            "model.language_model.embed_tokens.weight (or language_model.model.embed_tokens.weight)"
                .into(),
        ));
    };

    let vision_root = if tensors.keys().any(|k| k.starts_with("model.vision_tower.")) {
        Some("model.".to_string())
    } else if tensors.keys().any(|k| k.starts_with("vision_tower.")) {
        Some(String::new())
    } else {
        None
    };

    Ok(TensorPrefixes {
        text_model,
        lm_head,
        vision_root,
    })
}

/// Test helper: write a synthetic safetensors file with a controlled `data_base % 16` alignment.
#[cfg(test)]
pub(crate) fn write_synthetic_safetensors(
    path: &Path,
    tensors: &[(&str, &str, &[usize], &[u8])],
    force_mod16_eq_8: bool,
) -> u64 {
    let mut header = serde_json::Map::new();
    let mut cursor = 0usize;
    let mut body = Vec::new();
    for &(name, dtype, shape, data) in tensors {
        let start = cursor;
        let end = start + data.len();
        header.insert(
            name.to_string(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
        body.extend_from_slice(data);
        cursor = end;
    }
    let mut hdr_bytes = serde_json::to_vec(&header).expect("serialize header");
    // Pad header JSON with trailing spaces to achieve desired `(8 + hdr_bytes.len()) % 16`.
    let target_mod = if force_mod16_eq_8 { 8 } else { 0 };
    while (8 + hdr_bytes.len()) % 16 != target_mod {
        hdr_bytes.push(b' ');
    }
    let data_base = 8 + hdr_bytes.len() as u64;
    let mut out = Vec::with_capacity(data_base as usize + body.len());
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&body);
    fs::write(path, out).expect("write synthetic safetensors");
    data_base
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
        }
        out
    }

    #[test]
    fn detects_dual_prefixes_and_unaligned_shard_warning() {
        let dir = tempfile::tempdir().expect("tempdir");
        let w = bf16_bytes(&vec![0.5f32; 4 * 64]);
        let norm = bf16_bytes(&vec![-0.05f32; 64]);
        let base = write_synthetic_safetensors(
            &dir.path().join("model.safetensors"),
            &[
                (
                    "language_model.model.embed_tokens.weight",
                    "BF16",
                    &[4, 64],
                    &w,
                ),
                ("language_model.lm_head.weight", "BF16", &[4, 64], &w),
                ("language_model.model.norm.weight", "BF16", &[64], &norm),
            ],
            true,
        );
        assert_eq!(base % 16, 8);

        let weights = MuseGlimmerWeights::open_dir(dir.path()).expect("open");
        assert_eq!(weights.prefixes.text_model, "language_model.model.");
        assert_eq!(weights.prefixes.lm_head, "language_model.");
        assert_eq!(weights.alignment_warnings().len(), 1);
        assert!(weights.alignment_warnings()[0].starts_with("genie: warning:"));
        assert!(weights.alignment_warnings()[0].contains("mod 16 = 8"));
        assert!(weights.alignment_warnings()[0].contains("PreadTransport"));
    }

    #[test]
    fn norm_weight_centering_warning_triggers_on_mismatch() {
        // Detected ZeroCentered but weights sit around 1.0 -> warns.
        let w = check_layer_norm_centering(NormWeightCentering::ZeroCentered, &[0.95, 1.05, 1.12]);
        assert!(w.is_some());
        // Detected OneCentered with realistic ~0.87 pre-folded Muse Glimmer norms -> no warning.
        let ok = check_layer_norm_centering(NormWeightCentering::OneCentered, &[0.52, 0.95, 1.20]);
        assert!(ok.is_none());
    }

    #[test]
    fn index_weight_map_rejects_traversal_absolute_and_non_string_paths() {
        for (label, index_json) in [
            (
                "parent_traversal",
                r#"{"weight_map": {"model.language_model.embed_tokens.weight": "../escape.safetensors"}}"#,
            ),
            (
                "nested_parent_traversal",
                r#"{"weight_map": {"model.language_model.embed_tokens.weight": "sub/../../escape.safetensors"}}"#,
            ),
            (
                "current_dir_segment",
                r#"{"weight_map": {"model.language_model.embed_tokens.weight": "./model.safetensors"}}"#,
            ),
            (
                "absolute_path",
                r#"{"weight_map": {"model.language_model.embed_tokens.weight": "/etc/passwd"}}"#,
            ),
            (
                "empty_path",
                r#"{"weight_map": {"model.language_model.embed_tokens.weight": ""}}"#,
            ),
            (
                "non_string_number",
                r#"{"weight_map": {"model.language_model.embed_tokens.weight": 42}}"#,
            ),
            (
                "non_string_null",
                r#"{"weight_map": {"model.language_model.embed_tokens.weight": null}}"#,
            ),
        ] {
            let dir = tempfile::tempdir().expect("tempdir");
            fs::write(dir.path().join("model.safetensors.index.json"), index_json)
                .expect("write index");
            let err = MuseGlimmerWeights::open_dir(dir.path())
                .expect_err(&format!("case '{label}' must be rejected"));
            assert!(
                matches!(err, MuseGlimmerWeightError::InvalidSafetensors(_)),
                "case '{label}' expected InvalidSafetensors, got {err:?}"
            );
        }

        // Hugging Face Hub cache snapshots store shards as symlinks into sibling `../../blobs/`.
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let root = tempfile::tempdir().expect("tempdir");
            let blobs = root.path().join("blobs");
            let snap = root.path().join("snapshots").join("rev1");
            fs::create_dir_all(&blobs).expect("blobs dir");
            fs::create_dir_all(&snap).expect("snap dir");
            let raw = bf16_bytes(&vec![0.5f32; 64]);
            let blob_file = blobs.join("sha256blob");
            write_synthetic_safetensors(
                &blob_file,
                &[
                    (
                        "model.language_model.embed_tokens.weight",
                        "BF16",
                        &[8, 8],
                        &raw,
                    ),
                    ("lm_head.weight", "BF16", &[8, 8], &raw),
                ],
                false,
            );
            symlink(
                "../../blobs/sha256blob",
                snap.join("model-00001.safetensors"),
            )
            .expect("symlink shard");
            fs::write(
                snap.join("model.safetensors.index.json"),
                r#"{"weight_map": {"model.language_model.embed_tokens.weight": "model-00001.safetensors", "lm_head.weight": "model-00001.safetensors"}}"#,
            )
            .expect("write index");
            let loaded = MuseGlimmerWeights::open_dir(&snap)
                .expect("HF Hub snapshot symlinks into sibling blobs must load");
            assert_eq!(loaded.shard_paths().len(), 1);
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn unaligned_mod16_eq_8_shard_loads_via_pread_under_metal_debug_layer() {
        let Ok(device) = Device::open(&[metal::nn::RMSNORM_KERNEL]) else {
            return;
        };
        let dir = tempfile::tempdir().expect("tempdir");
        let vals: Vec<f32> = (0..(8 * 64)).map(|i| (i as f32) * 0.01 - 1.0).collect();
        let raw = bf16_bytes(&vals);
        let norm_raw = bf16_bytes(&vec![-0.1f32; 64]);
        let base = write_synthetic_safetensors(
            &dir.path().join("model.safetensors"),
            &[
                (
                    "model.language_model.embed_tokens.weight",
                    "BF16",
                    &[8, 64],
                    &raw,
                ),
                ("lm_head.weight", "BF16", &[8, 64], &raw),
                ("model.language_model.norm.weight", "BF16", &[64], &norm_raw),
            ],
            true,
        );
        assert_eq!(base % 16, 8);

        let weights = MuseGlimmerWeights::open_dir(dir.path()).expect("open");
        assert_eq!(weights.alignment_warnings().len(), 1);
        let mut uploader = MuseGlimmerUploader::new(&device, &weights).expect("uploader");
        let embed = uploader
            .upload_linear("model.language_model.embed_tokens", 8, 64)
            .expect("upload embed");
        assert_eq!(uploader.pread_loaded_tensors(), 1);
        assert_eq!(uploader.dma_loaded_tensors(), 0);
        // Zero double-residency: uploaded bytes equal exact tensor byte size, no whole-shard duplicate!
        assert_eq!(uploader.uploaded_bytes(), raw.len());
        match embed {
            GpuLinearWeight::Bf16 { weight, .. } => {
                assert_eq!(weight.as_bytes().as_ptr() as usize % 16, 0);
                assert_eq!(weight.len(), raw.len());
                assert_eq!(weight.as_bytes(), raw.as_slice());
            }
            _ => panic!("expected BF16 weight"),
        }
    }
}
