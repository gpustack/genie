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

use blocks::gguf::{GgmlType, GgufError, GgufFile, GgufShardSet, GgufShardTensor, GgufTensorInfo};
use blocks::{norm_weight_centering_warning, NormWeightCentering};
use metal::ane_ffn::QuantizedTriple;
use metal::io::{
    AnyIoTransport, ExpertIoTransport, IoBatchOp, IoError, PreadTransport, ShardReadSpan,
};
use metal::nn::ggml_linear::{GgmlWeight, GgmlWeightFormat};
use metal::nn::{
    Buffer, Device, EmbedWeight, EmbedWeightFormat, GpuError, LinearWeight, WeightFormat,
};
use serde_json::Value as JsonValue;
use sha2::{Digest, Sha256};

use crate::config::{MuseGlimmerConfig, MuseGlimmerConfigError, QUANT_GROUP_64};
use crate::mmap::{MappedShard, MmapError};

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
    Gguf(GgufError),
    Config(MuseGlimmerConfigError),
    Mmap(MmapError),
    InvalidSafetensors(String),
    MissingTensor(String),
    ShapeMismatch {
        tensor: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    InvalidNormStatistics {
        tensor: String,
        class: &'static str,
        detail: String,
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
            Self::Gguf(err) => write!(f, "GGUF weight error: {err}"),
            Self::Config(err) => write!(f, "GGUF weight config error: {err}"),
            Self::Mmap(err) => write!(f, "weight mmap error: {err}"),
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
            Self::InvalidNormStatistics {
                tensor,
                class,
                detail,
            } => write!(
                f,
                "GGUF norm tensor '{tensor}' failed {class} validation: {detail}"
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
            Self::Gguf(err) => Some(err),
            Self::Config(err) => Some(err),
            Self::Mmap(err) => Some(err),
            Self::Transport(err) => Some(err),
            Self::Gpu(err) => Some(err),
            _ => None,
        }
    }
}

impl From<GgufError> for MuseGlimmerWeightError {
    fn from(err: GgufError) -> Self {
        Self::Gguf(err)
    }
}

impl From<MuseGlimmerConfigError> for MuseGlimmerWeightError {
    fn from(err: MuseGlimmerConfigError) -> Self {
        Self::Config(err)
    }
}

impl From<MmapError> for MuseGlimmerWeightError {
    fn from(err: MmapError) -> Self {
        Self::Mmap(err)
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

/// Owned GPU linear projection weight (affine `Q{4,5,6,8}G64`, `BF16`, `F32`, or GGML dense).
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
    Ggml {
        format: GgmlWeightFormat,
        shard_index: usize,
        byte_offset: u64,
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
            | Self::F32 { out_features, .. }
            | Self::Ggml { out_features, .. } => *out_features,
        }
    }

    pub const fn in_features(&self) -> usize {
        match self {
            Self::Affine { in_features, .. }
            | Self::Bf16 { in_features, .. }
            | Self::F32 { in_features, .. }
            | Self::Ggml { in_features, .. } => *in_features,
        }
    }

    pub const fn is_ggml(&self) -> bool {
        matches!(self, Self::Ggml { .. })
    }

    pub const fn ggml_format(&self) -> Option<GgmlWeightFormat> {
        match self {
            Self::Ggml { format, .. } => Some(*format),
            _ => None,
        }
    }

    pub const fn try_weight_format(&self) -> Option<WeightFormat> {
        match self {
            Self::Affine { bits, .. } => Some(bits.weight_format()),
            Self::Bf16 { .. } => Some(WeightFormat::Bf16),
            Self::F32 { .. } => Some(WeightFormat::F32),
            Self::Ggml { .. } => None,
        }
    }

    pub const fn format(&self) -> WeightFormat {
        match self {
            Self::Affine { bits, .. } => bits.weight_format(),
            Self::Bf16 { .. } => WeightFormat::Bf16,
            Self::F32 { .. } => WeightFormat::F32,
            Self::Ggml { .. } => {
                panic!("Ggml weight has no affine/dense WeightFormat; use ggml_format()")
            }
        }
    }

    pub fn as_ggml_weight(&self) -> Option<GgmlWeight<'_>> {
        match self {
            Self::Ggml {
                format,
                byte_offset,
                weight,
                ..
            } => Some(GgmlWeight::new(*format, weight, *byte_offset)),
            _ => None,
        }
    }

    pub fn try_as_linear_weight(&self) -> Option<LinearWeight<'_>> {
        match self {
            Self::Affine {
                bits: QuantBits::Q4,
                packed,
                scales,
                biases,
                ..
            } => Some(LinearWeight::Q4G64 {
                packed,
                scales,
                biases,
            }),
            Self::Affine {
                bits: QuantBits::Q5,
                packed,
                scales,
                biases,
                ..
            } => Some(LinearWeight::Q5G64 {
                packed,
                scales,
                biases,
            }),
            Self::Affine {
                bits: QuantBits::Q6,
                packed,
                scales,
                biases,
                ..
            } => Some(LinearWeight::Q6G64 {
                packed,
                scales,
                biases,
            }),
            Self::Affine {
                bits: QuantBits::Q8,
                packed,
                scales,
                biases,
                ..
            } => Some(LinearWeight::Q8G64 {
                packed,
                scales,
                biases,
            }),
            Self::Bf16 { weight, .. } => Some(LinearWeight::Bf16 { weight }),
            Self::F32 { weight, .. } => Some(LinearWeight::F32 { weight }),
            Self::Ggml { .. } => None,
        }
    }

    pub fn as_linear_weight(&self) -> LinearWeight<'_> {
        self.try_as_linear_weight()
            .expect("as_linear_weight() called on Ggml weight; use as_ggml_weight() or try_as_linear_weight()")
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
            Self::Ggml {
                format,
                byte_offset,
                weight,
                ..
            } => EmbedWeight::Ggml {
                format: *format,
                table: weight,
                table_offset_bytes: *byte_offset,
            },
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

    /// Total GPU buffer bytes spanned by this projection.
    pub fn gpu_bytes(&self) -> usize {
        match self {
            Self::Affine {
                packed,
                scales,
                biases,
                ..
            } => packed.len() + scales.len() + biases.len(),
            Self::Bf16 { weight, .. } | Self::F32 { weight, .. } => weight.len(),
            Self::Ggml {
                format,
                out_features,
                in_features,
                ..
            } => format
                .tensor_bytes(*out_features, *in_features)
                .unwrap_or(0),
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
// GGUF v3 Backbone Indexer, Per-Class Norm Validation, & Cold-Tier Identity
// ---------------------------------------------------------------------------

const GGUF_WEIGHT_IDENTITY_DOMAIN: &str = "genie.muse-glimmer-gguf-weight-identity/1";

/// Map a [`GgmlType`] to one of the 16 dense [`GgmlWeightFormat`]s supported
/// by `crates/metal`'s `ggml_linear` & `embed_gather` dispatchers.
pub const fn ggml_type_to_weight_format(ggml_type: GgmlType) -> Option<GgmlWeightFormat> {
    match ggml_type {
        GgmlType::Q8_0 => Some(GgmlWeightFormat::Q8_0),
        GgmlType::Q2_K => Some(GgmlWeightFormat::Q2K),
        GgmlType::Q3_K => Some(GgmlWeightFormat::Q3K),
        GgmlType::Q4_K => Some(GgmlWeightFormat::Q4K),
        GgmlType::Q5_K => Some(GgmlWeightFormat::Q5K),
        GgmlType::Q6_K => Some(GgmlWeightFormat::Q6K),
        GgmlType::Iq2Xxs => Some(GgmlWeightFormat::Iq2Xxs),
        GgmlType::Iq2Xs => Some(GgmlWeightFormat::Iq2Xs),
        GgmlType::Iq3Xxs => Some(GgmlWeightFormat::Iq3Xxs),
        GgmlType::Iq1S => Some(GgmlWeightFormat::Iq1S),
        GgmlType::Iq4Nl => Some(GgmlWeightFormat::Iq4Nl),
        GgmlType::Iq3S => Some(GgmlWeightFormat::Iq3S),
        GgmlType::Iq2S => Some(GgmlWeightFormat::Iq2S),
        GgmlType::Iq4Xs => Some(GgmlWeightFormat::Iq4Xs),
        GgmlType::Iq1M => Some(GgmlWeightFormat::Iq1M),
        GgmlType::Q2_0 => Some(GgmlWeightFormat::Q2_0),
        _ => None,
    }
}

/// Statistical validation class for GGUF 1D norm weight tensors in `muse-glimmer`.
///
/// All GGUF `muse-glimmer` norm tensors are stored one-centered (`load_shift == 0.0`),
/// but `output_norm.weight` has signed mean `-0.0112` with `|mean| = 2.977` while
/// the 4 per-layer sandwich norms and synthesized Q/K norms are strictly positive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgufNormClass {
    /// Per-layer sandwich norms (`attn_norm`, `post_attention_norm`, `ffn_norm`,
    /// `post_ffw_norm`) and synthesized Q/K norms (`attn_q_norm`, `attn_k_norm`):
    /// all finite, `mean in [0.35, 8.0]`, `positive_fraction >= 0.90`.
    UnitScalePositive,
    /// Final `output_norm.weight`: all finite, `mean(|w|) in [0.50, 10.0]`.
    /// NEVER checks `signed_mean > 0.25` (real checkpoint has `signed_mean = -0.0112`).
    SignedHighMagnitude,
}

impl GgufNormClass {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnitScalePositive => "UnitScalePositive",
            Self::SignedHighMagnitude => "SignedHighMagnitude",
        }
    }
}

/// Fail-closed statistical validator for a GGUF 1D norm vector.
pub fn validate_gguf_norm_values(
    tensor: &str,
    class: GgufNormClass,
    values: &[f32],
) -> Result<(), MuseGlimmerWeightError> {
    if values.is_empty() {
        return Err(MuseGlimmerWeightError::InvalidNormStatistics {
            tensor: tensor.to_string(),
            class: class.as_str(),
            detail: "norm tensor is empty".to_string(),
        });
    }
    let mut sum = 0.0f64;
    let mut abs_sum = 0.0f64;
    let mut pos_count = 0usize;
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(MuseGlimmerWeightError::InvalidNormStatistics {
                tensor: tensor.to_string(),
                class: class.as_str(),
                detail: format!("non-finite value {v} at index {idx}"),
            });
        }
        let vf = f64::from(v);
        sum += vf;
        abs_sum += vf.abs();
        if v > 0.0 {
            pos_count += 1;
        }
    }
    let n = values.len() as f64;
    let mean = sum / n;
    let abs_mean = abs_sum / n;
    let pos_frac = (pos_count as f64) / n;

    match class {
        GgufNormClass::UnitScalePositive => {
            if !(0.35..=8.0).contains(&mean) || pos_frac < 0.90 {
                return Err(MuseGlimmerWeightError::InvalidNormStatistics {
                    tensor: tensor.to_string(),
                    class: class.as_str(),
                    detail: format!(
                        "expected mean in [0.35, 8.0] and positive_fraction >= 0.90, got mean={mean:.5}, positive_fraction={pos_frac:.4}"
                    ),
                });
            }
        }
        GgufNormClass::SignedHighMagnitude => {
            if !(0.50..=10.0).contains(&abs_mean) {
                return Err(MuseGlimmerWeightError::InvalidNormStatistics {
                    tensor: tensor.to_string(),
                    class: class.as_str(),
                    detail: format!(
                        "expected abs_mean in [0.50, 10.0], got abs_mean={abs_mean:.5} (signed_mean={mean:.5})"
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Storage dtype of a GGUF vocabulary tensor (`token_embd.weight` or `output.weight`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MuseGlimmerGgufVocabDtype {
    F32,
    F16,
    Bf16,
    Ggml(GgmlWeightFormat),
}

impl MuseGlimmerGgufVocabDtype {
    fn from_ggml_type(tensor: &str, ggml_type: GgmlType) -> Result<Self, MuseGlimmerWeightError> {
        match ggml_type {
            GgmlType::F32 => Ok(Self::F32),
            GgmlType::F16 => Ok(Self::F16),
            GgmlType::Bf16 => Ok(Self::Bf16),
            other => ggml_type_to_weight_format(other)
                .map(Self::Ggml)
                .ok_or_else(|| {
                    MuseGlimmerWeightError::UnsupportedQuantization(format!(
                        "unsupported GGUF vocab dtype {other:?} on '{tensor}'"
                    ))
                }),
        }
    }
}

/// Header-level descriptor for one vocabulary matrix (`token_embd.weight` or `output.weight`),
/// preserving 64-bit file offsets (`> 4 GiB` safe) for `T9`/`T10` `DFlash2` integration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseGlimmerGgufVocabTensorDesc {
    pub name: String,
    pub shard_index: usize,
    pub byte_offset: u64,
    pub byte_len: u64,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub dtype: MuseGlimmerGgufVocabDtype,
}

/// Header-level vocabulary descriptor exported by [`MuseGlimmerGgufWeights`].
///
/// Both tensors are RAW (`draftEmbeddingNorm = false`, `draftSoftcap = false`,
/// `tied_word_embeddings = false`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseGlimmerGgufVocabularyDescriptor {
    pub embed_tokens: MuseGlimmerGgufVocabTensorDesc,
    pub lm_head: Option<MuseGlimmerGgufVocabTensorDesc>,
    pub tied_word_embeddings: bool,
}

/// Summary of tensor formats discovered inside a `muse-glimmer` GGUF backbone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseGlimmerGgufFormatSummary {
    pub ggml_linear_formats: Vec<GgmlWeightFormat>,
    pub dense_linear_formats: Vec<WeightFormat>,
    pub embed_ggml_format: Option<GgmlWeightFormat>,
    pub embed_dense_format: Option<EmbedWeightFormat>,
    pub backbone_tensor_bytes: u64,
}

/// Header-only GGUF v3 backbone indexer, format validator, vocabulary descriptor,
/// and Cold-Tier `weight_identity()` generator for `muse-glimmer`.
#[derive(Debug)]
pub struct MuseGlimmerGgufWeights {
    shards: GgufShardSet,
    config: MuseGlimmerConfig,
    format_summary: MuseGlimmerGgufFormatSummary,
    vocab_desc: MuseGlimmerGgufVocabularyDescriptor,
    weight_identity: String,
}

impl MuseGlimmerGgufWeights {
    /// Open and validate a `muse-glimmer` GGUF file or directory (auto-discovering split shards).
    pub fn open(path: &Path) -> Result<Self, MuseGlimmerWeightError> {
        let discovered = blocks::gguf::discover_gguf_shards(path)?;
        let shards = GgufShardSet::open_explicit(&discovered.backbone_shards, &[])?;
        Self::from_shard_set(shards)
    }

    /// Validate all `3 + 14 * num_layers` backbone tensors in `shards` without
    /// reading weight payloads.
    pub fn from_shard_set(shards: GgufShardSet) -> Result<Self, MuseGlimmerWeightError> {
        let config = MuseGlimmerConfig::from_gguf_shard_set(&shards)?;
        let tc = &config.text_config;

        let mut ggml_linear_formats: Vec<GgmlWeightFormat> = Vec::new();
        let mut dense_linear_formats: Vec<WeightFormat> = Vec::new();
        let mut push_ggml = |fmt: GgmlWeightFormat| {
            if !ggml_linear_formats.contains(&fmt) {
                ggml_linear_formats.push(fmt);
            }
        };
        let mut push_dense = |fmt: WeightFormat| {
            if !dense_linear_formats.contains(&fmt) {
                dense_linear_formats.push(fmt);
            }
        };

        let check_matrix = |name: &str,
                            in_features: usize,
                            out_features: usize|
         -> Result<&GgufShardTensor, MuseGlimmerWeightError> {
            let t = shards
                .tensor(name)
                .ok_or_else(|| MuseGlimmerWeightError::MissingTensor(name.to_string()))?;
            let expected = [in_features as u64, out_features as u64];
            if t.info.dims.as_slice() != expected {
                return Err(MuseGlimmerWeightError::ShapeMismatch {
                    tensor: name.to_string(),
                    expected: vec![in_features, out_features],
                    actual: t.info.dims.iter().map(|&d| d as usize).collect(),
                });
            }
            if !matches!(t.info.ggml_type, GgmlType::F32 | GgmlType::Bf16)
                && ggml_type_to_weight_format(t.info.ggml_type).is_none()
            {
                return Err(MuseGlimmerWeightError::UnsupportedQuantization(format!(
                    "tensor '{name}' uses unsupported GGUF matrix type {:?}",
                    t.info.ggml_type
                )));
            }
            if let Some(fmt) = ggml_type_to_weight_format(t.info.ggml_type) {
                let _ = fmt.tensor_bytes(out_features, in_features)?;
            }
            Ok(t)
        };

        let check_1d_norm =
            |name: &str, expected_len: usize| -> Result<(), MuseGlimmerWeightError> {
                let t = shards
                    .tensor(name)
                    .ok_or_else(|| MuseGlimmerWeightError::MissingTensor(name.to_string()))?;
                if t.info.dims.as_slice() != [expected_len as u64] {
                    return Err(MuseGlimmerWeightError::ShapeMismatch {
                        tensor: name.to_string(),
                        expected: vec![expected_len],
                        actual: t.info.dims.iter().map(|&d| d as usize).collect(),
                    });
                }
                if !matches!(
                    t.info.ggml_type,
                    GgmlType::F32 | GgmlType::Bf16 | GgmlType::F16
                ) {
                    return Err(MuseGlimmerWeightError::UnsupportedDtype(format!(
                        "{name}: {:?}",
                        t.info.ggml_type
                    )));
                }
                Ok(())
            };

        // 1. Global tensors: `token_embd.weight`, `output_norm.weight`, `output.weight`.
        let embed_t = check_matrix("token_embd.weight", tc.hidden_size, tc.vocab_size)?;
        let (embed_ggml_format, embed_dense_format) = match embed_t.info.ggml_type {
            GgmlType::Bf16 => (None, Some(EmbedWeightFormat::Bf16)),
            GgmlType::F32 => (None, Some(EmbedWeightFormat::F32)),
            other => {
                let fmt = ggml_type_to_weight_format(other).ok_or_else(|| {
                    MuseGlimmerWeightError::UnsupportedQuantization(format!(
                        "token_embd.weight unsupported type {other:?}"
                    ))
                })?;
                (Some(fmt), None)
            }
        };

        check_1d_norm("output_norm.weight", tc.hidden_size)?;

        let out_t = check_matrix("output.weight", tc.hidden_size, tc.vocab_size)?;
        match out_t.info.ggml_type {
            GgmlType::Bf16 => push_dense(WeightFormat::Bf16),
            GgmlType::F32 => push_dense(WeightFormat::F32),
            other => {
                if let Some(fmt) = ggml_type_to_weight_format(other) {
                    push_ggml(fmt);
                }
            }
        }

        // 2. Per-layer tensors (`14` per layer).
        for i in 0..tc.num_hidden_layers {
            check_1d_norm(&format!("blk.{i}.attn_norm.weight"), tc.hidden_size)?;
            check_1d_norm(
                &format!("blk.{i}.post_attention_norm.weight"),
                tc.hidden_size,
            )?;
            check_1d_norm(&format!("blk.{i}.ffn_norm.weight"), tc.hidden_size)?;
            check_1d_norm(&format!("blk.{i}.post_ffw_norm.weight"), tc.hidden_size)?;
            check_1d_norm(&format!("blk.{i}.attn_q_norm.weight"), tc.head_dim)?;
            check_1d_norm(&format!("blk.{i}.attn_k_norm.weight"), tc.head_dim)?;

            for (suffix, in_f, out_f) in [
                ("attn_q.weight", tc.hidden_size, tc.q_dim()),
                ("attn_k.weight", tc.hidden_size, tc.kv_dim()),
                ("attn_v.weight", tc.hidden_size, tc.kv_dim()),
                ("attn_gate.weight", tc.hidden_size, tc.q_dim()),
                ("attn_output.weight", tc.q_dim(), tc.hidden_size),
                ("ffn_gate.weight", tc.hidden_size, tc.intermediate_size),
                ("ffn_up.weight", tc.hidden_size, tc.intermediate_size),
                ("ffn_down.weight", tc.intermediate_size, tc.hidden_size),
            ] {
                let name = format!("blk.{i}.{suffix}");
                let t = check_matrix(&name, in_f, out_f)?;
                match t.info.ggml_type {
                    GgmlType::Bf16 => push_dense(WeightFormat::Bf16),
                    GgmlType::F32 => push_dense(WeightFormat::F32),
                    other => {
                        if let Some(fmt) = ggml_type_to_weight_format(other) {
                            push_ggml(fmt);
                        }
                    }
                }
            }
        }

        let embed_desc = MuseGlimmerGgufVocabTensorDesc {
            name: "token_embd.weight".to_string(),
            shard_index: embed_t.shard_index,
            byte_offset: embed_t.info.data_offset,
            byte_len: embed_t.info.byte_len,
            vocab_size: tc.vocab_size,
            hidden_size: tc.hidden_size,
            dtype: MuseGlimmerGgufVocabDtype::from_ggml_type(
                "token_embd.weight",
                embed_t.info.ggml_type,
            )?,
        };
        let lm_head_desc = MuseGlimmerGgufVocabTensorDesc {
            name: "output.weight".to_string(),
            shard_index: out_t.shard_index,
            byte_offset: out_t.info.data_offset,
            byte_len: out_t.info.byte_len,
            vocab_size: tc.vocab_size,
            hidden_size: tc.hidden_size,
            dtype: MuseGlimmerGgufVocabDtype::from_ggml_type(
                "output.weight",
                out_t.info.ggml_type,
            )?,
        };

        let format_summary = MuseGlimmerGgufFormatSummary {
            ggml_linear_formats,
            dense_linear_formats,
            embed_ggml_format,
            embed_dense_format,
            backbone_tensor_bytes: shards.backbone_tensor_bytes(),
        };
        let vocab_desc = MuseGlimmerGgufVocabularyDescriptor {
            embed_tokens: embed_desc,
            lm_head: Some(lm_head_desc),
            tied_word_embeddings: false,
        };
        let weight_identity = compute_gguf_weight_identity(&shards, None)?;

        Ok(Self {
            shards,
            config,
            format_summary,
            vocab_desc,
            weight_identity,
        })
    }

    /// Recompute Cold-Tier `weight_identity()` incorporating an active `mmproj`
    /// GGUF file (or `None` for text-only mode).
    pub fn attach_mmproj(
        &mut self,
        mmproj: Option<&GgufFile>,
    ) -> Result<(), MuseGlimmerWeightError> {
        if let Some(mm) = mmproj {
            self.config.apply_mmproj_file(mm)?;
        }
        self.weight_identity = compute_gguf_weight_identity(&self.shards, mmproj)?;
        Ok(())
    }

    /// Builder variant of [`Self::attach_mmproj`].
    pub fn with_mmproj_path(
        mut self,
        mmproj_path: Option<&Path>,
    ) -> Result<Self, MuseGlimmerWeightError> {
        if let Some(path) = mmproj_path {
            let mm = GgufFile::open(path)?;
            self.attach_mmproj(Some(&mm))?;
        } else {
            self.attach_mmproj(None)?;
        }
        Ok(self)
    }

    pub const fn shards(&self) -> &GgufShardSet {
        &self.shards
    }

    pub const fn config(&self) -> &MuseGlimmerConfig {
        &self.config
    }

    pub const fn format_summary(&self) -> &MuseGlimmerGgufFormatSummary {
        &self.format_summary
    }

    pub const fn vocabulary_descriptor(&self) -> &MuseGlimmerGgufVocabularyDescriptor {
        &self.vocab_desc
    }

    /// Deterministic SHA-256 hex digest covering backbone shards/tensors AND
    /// active `mmproj` identity for SSD Cold-Tier namespace isolation.
    pub fn weight_identity(&self) -> &str {
        &self.weight_identity
    }
}

const GGUF_IDENTITY_SAMPLE_BYTES: usize = 4096;

fn read_gguf_head_mid_tail_samples(
    path: &Path,
    file_len: u64,
) -> Result<[Vec<u8>; 3], MuseGlimmerWeightError> {
    use std::io::{Read, Seek, SeekFrom};

    let mut file = std::fs::File::open(path).map_err(|source| MuseGlimmerWeightError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let sample_len = usize::try_from(file_len.min(GGUF_IDENTITY_SAMPLE_BYTES as u64)).unwrap_or(0);
    let mut head = vec![0u8; sample_len];
    file.read_exact(&mut head)
        .map_err(|source| MuseGlimmerWeightError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let mid_start = (file_len / 2).min(file_len.saturating_sub(sample_len as u64));
    file.seek(SeekFrom::Start(mid_start))
        .map_err(|source| MuseGlimmerWeightError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let mut mid = vec![0u8; sample_len];
    file.read_exact(&mut mid)
        .map_err(|source| MuseGlimmerWeightError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let tail_start = file_len.saturating_sub(sample_len as u64);
    file.seek(SeekFrom::Start(tail_start))
        .map_err(|source| MuseGlimmerWeightError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let mut tail = vec![0u8; sample_len];
    file.read_exact(&mut tail)
        .map_err(|source| MuseGlimmerWeightError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    Ok([head, mid, tail])
}

fn compute_gguf_weight_identity(
    shards: &GgufShardSet,
    mmproj: Option<&GgufFile>,
) -> Result<String, MuseGlimmerWeightError> {
    let mut hasher = Sha256::new();
    hasher.update(GGUF_WEIGHT_IDENTITY_DOMAIN.as_bytes());
    hasher.update([0u8]);

    let backbone = shards.backbone_shards();
    hasher.update((backbone.len() as u64).to_le_bytes());
    let mut shard_entries: Vec<(String, u64, Option<&Path>)> = backbone
        .iter()
        .map(|s| {
            let name = s
                .path
                .as_deref()
                .and_then(Path::file_name)
                .and_then(|n| n.to_str())
                .unwrap_or("<shard>")
                .to_string();
            (name, s.file_len, s.path.as_deref())
        })
        .collect();
    shard_entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (name, len, path) in shard_entries {
        hasher.update((name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(len.to_le_bytes());
        if let Some(p) = path {
            let [head, mid, tail] = read_gguf_head_mid_tail_samples(p, len)?;
            hasher.update(&head);
            hasher.update(&mid);
            hasher.update(&tail);
        }
    }

    let mut tensor_names: Vec<&str> = shards.tensor_names().iter().map(String::as_str).collect();
    tensor_names.sort_unstable();
    hasher.update((tensor_names.len() as u64).to_le_bytes());
    for name in tensor_names {
        if let Some(t) = shards.tensor(name) {
            hasher.update((name.len() as u64).to_le_bytes());
            hasher.update(name.as_bytes());
            hasher.update((t.shard_index as u64).to_le_bytes());
            hasher.update(t.info.ggml_type.as_u32().to_le_bytes());
            hasher.update(t.info.data_offset.to_le_bytes());
            hasher.update(t.info.byte_len.to_le_bytes());
            hasher.update((t.info.dims.len() as u64).to_le_bytes());
            for &d in &t.info.dims {
                hasher.update(d.to_le_bytes());
            }
        }
    }

    if let Some(mm) = mmproj {
        hasher.update([1u8]);
        let mm_name = mm
            .path
            .as_deref()
            .and_then(Path::file_name)
            .and_then(|n| n.to_str())
            .unwrap_or("<mmproj>");
        hasher.update((mm_name.len() as u64).to_le_bytes());
        hasher.update(mm_name.as_bytes());
        hasher.update(mm.file_len.to_le_bytes());
        if let Some(p) = mm.path.as_deref() {
            let [head, mid, tail] = read_gguf_head_mid_tail_samples(p, mm.file_len)?;
            hasher.update(&head);
            hasher.update(&mid);
            hasher.update(&tail);
        }
        let proj_type = mm
            .metadata_str("clip.vision.projector_type")
            .or_else(|| mm.metadata_str("clip.projector_type"))
            .unwrap_or("");
        hasher.update((proj_type.len() as u64).to_le_bytes());
        hasher.update(proj_type.as_bytes());

        let mut mm_tensors: Vec<&GgufTensorInfo> = mm.tensors.iter().collect();
        mm_tensors.sort_by(|a, b| a.name.cmp(&b.name));
        hasher.update((mm_tensors.len() as u64).to_le_bytes());
        for t in mm_tensors {
            hasher.update((t.name.len() as u64).to_le_bytes());
            hasher.update(t.name.as_bytes());
            hasher.update(t.ggml_type.as_u32().to_le_bytes());
            hasher.update(t.data_offset.to_le_bytes());
            hasher.update(t.byte_len.to_le_bytes());
            hasher.update((t.dims.len() as u64).to_le_bytes());
            for &d in &t.dims {
                hasher.update(d.to_le_bytes());
            }
        }
    } else {
        hasher.update([0u8]);
    }

    let digest = hasher.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

/// Decode a 1D `F32`/`BF16`/`F16` tensor directly from a read-only `MappedShard` slice (`0` COW writes).
pub(crate) fn decode_gguf_1d_f32_from_shard(
    shard: &MappedShard,
    tensor_name: &str,
    ggml_type: GgmlType,
    data_offset: u64,
    byte_len: u64,
    expected_len: usize,
) -> Result<Vec<f32>, MuseGlimmerWeightError> {
    let byte_len_usize = usize::try_from(byte_len).map_err(|_| {
        MuseGlimmerWeightError::UnsupportedQuantization(format!(
            "tensor '{tensor_name}' byte length {byte_len} overflows usize"
        ))
    })?;
    let raw = shard.slice(data_offset, byte_len_usize)?;
    let dtype = match ggml_type {
        GgmlType::F32 => Dtype::F32,
        GgmlType::Bf16 => Dtype::Bf16,
        GgmlType::F16 => Dtype::F16,
        other => {
            return Err(MuseGlimmerWeightError::UnsupportedDtype(format!(
                "{tensor_name}: {other:?}"
            )));
        }
    };
    let vals = decode_bytes_to_f32(dtype, raw)?;
    if vals.len() != expected_len {
        return Err(MuseGlimmerWeightError::ShapeMismatch {
            tensor: tensor_name.to_string(),
            expected: vec![expected_len],
            actual: vec![vals.len()],
        });
    }
    Ok(vals)
}

/// Build a zero-copy [`GpuLinearWeight`] referencing a whole-shard `MAP_PRIVATE` Metal [`Buffer`].
///
/// - GGML quantized tensors bind directly at `data_offset: u64` (`0` copy, `0` dirty pages).
/// - `BF16`/`F32` tensors use `device.buffer_view(...)` when 16-byte aligned (`0` copy, `0` dirty pages),
///   falling back to an aligned copy only if a synthetic file has `< 16 B` alignment.
/// - `F16` tensors (if encountered in an `mmproj`) convert to `BF16` in a fresh aligned buffer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bind_gguf_linear_zero_copy(
    device: &Device,
    shard: &MappedShard,
    shard_buffer: &Buffer,
    shard_index: usize,
    tensor_name: &str,
    ggml_type: GgmlType,
    data_offset: u64,
    byte_len: u64,
    out_features: usize,
    in_features: usize,
) -> Result<GpuLinearWeight, MuseGlimmerWeightError> {
    if let Some(format) = ggml_type_to_weight_format(ggml_type) {
        let expected_bytes = format.tensor_bytes(out_features, in_features)? as u64;
        if byte_len != expected_bytes {
            return Err(MuseGlimmerWeightError::UnsupportedQuantization(format!(
                "GGUF tensor '{tensor_name}' byte_len {byte_len} != expected {expected_bytes} for {}",
                format.as_str()
            )));
        }
        return Ok(GpuLinearWeight::Ggml {
            format,
            shard_index,
            byte_offset: data_offset,
            weight: shard_buffer.clone(),
            out_features,
            in_features,
        });
    }

    let byte_len_usize = usize::try_from(byte_len).map_err(|_| {
        MuseGlimmerWeightError::UnsupportedQuantization(format!(
            "tensor '{tensor_name}' byte_len {byte_len} overflows usize"
        ))
    })?;
    match ggml_type {
        GgmlType::Bf16 => {
            let weight = if data_offset.is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64) {
                let off_usize = usize::try_from(data_offset).map_err(|_| {
                    MuseGlimmerWeightError::UnsupportedQuantization(format!(
                        "tensor '{tensor_name}' offset {data_offset} overflows usize"
                    ))
                })?;
                device.buffer_view(shard_buffer, off_usize, byte_len_usize)?
            } else {
                device.buffer_from_bytes(shard.slice(data_offset, byte_len_usize)?)?
            };
            Ok(GpuLinearWeight::Bf16 {
                weight,
                out_features,
                in_features,
            })
        }
        GgmlType::F32 => {
            let weight = if data_offset.is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64) {
                let off_usize = usize::try_from(data_offset).map_err(|_| {
                    MuseGlimmerWeightError::UnsupportedQuantization(format!(
                        "tensor '{tensor_name}' offset {data_offset} overflows usize"
                    ))
                })?;
                device.buffer_view(shard_buffer, off_usize, byte_len_usize)?
            } else {
                device.buffer_from_bytes(shard.slice(data_offset, byte_len_usize)?)?
            };
            Ok(GpuLinearWeight::F32 {
                weight,
                out_features,
                in_features,
            })
        }
        GgmlType::F16 => {
            let vals = decode_bytes_to_f32(Dtype::F16, shard.slice(data_offset, byte_len_usize)?)?;
            let mut bf16_bytes = Vec::with_capacity(vals.len() * 2);
            for v in vals {
                bf16_bytes.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
            let weight = device.buffer_from_bytes(&bf16_bytes)?;
            Ok(GpuLinearWeight::Bf16 {
                weight,
                out_features,
                in_features,
            })
        }
        other => Err(MuseGlimmerWeightError::UnsupportedQuantization(format!(
            "unsupported GGUF matrix type {other:?} on '{tensor_name}'"
        ))),
    }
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
