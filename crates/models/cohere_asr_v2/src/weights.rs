#![forbid(unsafe_code)]

//! Mixed-precision, alignment-safe safetensors weight loader for `cohere_asr_v2`.
//!
//! Handles:
//! - Shard discovery preferring `model.safetensors.index.json`, then `model.safetensors`,
//!   then sorted `*.safetensors` while strictly ignoring `fp8_scales.safetensors`.
//! - Physical byte-weighted 16B alignment check per shard: retains zero-copy `mmap` when
//!   `data_base % 16 == 0` and `gpu_aligned_bytes >= gpu_unaligned_bytes` (copying only
//!   individual odd-aligned 1D biases such as `aux_ctc.heads.8.net.1.bias`), and falls back
//!   with zero double-residency + `genie: warning:` + `F_NOCACHE` `pread` when unaligned
//!   (covering both upstream Nano Mode A `data_base % 16 == 8` and upstream 2.0 Mode B
//!   interior `abs_off % 16 == 14`).
//! - Static FP64 `BatchNorm1d` (`eps = 1e-5`) folding into `depthwise_conv` weights & bias.
//! - Unified `CohereLinear` supporting 2D/3D/4D `BF16`/`F32` and 2D affine `Q4/Q5/Q6/Q8G64`
//!   (plus `G128 -> G64` expansion) with coexisting 1D additive `.bias` and 2D `.biases`.
//! - Row-major gatherable tied `token_embedding.weight` (`EmbedWeight` + `LinearWeight`).
//! - Zero-sync pre-tiled `8x` `aux_ctc.boundary_head.enc_proj` + `sub` folding.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::fs::FileExt;
use std::path::{Component, Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Mutex;

use metal::nn::{
    Buffer, Device, EmbedWeight, EmbedWeightFormat, GpuError, LinearWeight, ParamDtype,
    WeightFormat,
};
use serde::Deserialize;
use thiserror::Error;

use crate::config::{
    CohereAsrV2Config, CohereAsrV2GenerationConfig, CohereAsrV2ProcessorConfig, CohereConfigError,
    MODEL_TYPE, QUANT_GROUP_128, QUANT_GROUP_64,
};
use crate::decoder::{decoder_fixed_overhead_bytes, decoder_per_chunk_workspace_bytes};
use crate::encoder::encoder_workspace_bytes;
use crate::mmap::{open_nocache_readonly, MappedShard};

/// Prefix of alignment-padding entries emitted by `tools/convert`.
pub const PAD_PREFIX: &str = "__genie_align_";

/// Sibling FP8 scale file present in upstream HF checkpoints that must be ignored.
pub const IGNORED_FP8_SCALES_FILENAME: &str = "fp8_scales.safetensors";

/// Required byte alignment for zero-copy GPU weight and bias buffers.
pub const WEIGHT_BUFFER_ALIGNMENT: usize = 16;

/// BatchNorm1d epsilon in `encoder.layers.<L>.conv.batch_norm`.
pub const BATCH_NORM_EPS: f64 = 1e-5;

/// Maximum accepted safetensors JSON header length (`128 MiB`).
const MAX_HEADER_BYTES: usize = 128 * 1024 * 1024;

/// Supported safetensors element dtypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    U32,
    I32,
    I64,
    F32,
    F16,
    Bf16,
    U8,
}

impl Dtype {
    pub const fn width(self) -> usize {
        match self {
            Self::I64 => 8,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::U8 => 1,
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "U32" => Some(Self::U32),
            "I32" => Some(Self::I32),
            "I64" => Some(Self::I64),
            "F32" => Some(Self::F32),
            "F16" => Some(Self::F16),
            "BF16" => Some(Self::Bf16),
            "U8" => Some(Self::U8),
            _ => None,
        }
    }

    pub const fn is_float(self) -> bool {
        matches!(self, Self::Bf16 | Self::F16 | Self::F32)
    }

    pub fn checked_elements(shape: &[usize]) -> Option<usize> {
        shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))
    }
}

/// Supported affine quantization bit widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantBits {
    Q4,
    Q5,
    Q6,
    Q8,
}

impl QuantBits {
    pub const fn from_u32(bits: u32) -> Option<Self> {
        match bits {
            4 => Some(Self::Q4),
            5 => Some(Self::Q5),
            6 => Some(Self::Q6),
            8 => Some(Self::Q8),
            _ => None,
        }
    }

    pub const fn bits(self) -> u32 {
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
}

/// Errors produced while opening, inspecting, or uploading `cohere_asr_v2` weights.
#[derive(Debug, Error)]
pub enum CohereWeightsError {
    #[error(transparent)]
    Config(#[from] CohereConfigError),
    #[error("I/O error on '{path}': {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("parse error in '{path}': {reason}")]
    Parse { path: String, reason: String },
    #[error("invalid checkpoint file '{path}': {reason}")]
    InvalidFile { path: String, reason: String },
    #[error("missing required tensor '{name}'")]
    MissingTensor { name: String },
    #[error("invalid tensor '{name}': {reason}")]
    InvalidTensor { name: String, reason: String },
    #[error("tensor '{name}' shape mismatch: expected {expected}, got {actual:?}")]
    ShapeMismatch {
        name: String,
        expected: String,
        actual: Vec<usize>,
    },
    #[error("tensor '{name}' dtype mismatch: expected {expected}, got {actual:?}")]
    DtypeMismatch {
        name: String,
        expected: String,
        actual: Dtype,
    },
    #[error("Metal GPU error: {0}")]
    Gpu(#[from] GpuError),
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct RawHeaderEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// Validated metadata and byte span of one tensor inside a safetensors shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    pub name: String,
    pub shard_index: usize,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub file_offset: u64,
    pub byte_len: usize,
}

/// Per-shard alignment summary captured during checkpoint inspection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardAlignmentSummary {
    pub shard_name: String,
    pub data_base: u64,
    pub gpu_aligned_bytes: u64,
    pub gpu_unaligned_bytes: u64,
    pub zero_copy_eligible: bool,
}

/// Static UMA byte breakdown for `genie plan` (`prefix_cache_budget = 0`, `lookup_window = 0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CohereAsrV2PlanningBytes {
    pub weight_bytes: u64,
    /// Per-chunk encoder + alignment + batch-scaled decoder workspace bytes (`max_mel_t = 3504`).
    pub per_chunk_workspace_bytes: u64,
    /// Fixed batch-independent single-stream decoder overhead bytes.
    pub per_stream_decoder_bytes: u64,
}

/// Discover weight safetensors shards inside `dir`, strictly ignoring `fp8_scales.safetensors`.
pub fn discover_shards(dir: &Path) -> Result<Vec<String>, CohereWeightsError> {
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.exists() {
        let raw = fs::read_to_string(&index_path).map_err(|source| CohereWeightsError::Io {
            path: index_path.display().to_string(),
            source,
        })?;
        let parsed: SafetensorsIndex =
            serde_json::from_str(&raw).map_err(|err| CohereWeightsError::Parse {
                path: index_path.display().to_string(),
                reason: err.to_string(),
            })?;
        let mut shards = BTreeSet::new();
        for shard_rel in parsed.weight_map.values() {
            validate_relative_shard_path(shard_rel, &index_path)?;
            if Path::new(shard_rel).file_name().and_then(|n| n.to_str())
                == Some(IGNORED_FP8_SCALES_FILENAME)
            {
                continue;
            }
            shards.insert(shard_rel.clone());
        }
        if shards.is_empty() {
            return Err(CohereWeightsError::InvalidFile {
                path: index_path.display().to_string(),
                reason: "weight_map references zero weight shards".to_owned(),
            });
        }
        return Ok(shards.into_iter().collect());
    }

    let single = dir.join("model.safetensors");
    if single.exists() {
        return Ok(vec!["model.safetensors".to_owned()]);
    }

    let mut found = Vec::new();
    let entries = fs::read_dir(dir).map_err(|source| CohereWeightsError::Io {
        path: dir.display().to_string(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| CohereWeightsError::Io {
            path: dir.display().to_string(),
            source,
        })?;
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        if name == IGNORED_FP8_SCALES_FILENAME || !name.ends_with(".safetensors") {
            continue;
        }
        if entry.path().is_file() {
            found.push(name.to_owned());
        }
    }
    found.sort();
    if found.is_empty() {
        return Err(CohereWeightsError::InvalidFile {
            path: dir.display().to_string(),
            reason: "no safetensors weight shards found".to_owned(),
        });
    }
    Ok(found)
}

fn validate_relative_shard_path(rel: &str, source_path: &Path) -> Result<(), CohereWeightsError> {
    let p = Path::new(rel);
    if p.is_absolute()
        || p.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err(CohereWeightsError::InvalidFile {
            path: source_path.display().to_string(),
            reason: format!("shard path '{rel}' escapes checkpoint directory"),
        });
    }
    Ok(())
}

/// Whether `name` belongs to one of the tiny decoder sibling projections that
/// `ShardUploader` stacks into contiguous GPU buffers (`self_qkv`, `cross_kv`,
/// `ffn_gate_up`) even when the underlying shard is zero-copy `mmap`-backed.
pub fn is_stacked_decoder_tensor(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("transf_decoder._decoder.layers.") else {
        return false;
    };
    let Some((_, tail)) = rest.split_once('.') else {
        return false;
    };
    let Some((proj, leaf)) = tail.rsplit_once('.') else {
        return false;
    };
    if !matches!(leaf, "weight" | "scales" | "biases") {
        return false;
    }
    matches!(
        proj,
        "self_attention.q_proj"
            | "self_attention.k_proj"
            | "self_attention.v_proj"
            | "cross_attention.k_proj"
            | "cross_attention.v_proj"
            | "ffn.gate_proj"
            | "ffn.up_proj"
    )
}

/// Whether `meta` is CPU-folded or ignored rather than bound directly from the shard to GPU.
fn is_host_folded_or_ignored(meta: &TensorMeta) -> bool {
    let n = meta.name.as_str();
    if n.starts_with(PAD_PREFIX) || n.starts_with("preprocessor.featurizer.") {
        return true;
    }
    if n.contains(".conv.batch_norm.") || n.contains(".conv.depthwise_conv.") {
        return true;
    }
    if n == "aux_ctc.boundary_head.sub" || n.starts_with("aux_ctc.boundary_head.enc_proj.") {
        return true;
    }
    // 1D RMSNorm / GroupNorm weights and biases are converted to F32 on CPU at load time.
    if meta.shape.len() == 1
        && (n.contains("norm") && (n.ends_with(".weight") || n.ends_with(".bias")))
    {
        return true;
    }
    false
}

struct ParsedShardHeader {
    data_base: u64,
    tensors: Vec<TensorMeta>,
}

fn parse_safetensors_header(
    path: &Path,
    shard_index: usize,
) -> Result<ParsedShardHeader, CohereWeightsError> {
    let mut file = File::open(path).map_err(|source| CohereWeightsError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let file_len = file
        .metadata()
        .map_err(|source| CohereWeightsError::Io {
            path: path.display().to_string(),
            source,
        })?
        .len();
    if file_len < 8 {
        return Err(CohereWeightsError::InvalidFile {
            path: path.display().to_string(),
            reason: format!("file too small ({file_len} bytes < 8)"),
        });
    }

    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|source| CohereWeightsError::Io {
            path: path.display().to_string(),
            source,
        })?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_HEADER_BYTES as u64 {
        return Err(CohereWeightsError::InvalidFile {
            path: path.display().to_string(),
            reason: format!("invalid safetensors header length {header_len}"),
        });
    }
    let data_base =
        8u64.checked_add(header_len)
            .ok_or_else(|| CohereWeightsError::InvalidFile {
                path: path.display().to_string(),
                reason: "header length overflow".to_owned(),
            })?;
    if data_base > file_len {
        return Err(CohereWeightsError::InvalidFile {
            path: path.display().to_string(),
            reason: format!("header end {data_base} exceeds file length {file_len}"),
        });
    }

    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes)
        .map_err(|source| CohereWeightsError::Io {
            path: path.display().to_string(),
            source,
        })?;
    let raw_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)
        .map_err(|err| CohereWeightsError::Parse {
            path: path.display().to_string(),
            reason: err.to_string(),
        })?;

    let mut tensors = Vec::with_capacity(raw_map.len());
    for (name, val) in raw_map {
        if name == "__metadata__" {
            continue;
        }
        let entry: RawHeaderEntry =
            serde_json::from_value(val).map_err(|err| CohereWeightsError::Parse {
                path: path.display().to_string(),
                reason: format!("malformed header entry '{name}': {err}"),
            })?;
        let Some(dtype) = Dtype::parse(&entry.dtype) else {
            return Err(CohereWeightsError::Parse {
                path: path.display().to_string(),
                reason: format!("unsupported dtype '{}' for tensor '{name}'", entry.dtype),
            });
        };
        let [start, end] = entry.data_offsets;
        if start > end {
            return Err(CohereWeightsError::InvalidFile {
                path: path.display().to_string(),
                reason: format!("tensor '{name}' has inverted offsets [{start}, {end}]"),
            });
        }
        let abs_start =
            data_base
                .checked_add(start)
                .ok_or_else(|| CohereWeightsError::InvalidFile {
                    path: path.display().to_string(),
                    reason: format!("tensor '{name}' offset overflow"),
                })?;
        let abs_end =
            data_base
                .checked_add(end)
                .ok_or_else(|| CohereWeightsError::InvalidFile {
                    path: path.display().to_string(),
                    reason: format!("tensor '{name}' end offset overflow"),
                })?;
        if abs_end > file_len {
            return Err(CohereWeightsError::InvalidFile {
                path: path.display().to_string(),
                reason: format!("tensor '{name}' end {abs_end} exceeds file length {file_len}"),
            });
        }
        let byte_len =
            usize::try_from(end - start).map_err(|_| CohereWeightsError::InvalidFile {
                path: path.display().to_string(),
                reason: format!("tensor '{name}' byte length overflows usize"),
            })?;
        let expected_elems = Dtype::checked_elements(&entry.shape).ok_or_else(|| {
            CohereWeightsError::InvalidFile {
                path: path.display().to_string(),
                reason: format!("tensor '{name}' shape product overflow"),
            }
        })?;
        let expected_bytes = expected_elems.checked_mul(dtype.width()).ok_or_else(|| {
            CohereWeightsError::InvalidFile {
                path: path.display().to_string(),
                reason: format!("tensor '{name}' byte size overflow"),
            }
        })?;
        if expected_bytes != byte_len {
            return Err(CohereWeightsError::InvalidFile {
                path: path.display().to_string(),
                reason: format!(
                    "tensor '{name}' byte length mismatch: shape {:?} ({dtype:?}) expects {expected_bytes}, header spans {byte_len}",
                    entry.shape
                ),
            });
        }

        tensors.push(TensorMeta {
            name,
            shard_index,
            dtype,
            shape: entry.shape,
            file_offset: abs_start,
            byte_len,
        });
    }

    Ok(ParsedShardHeader { data_base, tensors })
}

/// Inspected `cohere_asr_v2` checkpoint ready for planning or GPU upload.
#[derive(Debug)]
pub struct CohereAsrV2Weights {
    pub config: CohereAsrV2Config,
    pub generation_config: CohereAsrV2GenerationConfig,
    pub processor_config: CohereAsrV2ProcessorConfig,
    shard_paths: Vec<PathBuf>,
    shard_alignments: Vec<ShardAlignmentSummary>,
    shards: Vec<Option<MappedShard>>,
    tensors: BTreeMap<String, TensorMeta>,
    warnings: Vec<String>,
}

impl CohereAsrV2Weights {
    /// Open and inspect a checkpoint directory, retaining `MappedShard` only for
    /// 16B-aligned shards (zero double-residency for unaligned shards).
    pub fn open(dir: &Path) -> Result<Self, CohereWeightsError> {
        Self::open_inner(dir, true)
    }

    /// Header-only inspection (no `mmap` or Metal device required) for `genie plan`.
    pub fn inspect_headers(dir: &Path) -> Result<Self, CohereWeightsError> {
        Self::open_inner(dir, false)
    }

    fn open_inner(dir: &Path, map_eligible_shards: bool) -> Result<Self, CohereWeightsError> {
        let config = CohereAsrV2Config::from_dir(dir)?;
        let generation_config = CohereAsrV2GenerationConfig::from_dir_or_default(dir)?;
        let processor_config = CohereAsrV2ProcessorConfig::from_dir_or_default(dir)?;
        if processor_config.feature_extractor.feature_size != config.encoder_config.num_mel_bins {
            return Err(CohereWeightsError::Config(CohereConfigError::Invalid {
                field: "processor_config.feature_extractor.feature_size".to_owned(),
                reason: format!(
                    "feature_size ({}) must match encoder_config.num_mel_bins ({})",
                    processor_config.feature_extractor.feature_size,
                    config.encoder_config.num_mel_bins
                ),
            }));
        }
        let shard_names = discover_shards(dir)?;

        let mut shard_paths = Vec::with_capacity(shard_names.len());
        let mut shard_alignments = Vec::with_capacity(shard_names.len());
        let mut shards = Vec::with_capacity(shard_names.len());
        let mut tensors = BTreeMap::new();
        let mut warnings = Vec::new();

        for (idx, shard_rel) in shard_names.iter().enumerate() {
            let shard_path = dir.join(shard_rel);
            let parsed = parse_safetensors_header(&shard_path, idx)?;

            let mut gpu_aligned_bytes = 0u64;
            let mut gpu_unaligned_bytes = 0u64;
            for meta in &parsed.tensors {
                if !is_host_folded_or_ignored(meta) {
                    if meta
                        .file_offset
                        .is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64)
                    {
                        gpu_aligned_bytes = gpu_aligned_bytes.saturating_add(meta.byte_len as u64);
                    } else {
                        gpu_unaligned_bytes =
                            gpu_unaligned_bytes.saturating_add(meta.byte_len as u64);
                    }
                }
                tensors.insert(meta.name.clone(), meta.clone());
            }

            let is_data_base_aligned = parsed
                .data_base
                .is_multiple_of(WEIGHT_BUFFER_ALIGNMENT as u64);
            let zero_copy_eligible = is_data_base_aligned
                && (gpu_aligned_bytes > 0 || gpu_unaligned_bytes == 0)
                && gpu_aligned_bytes >= gpu_unaligned_bytes;

            let mapped = if map_eligible_shards && zero_copy_eligible {
                match MappedShard::open(&shard_path) {
                    Ok(m) => Some(m),
                    Err(err) => {
                        let msg = format!(
                            "genie: warning: cohere_asr_v2: shard {shard_rel} mmap failed ({err}); falling back to aligned F_NOCACHE upload"
                        );
                        metal::log_warn!(metal::log::LogDomain::Metal, model = MODEL_TYPE, "{msg}");
                        warnings.push(msg);
                        None
                    }
                }
            } else {
                if map_eligible_shards && !zero_copy_eligible {
                    let msg = format!(
                        "genie: warning: cohere_asr_v2: shard {shard_rel} has unaligned GPU weight offsets \
                         (data_base={}, mod16={}, aligned_bytes={}, unaligned_bytes={}); \
                         falling back to aligned F_NOCACHE upload",
                        parsed.data_base,
                        parsed.data_base % (WEIGHT_BUFFER_ALIGNMENT as u64),
                        gpu_aligned_bytes,
                        gpu_unaligned_bytes,
                    );
                    metal::log_warn!(metal::log::LogDomain::Metal, model = MODEL_TYPE, "{msg}");
                    warnings.push(msg);
                }
                None
            };

            shard_paths.push(shard_path);
            shard_alignments.push(ShardAlignmentSummary {
                shard_name: shard_rel.clone(),
                data_base: parsed.data_base,
                gpu_aligned_bytes,
                gpu_unaligned_bytes,
                zero_copy_eligible,
            });
            shards.push(mapped);
        }

        Ok(Self {
            config,
            generation_config,
            processor_config,
            shard_paths,
            shard_alignments,
            shards,
            tensors,
            warnings,
        })
    }

    /// Per-shard alignment reports.
    pub fn shard_alignments(&self) -> &[ShardAlignmentSummary] {
        &self.shard_alignments
    }

    /// Whether shard `idx` retained a zero-copy `MappedShard`.
    pub fn has_mapped_shard(&self, idx: usize) -> bool {
        self.shards.get(idx).is_some_and(Option::is_some)
    }

    /// Diagnostic warnings emitted during open.
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Look up one tensor's metadata by exact name.
    pub fn tensor(&self, name: &str) -> Result<&TensorMeta, CohereWeightsError> {
        self.tensors
            .get(name)
            .ok_or_else(|| CohereWeightsError::MissingTensor {
                name: name.to_owned(),
            })
    }

    /// Active linear [`WeightFormat`] variants present in this checkpoint.
    pub fn active_weight_formats(&self) -> Result<Vec<WeightFormat>, CohereWeightsError> {
        let mut formats = BTreeSet::new();
        // Always include Bf16 for pre-tiled boundary `enc_proj_8x` (BF16).
        formats.insert(WeightFormatKey::Bf16);
        for (name, meta) in &self.tensors {
            if !name.ends_with(".weight") || is_host_folded_or_ignored(meta) {
                continue;
            }
            if meta.shape.len() < 2 {
                continue;
            }
            match meta.dtype {
                Dtype::Bf16 => {
                    formats.insert(WeightFormatKey::Bf16);
                }
                Dtype::F32 => {
                    formats.insert(WeightFormatKey::F32);
                }
                Dtype::U32 => {
                    let prefix = name.trim_end_matches(".weight");
                    let scales_meta = self.tensor(&format!("{prefix}.scales"))?;
                    if scales_meta.shape.len() != 2 {
                        return Err(CohereWeightsError::ShapeMismatch {
                            name: scales_meta.name.clone(),
                            expected: "[out_features, groups]".to_owned(),
                            actual: scales_meta.shape.clone(),
                        });
                    }
                    let packed_words = meta.shape[1];
                    let groups = scales_meta.shape[1];
                    // Determine group_size from config or default 64.
                    let group_size = self
                        .config
                        .quantization
                        .as_ref()
                        .and_then(|q| q.for_module(prefix))
                        .map(|m| m.group_size)
                        .unwrap_or(QUANT_GROUP_64);
                    let in_features = groups.checked_mul(group_size).ok_or_else(|| {
                        CohereWeightsError::InvalidTensor {
                            name: name.clone(),
                            reason: format!(
                                "groups ({groups}) * group_size ({group_size}) overflow"
                            ),
                        }
                    })?;
                    let total_bits = packed_words.checked_mul(32).ok_or_else(|| {
                        CohereWeightsError::InvalidTensor {
                            name: name.clone(),
                            reason: format!("packed_words ({packed_words}) * 32 overflow"),
                        }
                    })?;
                    if in_features == 0 || !total_bits.is_multiple_of(in_features) {
                        return Err(CohereWeightsError::InvalidTensor {
                            name: name.clone(),
                            reason: format!(
                                "packed_words ({packed_words}) * 32 is not an exact multiple of in_features ({in_features})"
                            ),
                        });
                    }
                    let bits = u32::try_from(total_bits / in_features).map_err(|_| {
                        CohereWeightsError::InvalidTensor {
                            name: name.clone(),
                            reason: "inferred quant bits overflow u32".to_owned(),
                        }
                    })?;
                    let qb = QuantBits::from_u32(bits).ok_or_else(|| {
                        CohereWeightsError::InvalidTensor {
                            name: name.clone(),
                            reason: format!(
                                "cannot infer quant bits from packed_words={packed_words}, in_features={in_features}"
                            ),
                        }
                    })?;
                    formats.insert(WeightFormatKey::from_quant(qb));
                }
                _ => {}
            }
        }
        Ok(formats
            .into_iter()
            .map(WeightFormatKey::into_format)
            .collect())
    }

    /// Embedding weight format of tied `transf_decoder._decoder.embedding.token_embedding.weight`.
    pub fn embed_weight_format(&self) -> Result<EmbedWeightFormat, CohereWeightsError> {
        let prefix = "transf_decoder._decoder.embedding.token_embedding";
        let w = self.tensor(&format!("{prefix}.weight"))?;
        match w.dtype {
            Dtype::Bf16 => Ok(EmbedWeightFormat::Bf16),
            Dtype::F32 => Ok(EmbedWeightFormat::F32),
            Dtype::U32 => {
                if w.shape.len() != 2 {
                    return Err(CohereWeightsError::ShapeMismatch {
                        name: w.name.clone(),
                        expected: "[vocab_size, packed_words]".to_owned(),
                        actual: w.shape.clone(),
                    });
                }
                let in_features = self.config.decoder_config.hidden_size;
                let packed_words = w.shape[1];
                let total_bits = packed_words.checked_mul(32).ok_or_else(|| {
                    CohereWeightsError::InvalidTensor {
                        name: w.name.clone(),
                        reason: format!("packed_words ({packed_words}) * 32 overflow"),
                    }
                })?;
                if in_features == 0 || !total_bits.is_multiple_of(in_features) {
                    return Err(CohereWeightsError::InvalidTensor {
                        name: w.name.clone(),
                        reason: format!(
                            "embedding packed_words ({packed_words}) * 32 is not divisible by hidden_size ({in_features})"
                        ),
                    });
                }
                let bits = u32::try_from(total_bits / in_features).map_err(|_| {
                    CohereWeightsError::InvalidTensor {
                        name: w.name.clone(),
                        reason: "inferred embedding quant bits overflow u32".to_owned(),
                    }
                })?;
                let qb =
                    QuantBits::from_u32(bits).ok_or_else(|| CohereWeightsError::InvalidTensor {
                        name: w.name.clone(),
                        reason: format!(
                            "unsupported embedding quant bits {bits} (packed_words={packed_words}, hidden={in_features})"
                        ),
                    })?;
                Ok(qb.embed_format())
            }
            other => Err(CohereWeightsError::DtypeMismatch {
                name: w.name.clone(),
                expected: "BF16, F32, or U32".to_owned(),
                actual: other,
            }),
        }
    }

    /// Compute static UMA planning byte breakdown without opening Metal.
    ///
    /// Covers weights (plus the 8x pre-tiled boundary `enc_proj` and any stacked
    /// decoder sibling buffers allocated on top of zero-copy shards), per-chunk
    /// batch-scaled encoder + decoder workspace bytes, and fixed single-stream
    /// decoder scratch overhead.
    pub fn planning_bytes(&self) -> CohereAsrV2PlanningBytes {
        let mut weight_bytes = 0u64;
        for (name, meta) in &self.tensors {
            if name.starts_with(PAD_PREFIX)
                || name.starts_with("preprocessor.featurizer.")
                || name.contains(".conv.batch_norm.")
                || name == "aux_ctc.boundary_head.sub"
                || name.starts_with("aux_ctc.boundary_head.enc_proj.")
            {
                continue;
            }
            if is_host_folded_or_ignored(meta) {
                // Folded `depthwise_conv` and 1D norm tensors are promoted to FP32 on CPU
                // and uploaded as standalone F32 GPU buffers.
                let elem_count = meta
                    .shape
                    .iter()
                    .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
                    .unwrap_or(0);
                weight_bytes = weight_bytes.saturating_add(elem_count.saturating_mul(4));
                continue;
            }
            weight_bytes = weight_bytes.saturating_add(meta.byte_len as u64);
            // Tiny decoder sibling projections (`self_qkv`, `cross_kv`, `ffn_gate_up`)
            // are stacked into contiguous GPU buffers even when the underlying shard is
            // zero-copy mmap-backed; include their extra resident bytes explicitly.
            if self
                .shard_alignments
                .get(meta.shard_index)
                .is_some_and(|a| a.zero_copy_eligible)
                && is_stacked_decoder_tensor(name)
            {
                weight_bytes = weight_bytes.saturating_add(meta.byte_len as u64);
            }
        }
        // Account for the 8x pre-tiled `aux_ctc.boundary_head.enc_proj` BF16 weight
        // and F32 bias tables (`sub` is folded into the bias on CPU).
        let enc_d = self.config.encoder_config.hidden_size as u64;
        let aln_h = self.config.alignment_head_config.hidden_size as u64;
        weight_bytes = weight_bytes
            .saturating_add(
                8u64.saturating_mul(aln_h)
                    .saturating_mul(enc_d)
                    .saturating_mul(2),
            )
            .saturating_add(8u64.saturating_mul(aln_h).saturating_mul(4));

        let fe = &self.processor_config.feature_extractor;
        let max_mel_frames = ((fe.max_audio_clip_s * f64::from(fe.sampling_rate))
            / (fe.hop_length as f64))
            .ceil()
            .max(8.0) as usize;
        let max_mel_t = max_mel_frames.div_ceil(8).saturating_mul(8);
        let max_enc_t = max_mel_t / 8;

        let clamped_max_len = self
            .generation_config
            .max_length
            .min(self.config.decoder_config.max_position_embeddings);
        let per_chunk_workspace_bytes =
            encoder_workspace_bytes(&self.config, 1, max_mel_t, true, true).saturating_add(
                decoder_per_chunk_workspace_bytes(&self.config, max_enc_t, clamped_max_len),
            );
        let per_stream_decoder_bytes = decoder_fixed_overhead_bytes(&self.config);

        CohereAsrV2PlanningBytes {
            weight_bytes,
            per_chunk_workspace_bytes,
            per_stream_decoder_bytes,
        }
    }

    /// Upload all weights to Metal `device`, folding BatchNorm1d and pre-tiling `enc_proj`.
    pub fn upload(&self, device: &Device) -> Result<CohereAsrV2GpuWeights, CohereWeightsError> {
        let mut uploader = ShardUploader::new(device, self);
        let enc_cfg = &self.config.encoder_config;
        let dec_cfg = &self.config.decoder_config;
        let aln_cfg = &self.config.alignment_head_config;
        let enc_d = enc_cfg.hidden_size;
        let enc_i = enc_cfg.intermediate_size;
        let enc_hd = enc_cfg.resolved_head_dim();
        let sub_c = enc_cfg.subsampling_conv_channels;
        let dec_d = dec_cfg.hidden_size;
        let dec_i = dec_cfg.intermediate_size;
        let dec_kv = dec_cfg.num_key_value_heads * dec_cfg.head_dim;
        let dec_hd = dec_cfg.head_dim;

        // 1. Pre-encode 5-stage Conv2d + linear out
        let pre_encode = PreEncodeGpuWeights {
            conv0: uploader.load_conv2d("encoder.pre_encode.conv.0", &[sub_c, 1, 3, 3], sub_c)?,
            conv2: uploader.load_conv2d("encoder.pre_encode.conv.2", &[sub_c, 1, 3, 3], sub_c)?,
            conv3: uploader.load_conv2d(
                "encoder.pre_encode.conv.3",
                &[sub_c, sub_c, 1, 1],
                sub_c,
            )?,
            conv5: uploader.load_conv2d("encoder.pre_encode.conv.5", &[sub_c, 1, 3, 3], sub_c)?,
            conv6: uploader.load_conv2d(
                "encoder.pre_encode.conv.6",
                &[sub_c, sub_c, 1, 1],
                sub_c,
            )?,
            out: uploader.load_linear(
                "encoder.pre_encode.out",
                enc_d,
                enc_cfg.pre_encode_out_in_features(),
                true,
            )?,
        };

        // 2. Encoder FastConformer layers
        let mut encoder_layers = Vec::with_capacity(enc_cfg.num_hidden_layers);
        for l in 0..enc_cfg.num_hidden_layers {
            let p = format!("encoder.layers.{l}");
            let (folded_dw_weight, folded_dw_bias) = uploader.load_folded_dw_conv(
                &format!("{p}.conv"),
                enc_d,
                enc_cfg.conv_kernel_size,
                enc_cfg.convolution_bias,
            )?;
            let ffn1_gate_p = format!("{p}.feed_forward1.gate_proj");
            let ffn1_up_p = format!("{p}.feed_forward1.up_proj");
            let attn_q_p = format!("{p}.self_attn.linear_q");
            let attn_k_p = format!("{p}.self_attn.linear_k");
            let attn_v_p = format!("{p}.self_attn.linear_v");
            let ffn2_gate_p = format!("{p}.feed_forward2.gate_proj");
            let ffn2_up_p = format!("{p}.feed_forward2.up_proj");
            encoder_layers.push(EncoderLayerGpuWeights {
                norm_ffn1: uploader
                    .load_norm_f32(&format!("{p}.norm_feed_forward1.weight"), enc_d)?,
                ffn1_gate_up: uploader.load_stacked_linears(
                    &[(&ffn1_gate_p, enc_i), (&ffn1_up_p, enc_i)],
                    enc_d,
                    enc_cfg.mlp_bias,
                    false,
                )?,
                ffn1_down: uploader.load_linear(
                    &format!("{p}.feed_forward1.down_proj"),
                    enc_d,
                    enc_i,
                    enc_cfg.mlp_bias,
                )?,
                norm_self_att: uploader
                    .load_norm_f32(&format!("{p}.norm_self_att.weight"), enc_d)?,
                attn_qkv: uploader.load_stacked_linears(
                    &[(&attn_q_p, enc_d), (&attn_k_p, enc_d), (&attn_v_p, enc_d)],
                    enc_d,
                    enc_cfg.attention_bias,
                    false,
                )?,
                attn_q_norm: uploader
                    .load_norm_f32(&format!("{p}.self_attn.q_norm.weight"), enc_hd)?,
                attn_k_norm: uploader
                    .load_norm_f32(&format!("{p}.self_attn.k_norm.weight"), enc_hd)?,
                attn_out: uploader.load_linear(
                    &format!("{p}.self_attn.linear_out"),
                    enc_d,
                    enc_d,
                    enc_cfg.attention_output_bias,
                )?,
                norm_conv: uploader.load_norm_f32(&format!("{p}.norm_conv.weight"), enc_d)?,
                conv_pw1: uploader.load_linear(
                    &format!("{p}.conv.pointwise_conv1"),
                    2 * enc_d,
                    enc_d,
                    enc_cfg.convolution_bias,
                )?,
                conv_folded_dw_weight: folded_dw_weight,
                conv_folded_dw_bias: folded_dw_bias,
                conv_pw2: uploader.load_linear(
                    &format!("{p}.conv.pointwise_conv2"),
                    enc_d,
                    enc_d,
                    enc_cfg.convolution_bias,
                )?,
                norm_ffn2: uploader
                    .load_norm_f32(&format!("{p}.norm_feed_forward2.weight"), enc_d)?,
                ffn2_gate_up: uploader.load_stacked_linears(
                    &[(&ffn2_gate_p, enc_i), (&ffn2_up_p, enc_i)],
                    enc_d,
                    enc_cfg.mlp_bias,
                    false,
                )?,
                ffn2_down: uploader.load_linear(
                    &format!("{p}.feed_forward2.down_proj"),
                    enc_d,
                    enc_i,
                    enc_cfg.mlp_bias,
                )?,
            });
        }
        let encoder_final_norm = uploader.load_norm_f32("encoder.final_norm.weight", enc_d)?;

        // 3. Decoder weights
        let dec_prefix = "transf_decoder._decoder";
        let token_embedding = uploader.load_linear(
            &format!("{dec_prefix}.embedding.token_embedding"),
            self.config.vocab_size,
            dec_d,
            false,
        )?;
        let encoder_bridge =
            uploader.load_linear(&format!("{dec_prefix}.encoder_bridge"), dec_d, enc_d, false)?;
        let mut decoder_layers = Vec::with_capacity(dec_cfg.num_hidden_layers);
        for l in 0..dec_cfg.num_hidden_layers {
            let p = format!("{dec_prefix}.layers.{l}");
            let self_q_p = format!("{p}.self_attention.q_proj");
            let self_k_p = format!("{p}.self_attention.k_proj");
            let self_v_p = format!("{p}.self_attention.v_proj");
            let cross_k_p = format!("{p}.cross_attention.k_proj");
            let cross_v_p = format!("{p}.cross_attention.v_proj");
            let ffn_gate_p = format!("{p}.ffn.gate_proj");
            let ffn_up_p = format!("{p}.ffn.up_proj");
            decoder_layers.push(DecoderLayerGpuWeights {
                self_norm: uploader.load_norm_f32(&format!("{p}.self_norm.weight"), dec_d)?,
                self_qkv: uploader.load_stacked_linears(
                    &[(&self_q_p, dec_d), (&self_k_p, dec_kv), (&self_v_p, dec_kv)],
                    dec_d,
                    dec_cfg.attention_bias,
                    true,
                )?,
                self_o: uploader.load_linear(
                    &format!("{p}.self_attention.o_proj"),
                    dec_d,
                    dec_d,
                    dec_cfg.attention_bias,
                )?,
                self_q_norm: uploader
                    .load_norm_f32(&format!("{p}.self_attention.q_norm.weight"), dec_hd)?,
                self_k_norm: uploader
                    .load_norm_f32(&format!("{p}.self_attention.k_norm.weight"), dec_hd)?,
                cross_norm: uploader.load_norm_f32(&format!("{p}.cross_norm.weight"), dec_d)?,
                cross_q: uploader.load_linear(
                    &format!("{p}.cross_attention.q_proj"),
                    dec_d,
                    dec_d,
                    dec_cfg.attention_bias,
                )?,
                cross_kv: uploader.load_stacked_linears(
                    &[(&cross_k_p, dec_d), (&cross_v_p, dec_d)],
                    dec_d,
                    dec_cfg.attention_bias,
                    true,
                )?,
                cross_o: uploader.load_linear(
                    &format!("{p}.cross_attention.o_proj"),
                    dec_d,
                    dec_d,
                    dec_cfg.attention_bias,
                )?,
                cross_q_norm: uploader
                    .load_norm_f32(&format!("{p}.cross_attention.q_norm.weight"), dec_hd)?,
                cross_k_norm: uploader
                    .load_norm_f32(&format!("{p}.cross_attention.k_norm.weight"), dec_hd)?,
                ffn_norm: uploader.load_norm_f32(&format!("{p}.ffn_norm.weight"), dec_d)?,
                ffn_gate_up: uploader.load_stacked_linears(
                    &[(&ffn_gate_p, dec_i), (&ffn_up_p, dec_i)],
                    dec_d,
                    dec_cfg.mlp_bias,
                    true,
                )?,
                ffn_down: uploader.load_linear(
                    &format!("{p}.ffn.down_proj"),
                    dec_d,
                    dec_i,
                    dec_cfg.mlp_bias,
                )?,
            });
        }
        let decoder_final_norm =
            uploader.load_norm_f32(&format!("{dec_prefix}.final_norm.weight"), dec_d)?;

        // 4. Dual alignment heads (`aux_ctc`)
        let ctc_head = uploader.load_linear(
            &format!("aux_ctc.heads.{}.net.1", aln_cfg.word_timestamp_layer),
            aln_cfg.vocab_size,
            enc_d,
            true,
        )?;
        let aln_h = aln_cfg.hidden_size;
        let aln_k = aln_cfg.kernel_size;
        let enc_proj_8x = uploader.load_tiled_enc_proj_8x(aln_h, enc_d)?;
        let mel_proj = uploader.load_conv1d_dense(
            "aux_ctc.boundary_head.mel_proj",
            aln_h,
            enc_cfg.num_mel_bins,
            aln_k,
        )?;
        let mut boundary_blocks = Vec::with_capacity(aln_cfg.word_boundary_dilations.len());
        for (b, &dilation) in aln_cfg.word_boundary_dilations.iter().enumerate() {
            let bp = format!("aux_ctc.boundary_head.blocks.{b}");
            boundary_blocks.push(BoundaryBlockGpuWeights {
                dilation,
                norm_weight: uploader.load_norm_f32(&format!("{bp}.norm.weight"), aln_h)?,
                norm_bias: uploader.load_norm_f32(&format!("{bp}.norm.bias"), aln_h)?,
                conv: uploader.load_conv1d_dense(&format!("{bp}.conv"), aln_h, aln_h, aln_k)?,
                pw: uploader.load_linear(&format!("{bp}.pw"), aln_h, aln_h, true)?,
            });
        }
        let boundary_out = uploader.load_linear("aux_ctc.boundary_head.out", 2, aln_h, true)?;

        Ok(CohereAsrV2GpuWeights {
            pre_encode,
            encoder_layers,
            encoder_final_norm,
            token_embedding,
            encoder_bridge,
            decoder_layers,
            decoder_final_norm,
            ctc_head,
            boundary_head: BoundaryHeadGpuWeights {
                enc_proj_8x,
                mel_proj,
                blocks: boundary_blocks,
                out: boundary_out,
            },
            upload_warnings: uploader.warnings,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum WeightFormatKey {
    Bf16,
    F32,
    Q4G64,
    Q5G64,
    Q6G64,
    Q8G64,
}

impl WeightFormatKey {
    const fn from_quant(qb: QuantBits) -> Self {
        match qb {
            QuantBits::Q4 => Self::Q4G64,
            QuantBits::Q5 => Self::Q5G64,
            QuantBits::Q6 => Self::Q6G64,
            QuantBits::Q8 => Self::Q8G64,
        }
    }

    const fn into_format(self) -> WeightFormat {
        match self {
            Self::Bf16 => WeightFormat::Bf16,
            Self::F32 => WeightFormat::F32,
            Self::Q4G64 => WeightFormat::Q4G64,
            Self::Q5G64 => WeightFormat::Q5G64,
            Self::Q6G64 => WeightFormat::Q6G64,
            Self::Q8G64 => WeightFormat::Q8G64,
        }
    }
}

// ---------------------------------------------------------------------------
// GPU weight containers
// ---------------------------------------------------------------------------

/// Backing storage of one linear weight matrix (or row-major tied embedding).
pub enum GpuLinearStorage {
    Bf16(Buffer),
    F32(Buffer),
    AffineG64 {
        bits: QuantBits,
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
    },
}

/// Linear projection weight + optional 1D additive `.bias` (distinct from 2D `.biases`).
pub struct CohereLinear {
    pub out_features: usize,
    pub in_features: usize,
    pub weight: GpuLinearStorage,
    pub bias: Option<(Buffer, ParamDtype)>,
}

impl CohereLinear {
    /// Borrow as [`LinearWeight`] for `metal::nn::encode_linear`.
    pub fn as_linear_weight(&self) -> LinearWeight<'_> {
        match &self.weight {
            GpuLinearStorage::Bf16(weight) => LinearWeight::Bf16 { weight },
            GpuLinearStorage::F32(weight) => LinearWeight::F32 { weight },
            GpuLinearStorage::AffineG64 {
                bits: QuantBits::Q4,
                packed,
                scales,
                biases,
            } => LinearWeight::Q4G64 {
                packed,
                scales,
                biases,
            },
            GpuLinearStorage::AffineG64 {
                bits: QuantBits::Q5,
                packed,
                scales,
                biases,
            } => LinearWeight::Q5G64 {
                packed,
                scales,
                biases,
            },
            GpuLinearStorage::AffineG64 {
                bits: QuantBits::Q6,
                packed,
                scales,
                biases,
            } => LinearWeight::Q6G64 {
                packed,
                scales,
                biases,
            },
            GpuLinearStorage::AffineG64 {
                bits: QuantBits::Q8,
                packed,
                scales,
                biases,
            } => LinearWeight::Q8G64 {
                packed,
                scales,
                biases,
            },
        }
    }

    /// Borrow as [`EmbedWeight`] for `metal::nn::encode_embed_gather` (row-major tied table).
    pub fn as_embed_weight(&self) -> EmbedWeight<'_> {
        match &self.weight {
            GpuLinearStorage::Bf16(table) => EmbedWeight::Bf16 { table },
            GpuLinearStorage::F32(table) => EmbedWeight::F32 { table },
            GpuLinearStorage::AffineG64 {
                bits: QuantBits::Q4,
                packed,
                scales,
                biases,
            } => EmbedWeight::Q4G64 {
                packed,
                scales,
                biases,
            },
            GpuLinearStorage::AffineG64 {
                bits: QuantBits::Q5,
                packed,
                scales,
                biases,
            } => EmbedWeight::Q5G64 {
                packed,
                scales,
                biases,
            },
            GpuLinearStorage::AffineG64 {
                bits: QuantBits::Q6,
                packed,
                scales,
                biases,
            } => EmbedWeight::Q6G64 {
                packed,
                scales,
                biases,
            },
            GpuLinearStorage::AffineG64 {
                bits: QuantBits::Q8,
                packed,
                scales,
                biases,
            } => EmbedWeight::Q8G64 {
                packed,
                scales,
                biases,
            },
        }
    }

    /// Borrow optional 1D additive bias buffer and dtype.
    pub fn bias_parts(&self) -> (Option<&Buffer>, ParamDtype) {
        match &self.bias {
            Some((buf, dt)) => (Some(buf), *dt),
            None => (None, ParamDtype::F32),
        }
    }
}

/// Either one load-time concatenated projection (`[sum(out_dims), in_features]`)
/// with sibling additive biases, or separate fallback projections when siblings
/// use mixed storage formats (e.g., a custom mixed-precision checkpoint).
pub enum StackedCohereLinear {
    Stacked {
        linear: CohereLinear,
        /// Per-sibling optional 1D additive bias (for `swiglu_bias`).
        sibling_biases: Vec<Option<(Buffer, ParamDtype)>>,
        /// Concatenated 1D F32 bias across all siblings when at least one sibling
        /// has an additive bias (for `qkv_split_qk_rmsnorm_rope_f32`).
        combined_bias_f32: Option<Buffer>,
    },
    Separate(Vec<CohereLinear>),
}

/// GPU weight + bias pair for Conv2d or dense Conv1d.
pub struct ConvParamGpu {
    pub weight: Buffer,
    pub weight_dtype: ParamDtype,
    pub bias: Buffer,
    pub bias_dtype: ParamDtype,
}

pub struct PreEncodeGpuWeights {
    pub conv0: ConvParamGpu,
    pub conv2: ConvParamGpu,
    pub conv3: ConvParamGpu,
    pub conv5: ConvParamGpu,
    pub conv6: ConvParamGpu,
    pub out: CohereLinear,
}

pub struct EncoderLayerGpuWeights {
    pub norm_ffn1: Buffer,
    pub ffn1_gate_up: StackedCohereLinear,
    pub ffn1_down: CohereLinear,
    pub norm_self_att: Buffer,
    pub attn_qkv: StackedCohereLinear,
    pub attn_q_norm: Buffer,
    pub attn_k_norm: Buffer,
    pub attn_out: CohereLinear,
    pub norm_conv: Buffer,
    pub conv_pw1: CohereLinear,
    pub conv_folded_dw_weight: Buffer,
    pub conv_folded_dw_bias: Buffer,
    pub conv_pw2: CohereLinear,
    pub norm_ffn2: Buffer,
    pub ffn2_gate_up: StackedCohereLinear,
    pub ffn2_down: CohereLinear,
}

pub struct DecoderLayerGpuWeights {
    pub self_norm: Buffer,
    pub self_qkv: StackedCohereLinear,
    pub self_o: CohereLinear,
    pub self_q_norm: Buffer,
    pub self_k_norm: Buffer,
    pub cross_norm: Buffer,
    pub cross_q: CohereLinear,
    pub cross_kv: StackedCohereLinear,
    pub cross_o: CohereLinear,
    pub cross_q_norm: Buffer,
    pub cross_k_norm: Buffer,
    pub ffn_norm: Buffer,
    pub ffn_gate_up: StackedCohereLinear,
    pub ffn_down: CohereLinear,
}

pub struct BoundaryBlockGpuWeights {
    pub dilation: usize,
    pub norm_weight: Buffer,
    pub norm_bias: Buffer,
    pub conv: ConvParamGpu,
    pub pw: CohereLinear,
}

pub struct BoundaryHeadGpuWeights {
    /// Pre-tiled `8x` `enc_proj` (`[8 * hidden_size, enc_hidden]`, BF16) with
    /// folded `enc_proj.bias[c] + sub[s, c]` (`[8 * hidden_size]`, F32).
    pub enc_proj_8x: CohereLinear,
    pub mel_proj: ConvParamGpu,
    pub blocks: Vec<BoundaryBlockGpuWeights>,
    pub out: CohereLinear,
}

/// Complete uploaded Metal weights for `CohereAsrV2Model`.
pub struct CohereAsrV2GpuWeights {
    pub pre_encode: PreEncodeGpuWeights,
    pub encoder_layers: Vec<EncoderLayerGpuWeights>,
    pub encoder_final_norm: Buffer,
    pub token_embedding: CohereLinear,
    pub encoder_bridge: CohereLinear,
    pub decoder_layers: Vec<DecoderLayerGpuWeights>,
    pub decoder_final_norm: Buffer,
    pub ctc_head: CohereLinear,
    pub boundary_head: BoundaryHeadGpuWeights,
    pub upload_warnings: Vec<String>,
}

// ---------------------------------------------------------------------------
// Internal shard uploader & FP64 BatchNorm / G128 helpers
// ---------------------------------------------------------------------------

struct ShardUploader<'a> {
    device: &'a Device,
    weights: &'a CohereAsrV2Weights,
    shard_buffers: Vec<Option<Buffer>>,
    nocache_files: Vec<Option<File>>,
    scratch: Vec<u8>,
    warnings: Vec<String>,
}

impl<'a> ShardUploader<'a> {
    fn new(device: &'a Device, weights: &'a CohereAsrV2Weights) -> Self {
        let shard_count = weights.shard_paths.len();
        let mut shard_buffers = Vec::with_capacity(shard_count);
        let mut nocache_files = Vec::with_capacity(shard_count);
        let mut warnings = weights.warnings.clone();

        for idx in 0..shard_count {
            let shard_name = weights
                .shard_alignments
                .get(idx)
                .map(|a| a.shard_name.as_str())
                .unwrap_or("<shard>");
            let eligible = weights
                .shard_alignments
                .get(idx)
                .is_some_and(|a| a.zero_copy_eligible);

            let buf = if eligible {
                if let Some(Some(mapped)) = weights.shards.get(idx) {
                    let aligned_len = mapped.aligned_mapping_len();
                    let mapping = mapped.mapping_clone();
                    match (aligned_len > 0)
                        .then(|| NonNull::new(mapping.as_ptr() as *mut c_void))
                        .flatten()
                    {
                        Some(ptr) => {
                            let slot = Mutex::new(Some(mapping));
                            match device.buffer_zero_copy_readonly(ptr, aligned_len, move |_, _| {
                                if let Ok(mut guard) = slot.lock() {
                                    *guard = None;
                                }
                            }) {
                                Ok(b) => Some(b),
                                Err(err) => {
                                    let msg = format!(
                                        "genie: warning: cohere_asr_v2: shard {shard_name} zero-copy mmap failed ({err}); falling back to F_NOCACHE pread"
                                    );
                                    metal::log_warn!(
                                        metal::log::LogDomain::Metal,
                                        model = MODEL_TYPE,
                                        "{msg}"
                                    );
                                    warnings.push(msg);
                                    None
                                }
                            }
                        }
                        None => None,
                    }
                } else {
                    None
                }
            } else {
                None
            };

            let nocache = if buf.is_none() {
                weights.shard_paths.get(idx).and_then(|path| {
                    open_nocache_readonly(path)
                        .ok()
                        .or_else(|| File::open(path).ok())
                })
            } else {
                None
            };
            shard_buffers.push(buf);
            nocache_files.push(nocache);
        }

        Self {
            device,
            weights,
            shard_buffers,
            nocache_files,
            scratch: Vec::new(),
            warnings,
        }
    }

    fn read_raw_bytes(&mut self, meta: &TensorMeta) -> Result<&[u8], CohereWeightsError> {
        let off = meta.file_offset as usize;
        let len = meta.byte_len;
        if let Some(Some(mapped)) = self.weights.shards.get(meta.shard_index) {
            return mapped.as_slice().get(off..off + len).ok_or_else(|| {
                CohereWeightsError::InvalidTensor {
                    name: meta.name.clone(),
                    reason: format!("byte slice [{off}..{}] out of shard bounds", off + len),
                }
            });
        }
        if self.scratch.len() < len {
            self.scratch.resize(len, 0);
        }
        if let Some(Some(file)) = self.nocache_files.get(meta.shard_index) {
            file.read_exact_at(&mut self.scratch[..len], meta.file_offset)
                .map_err(|source| CohereWeightsError::Io {
                    path: self.weights.shard_paths[meta.shard_index]
                        .display()
                        .to_string(),
                    source,
                })?;
            return Ok(&self.scratch[..len]);
        }
        let path = &self.weights.shard_paths[meta.shard_index];
        let mut file = File::open(path).map_err(|source| CohereWeightsError::Io {
            path: path.display().to_string(),
            source,
        })?;
        file.seek(SeekFrom::Start(meta.file_offset))
            .map_err(|source| CohereWeightsError::Io {
                path: path.display().to_string(),
                source,
            })?;
        file.read_exact(&mut self.scratch[..len])
            .map_err(|source| CohereWeightsError::Io {
                path: path.display().to_string(),
                source,
            })?;
        Ok(&self.scratch[..len])
    }

    fn upload_gpu_tensor(
        &mut self,
        meta: &TensorMeta,
        required_align: usize,
    ) -> Result<Buffer, CohereWeightsError> {
        if let Some(Some(shard_buf)) = self.shard_buffers.get(meta.shard_index) {
            if meta.file_offset.is_multiple_of(required_align as u64) {
                return Ok(shard_buf.byte_slice(meta.file_offset as usize, meta.byte_len)?);
            }
        }
        let device = self.device;
        let bytes = self.read_raw_bytes(meta)?;
        Ok(device.buffer_from_bytes(bytes)?)
    }

    fn read_f32_vec(&mut self, meta: &TensorMeta) -> Result<Vec<f32>, CohereWeightsError> {
        let dtype = meta.dtype;
        let name = meta.name.clone();
        let bytes = self.read_raw_bytes(meta)?;
        match dtype {
            Dtype::Bf16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
                .collect()),
            Dtype::F16 => Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| f16_to_f32(u16::from_le_bytes(c)))
                .collect()),
            Dtype::F32 => Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect()),
            other => Err(CohereWeightsError::DtypeMismatch {
                name,
                expected: "BF16, F16, or F32".to_owned(),
                actual: other,
            }),
        }
    }

    fn load_norm_f32(
        &mut self,
        name: &str,
        expected_len: usize,
    ) -> Result<Buffer, CohereWeightsError> {
        let meta = self.weights.tensor(name)?.clone();
        if meta.shape != [expected_len] {
            return Err(CohereWeightsError::ShapeMismatch {
                name: name.to_owned(),
                expected: format!("[{expected_len}]"),
                actual: meta.shape,
            });
        }
        let vals = self.read_f32_vec(&meta)?;
        upload_f32_slice(self.device, &vals)
    }

    fn load_conv2d(
        &mut self,
        prefix: &str,
        expected_weight_shape: &[usize],
        out_channels: usize,
    ) -> Result<ConvParamGpu, CohereWeightsError> {
        let w_meta = self.weights.tensor(&format!("{prefix}.weight"))?.clone();
        if w_meta.shape != expected_weight_shape {
            return Err(CohereWeightsError::ShapeMismatch {
                name: w_meta.name,
                expected: format!("{expected_weight_shape:?}"),
                actual: w_meta.shape,
            });
        }
        let weight_dtype = dtype_to_param_dtype(&w_meta)?;
        let weight = self.upload_gpu_tensor(&w_meta, WEIGHT_BUFFER_ALIGNMENT)?;

        let b_meta = self.weights.tensor(&format!("{prefix}.bias"))?.clone();
        if b_meta.shape != [out_channels] {
            return Err(CohereWeightsError::ShapeMismatch {
                name: b_meta.name,
                expected: format!("[{out_channels}]"),
                actual: b_meta.shape,
            });
        }
        let bias_dtype = dtype_to_param_dtype(&b_meta)?;
        let bias = self.upload_gpu_tensor(&b_meta, WEIGHT_BUFFER_ALIGNMENT)?;

        Ok(ConvParamGpu {
            weight,
            weight_dtype,
            bias,
            bias_dtype,
        })
    }

    fn load_conv1d_dense(
        &mut self,
        prefix: &str,
        out_channels: usize,
        in_channels: usize,
        kernel_size: usize,
    ) -> Result<ConvParamGpu, CohereWeightsError> {
        self.load_conv2d(
            prefix,
            &[out_channels, in_channels, kernel_size],
            out_channels,
        )
    }

    fn load_linear(
        &mut self,
        prefix: &str,
        out_features: usize,
        in_features: usize,
        require_bias: bool,
    ) -> Result<CohereLinear, CohereWeightsError> {
        let w_name = format!("{prefix}.weight");
        let w_meta = self.weights.tensor(&w_name)?.clone();
        let scales_name = format!("{prefix}.scales");
        let biases_name = format!("{prefix}.biases");

        let storage = match w_meta.dtype {
            Dtype::Bf16 | Dtype::F32 => {
                let shape_ok = w_meta.shape == [out_features, in_features]
                    || w_meta.shape == [out_features, in_features, 1]
                    || w_meta.shape == [out_features, in_features, 1, 1];
                if !shape_ok {
                    return Err(CohereWeightsError::ShapeMismatch {
                        name: w_name,
                        expected: format!("[{out_features}, {in_features}] (or trailing 1s)"),
                        actual: w_meta.shape,
                    });
                }
                if self.weights.tensors.contains_key(&scales_name)
                    || self.weights.tensors.contains_key(&biases_name)
                {
                    return Err(CohereWeightsError::InvalidTensor {
                        name: w_name,
                        reason: "dense BF16/F32 weight must not coexist with .scales/.biases"
                            .to_owned(),
                    });
                }
                let buf = self.upload_gpu_tensor(&w_meta, WEIGHT_BUFFER_ALIGNMENT)?;
                match w_meta.dtype {
                    Dtype::Bf16 => GpuLinearStorage::Bf16(buf),
                    Dtype::F32 => GpuLinearStorage::F32(buf),
                    _ => unreachable!(),
                }
            }
            Dtype::U32 => {
                if w_meta.shape.len() != 2 || w_meta.shape[0] != out_features {
                    return Err(CohereWeightsError::ShapeMismatch {
                        name: w_name,
                        expected: format!("[{out_features}, packed_words]"),
                        actual: w_meta.shape,
                    });
                }
                if !in_features.is_multiple_of(QUANT_GROUP_64) {
                    return Err(CohereWeightsError::InvalidTensor {
                        name: w_name,
                        reason: format!(
                            "quantized in_features ({in_features}) must be a multiple of {QUANT_GROUP_64}"
                        ),
                    });
                }
                let packed_words = w_meta.shape[1];
                if !(packed_words * 32).is_multiple_of(in_features) {
                    return Err(CohereWeightsError::InvalidTensor {
                        name: w_name,
                        reason: format!(
                            "packed_words ({packed_words}) * 32 is not divisible by in_features ({in_features})"
                        ),
                    });
                }
                let bits_u32 = ((packed_words * 32) / in_features) as u32;
                let bits = QuantBits::from_u32(bits_u32).ok_or_else(|| {
                    CohereWeightsError::InvalidTensor {
                        name: w_name.clone(),
                        reason: format!("unsupported inferred quant bits {bits_u32}"),
                    }
                })?;

                let s_meta = self.weights.tensor(&scales_name)?.clone();
                let z_meta = self.weights.tensor(&biases_name)?.clone();
                if s_meta.shape != z_meta.shape
                    || s_meta.shape.len() != 2
                    || s_meta.shape[0] != out_features
                {
                    return Err(CohereWeightsError::ShapeMismatch {
                        name: scales_name,
                        expected: format!("[{out_features}, in_features / group_size]"),
                        actual: s_meta.shape,
                    });
                }
                let groups = s_meta.shape[1];
                let group_size = if groups == in_features / QUANT_GROUP_64 {
                    QUANT_GROUP_64
                } else if in_features.is_multiple_of(QUANT_GROUP_128)
                    && groups == in_features / QUANT_GROUP_128
                {
                    QUANT_GROUP_128
                } else {
                    return Err(CohereWeightsError::ShapeMismatch {
                        name: scales_name,
                        expected: format!(
                            "[{out_features}, {}] (g64) or [{out_features}, {}] (g128)",
                            in_features / QUANT_GROUP_64,
                            in_features / QUANT_GROUP_128
                        ),
                        actual: s_meta.shape,
                    });
                };

                if let Some(qcfg) = &self.weights.config.quantization {
                    if let Some(None) = qcfg.overrides.get(prefix) {
                        return Err(CohereWeightsError::InvalidTensor {
                            name: w_name,
                            reason: format!(
                                "config marks '{prefix}' as unquantized (false), but safetensors contains U32 quantized weights"
                            ),
                        });
                    }
                    if let Some(spec) = qcfg.for_module(prefix) {
                        if spec.bits != bits.bits() || spec.group_size != group_size {
                            return Err(CohereWeightsError::InvalidTensor {
                                name: w_name,
                                reason: format!(
                                    "config quantization mismatch for '{prefix}': config says {}-bit g{}, safetensors has {}-bit g{group_size}",
                                    spec.bits, spec.group_size, bits.bits()
                                ),
                            });
                        }
                    }
                }

                let packed = self.upload_gpu_tensor(&w_meta, WEIGHT_BUFFER_ALIGNMENT)?;
                let (scales, biases) = if group_size == QUANT_GROUP_64 {
                    let scales = self.upload_quant_meta_bf16(&s_meta)?;
                    let biases = self.upload_quant_meta_bf16(&z_meta)?;
                    (scales, biases)
                } else {
                    let scales =
                        self.upload_quant_meta_g128_to_g64_bf16(&s_meta, out_features, groups)?;
                    let biases =
                        self.upload_quant_meta_g128_to_g64_bf16(&z_meta, out_features, groups)?;
                    (scales, biases)
                };

                GpuLinearStorage::AffineG64 {
                    bits,
                    packed,
                    scales,
                    biases,
                }
            }
            other => {
                return Err(CohereWeightsError::DtypeMismatch {
                    name: w_name,
                    expected: "BF16, F32, or U32".to_owned(),
                    actual: other,
                });
            }
        };

        // Independently look up optional 1D additive `.bias` (coexists with 2D `.biases`!).
        let bias_name = format!("{prefix}.bias");
        let bias = if let Some(b_meta) = self.weights.tensors.get(&bias_name).cloned() {
            if b_meta.shape != [out_features] {
                return Err(CohereWeightsError::ShapeMismatch {
                    name: bias_name,
                    expected: format!("[{out_features}]"),
                    actual: b_meta.shape,
                });
            }
            let dt = dtype_to_param_dtype(&b_meta)?;
            let buf = self.upload_gpu_tensor(&b_meta, WEIGHT_BUFFER_ALIGNMENT)?;
            Some((buf, dt))
        } else if require_bias {
            return Err(CohereWeightsError::MissingTensor { name: bias_name });
        } else {
            None
        };

        Ok(CohereLinear {
            out_features,
            in_features,
            weight: storage,
            bias,
        })
    }

    /// Load sibling projections sharing the same input width as a single contiguous
    /// concatenated GPU weight matrix (`[sum(out_features), in_features]`) when all
    /// siblings share the exact same storage format (`Bf16`, `F32`, or identical
    /// `AffineG64` bit width) AND either the backing shard is not zero-copy `mmap`
    /// (avoiding double-residency of large encoder weights) or `allow_copy_on_zero_copy`
    /// is explicitly `true` (tiny decoder projections).
    fn load_stacked_linears(
        &mut self,
        specs: &[(&str, usize)],
        in_features: usize,
        require_bias: bool,
        allow_copy_on_zero_copy: bool,
    ) -> Result<StackedCohereLinear, CohereWeightsError> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum WeightKind {
            Bf16,
            F32,
            Affine(QuantBits),
        }

        // Inspect all siblings first to validate shapes and check if storage kinds match.
        let mut kinds = Vec::with_capacity(specs.len());
        let mut metas = Vec::with_capacity(specs.len());
        for &(prefix, out_features) in specs {
            let w_name = format!("{prefix}.weight");
            let w_meta = self.weights.tensor(&w_name)?.clone();
            let kind = match w_meta.dtype {
                Dtype::Bf16 => WeightKind::Bf16,
                Dtype::F32 => WeightKind::F32,
                Dtype::U32 => {
                    if w_meta.shape.len() != 2 || w_meta.shape[0] != out_features {
                        return Err(CohereWeightsError::ShapeMismatch {
                            name: w_name,
                            expected: format!("[{out_features}, packed_words]"),
                            actual: w_meta.shape,
                        });
                    }
                    let packed_words = w_meta.shape[1];
                    if in_features == 0 || !(packed_words * 32).is_multiple_of(in_features) {
                        return Err(CohereWeightsError::InvalidTensor {
                            name: w_name,
                            reason: format!(
                                "packed_words ({packed_words}) * 32 is not divisible by in_features ({in_features})"
                            ),
                        });
                    }
                    let bits_u32 = ((packed_words * 32) / in_features) as u32;
                    let bits = QuantBits::from_u32(bits_u32).ok_or_else(|| {
                        CohereWeightsError::InvalidTensor {
                            name: w_name.clone(),
                            reason: format!("unsupported inferred quant bits {bits_u32}"),
                        }
                    })?;
                    WeightKind::Affine(bits)
                }
                other => {
                    return Err(CohereWeightsError::DtypeMismatch {
                        name: w_name,
                        expected: "BF16, F32, or U32".to_owned(),
                        actual: other,
                    });
                }
            };
            kinds.push(kind);
            metas.push(w_meta);
        }

        let all_match = !kinds.is_empty() && kinds.iter().all(|&k| k == kinds[0]);
        let any_zero_copy_shard = metas.iter().any(|m| {
            self.shard_buffers
                .get(m.shard_index)
                .is_some_and(Option::is_some)
        });
        if !all_match || (any_zero_copy_shard && !allow_copy_on_zero_copy) {
            let mut separate = Vec::with_capacity(specs.len());
            for &(prefix, out_features) in specs {
                separate.push(self.load_linear(prefix, out_features, in_features, require_bias)?);
            }
            return Ok(StackedCohereLinear::Separate(separate));
        }

        let total_out: usize = specs.iter().map(|&(_, out)| out).sum();
        let storage = match kinds[0] {
            WeightKind::Bf16 | WeightKind::F32 => {
                let total_bytes: usize = metas.iter().map(|m| m.byte_len).sum();
                let mut combined = self.device.buffer(total_bytes)?;
                let mut offset = 0usize;
                for (&(prefix, out_features), w_meta) in specs.iter().zip(&metas) {
                    let shape_ok = w_meta.shape == [out_features, in_features]
                        || w_meta.shape == [out_features, in_features, 1]
                        || w_meta.shape == [out_features, in_features, 1, 1];
                    if !shape_ok {
                        return Err(CohereWeightsError::ShapeMismatch {
                            name: w_meta.name.clone(),
                            expected: format!("[{out_features}, {in_features}] (or trailing 1s)"),
                            actual: w_meta.shape.clone(),
                        });
                    }
                    let scales_name = format!("{prefix}.scales");
                    let biases_name = format!("{prefix}.biases");
                    if self.weights.tensors.contains_key(&scales_name)
                        || self.weights.tensors.contains_key(&biases_name)
                    {
                        return Err(CohereWeightsError::InvalidTensor {
                            name: w_meta.name.clone(),
                            reason: "dense BF16/F32 weight must not coexist with .scales/.biases"
                                .to_owned(),
                        });
                    }
                    let bytes = self.read_raw_bytes(w_meta)?;
                    combined.write_range(offset, bytes)?;
                    offset += w_meta.byte_len;
                }
                match kinds[0] {
                    WeightKind::Bf16 => GpuLinearStorage::Bf16(combined),
                    WeightKind::F32 => GpuLinearStorage::F32(combined),
                    _ => unreachable!(),
                }
            }
            WeightKind::Affine(bits) => {
                if !in_features.is_multiple_of(QUANT_GROUP_64) {
                    return Err(CohereWeightsError::InvalidTensor {
                        name: metas[0].name.clone(),
                        reason: format!(
                            "quantized in_features ({in_features}) must be a multiple of {QUANT_GROUP_64}"
                        ),
                    });
                }
                let groups_g64 = in_features / QUANT_GROUP_64;
                let total_packed_bytes: usize = metas.iter().map(|m| m.byte_len).sum();
                let total_meta_bytes = total_out * groups_g64 * 2;
                let mut packed_buf = self.device.buffer(total_packed_bytes)?;
                let mut scales_buf = self.device.buffer(total_meta_bytes)?;
                let mut biases_buf = self.device.buffer(total_meta_bytes)?;

                let mut packed_off = 0usize;
                let mut meta_off = 0usize;
                for (&(prefix, out_features), w_meta) in specs.iter().zip(&metas) {
                    let scales_name = format!("{prefix}.scales");
                    let biases_name = format!("{prefix}.biases");
                    let s_meta = self.weights.tensor(&scales_name)?.clone();
                    let z_meta = self.weights.tensor(&biases_name)?.clone();
                    if s_meta.shape != z_meta.shape
                        || s_meta.shape.len() != 2
                        || s_meta.shape[0] != out_features
                    {
                        return Err(CohereWeightsError::ShapeMismatch {
                            name: scales_name,
                            expected: format!("[{out_features}, in_features / group_size]"),
                            actual: s_meta.shape,
                        });
                    }
                    let groups = s_meta.shape[1];
                    let group_size = if groups == groups_g64 {
                        QUANT_GROUP_64
                    } else if in_features.is_multiple_of(QUANT_GROUP_128)
                        && groups == in_features / QUANT_GROUP_128
                    {
                        QUANT_GROUP_128
                    } else {
                        return Err(CohereWeightsError::ShapeMismatch {
                            name: scales_name,
                            expected: format!(
                                "[{out_features}, {groups_g64}] (g64) or [{out_features}, {}] (g128)",
                                in_features / QUANT_GROUP_128
                            ),
                            actual: s_meta.shape,
                        });
                    };

                    if let Some(qcfg) = &self.weights.config.quantization {
                        if let Some(None) = qcfg.overrides.get(prefix) {
                            return Err(CohereWeightsError::InvalidTensor {
                                name: w_meta.name.clone(),
                                reason: format!(
                                    "config marks '{prefix}' as unquantized (false), but safetensors contains U32 quantized weights"
                                ),
                            });
                        }
                        if let Some(spec) = qcfg.for_module(prefix) {
                            if spec.bits != bits.bits() || spec.group_size != group_size {
                                return Err(CohereWeightsError::InvalidTensor {
                                    name: w_meta.name.clone(),
                                    reason: format!(
                                        "config quantization mismatch for '{prefix}': config says {}-bit g{}, safetensors has {}-bit g{group_size}",
                                        spec.bits, spec.group_size, bits.bits()
                                    ),
                                });
                            }
                        }
                    }

                    let packed_bytes = self.read_raw_bytes(w_meta)?;
                    packed_buf.write_range(packed_off, packed_bytes)?;
                    packed_off += w_meta.byte_len;

                    let slice_meta_bytes = out_features * groups_g64 * 2;
                    let s_bytes =
                        self.read_quant_meta_bf16_bytes(&s_meta, out_features, group_size)?;
                    let z_bytes =
                        self.read_quant_meta_bf16_bytes(&z_meta, out_features, group_size)?;
                    scales_buf.write_range(meta_off, &s_bytes)?;
                    biases_buf.write_range(meta_off, &z_bytes)?;
                    meta_off += slice_meta_bytes;
                }
                GpuLinearStorage::AffineG64 {
                    bits,
                    packed: packed_buf,
                    scales: scales_buf,
                    biases: biases_buf,
                }
            }
        };

        // Load individual optional 1D additive `.bias` buffers plus a combined F32 bias when present.
        let mut sibling_biases = Vec::with_capacity(specs.len());
        let mut any_bias = false;
        let mut combined_bias_vals = Vec::new();
        for &(prefix, out_features) in specs {
            let bias_name = format!("{prefix}.bias");
            if let Some(b_meta) = self.weights.tensors.get(&bias_name).cloned() {
                if b_meta.shape != [out_features] {
                    return Err(CohereWeightsError::ShapeMismatch {
                        name: bias_name,
                        expected: format!("[{out_features}]"),
                        actual: b_meta.shape,
                    });
                }
                let dt = dtype_to_param_dtype(&b_meta)?;
                let buf = self.upload_gpu_tensor(&b_meta, WEIGHT_BUFFER_ALIGNMENT)?;
                sibling_biases.push(Some((buf, dt)));
                if !any_bias {
                    let prev_out: usize = specs
                        .iter()
                        .take(sibling_biases.len() - 1)
                        .map(|&(_, o)| o)
                        .sum();
                    combined_bias_vals.resize(prev_out, 0.0_f32);
                    any_bias = true;
                }
                combined_bias_vals.extend(self.read_f32_vec(&b_meta)?);
            } else if require_bias {
                return Err(CohereWeightsError::MissingTensor { name: bias_name });
            } else {
                sibling_biases.push(None);
                if any_bias {
                    combined_bias_vals.resize(combined_bias_vals.len() + out_features, 0.0_f32);
                }
            }
        }
        let combined_bias_f32 = if any_bias {
            Some(upload_f32_slice(self.device, &combined_bias_vals)?)
        } else {
            None
        };

        Ok(StackedCohereLinear::Stacked {
            linear: CohereLinear {
                out_features: total_out,
                in_features,
                weight: storage,
                bias: None,
            },
            sibling_biases,
            combined_bias_f32,
        })
    }

    fn read_quant_meta_bf16_bytes(
        &mut self,
        meta: &TensorMeta,
        rows: usize,
        group_size: usize,
    ) -> Result<Vec<u8>, CohereWeightsError> {
        if group_size == QUANT_GROUP_64 && meta.dtype == Dtype::Bf16 {
            return Ok(self.read_raw_bytes(meta)?.to_vec());
        }
        let vals = self.read_f32_vec(meta)?;
        if group_size == QUANT_GROUP_64 {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for v in vals {
                bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            Ok(bytes)
        } else {
            let mut bytes = Vec::with_capacity(rows * meta.shape[1] * 4);
            for v in vals {
                let bits = f32_to_bf16(v).to_le_bytes();
                bytes.extend_from_slice(&bits);
                bytes.extend_from_slice(&bits);
            }
            Ok(bytes)
        }
    }

    fn upload_quant_meta_bf16(&mut self, meta: &TensorMeta) -> Result<Buffer, CohereWeightsError> {
        match meta.dtype {
            Dtype::Bf16 => self.upload_gpu_tensor(meta, WEIGHT_BUFFER_ALIGNMENT),
            Dtype::F16 | Dtype::F32 => {
                let vals = self.read_f32_vec(meta)?;
                let mut bytes = Vec::with_capacity(vals.len() * 2);
                for v in vals {
                    bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                Ok(self.device.buffer_from_bytes(&bytes)?)
            }
            other => Err(CohereWeightsError::DtypeMismatch {
                name: meta.name.clone(),
                expected: "BF16, F16, or F32".to_owned(),
                actual: other,
            }),
        }
    }

    fn upload_quant_meta_g128_to_g64_bf16(
        &mut self,
        meta: &TensorMeta,
        rows: usize,
        groups_128: usize,
    ) -> Result<Buffer, CohereWeightsError> {
        let vals = self.read_f32_vec(meta)?;
        let mut bytes = Vec::with_capacity(rows * groups_128 * 2 * 2);
        for v in vals {
            let bits = f32_to_bf16(v).to_le_bytes();
            bytes.extend_from_slice(&bits);
            bytes.extend_from_slice(&bits);
        }
        Ok(self.device.buffer_from_bytes(&bytes)?)
    }

    fn load_folded_dw_conv(
        &mut self,
        conv_prefix: &str,
        channels: usize,
        kernel_size: usize,
        has_dw_bias: bool,
    ) -> Result<(Buffer, Buffer), CohereWeightsError> {
        let dw_w_meta = self
            .weights
            .tensor(&format!("{conv_prefix}.depthwise_conv.weight"))?
            .clone();
        if dw_w_meta.shape != [channels, 1, kernel_size] {
            return Err(CohereWeightsError::ShapeMismatch {
                name: dw_w_meta.name,
                expected: format!("[{channels}, 1, {kernel_size}]"),
                actual: dw_w_meta.shape,
            });
        }
        let dw_w = self.read_f32_vec(&dw_w_meta)?;
        let dw_b = if has_dw_bias {
            let m = self
                .weights
                .tensor(&format!("{conv_prefix}.depthwise_conv.bias"))?
                .clone();
            if m.shape != [channels] {
                return Err(CohereWeightsError::ShapeMismatch {
                    name: m.name,
                    expected: format!("[{channels}]"),
                    actual: m.shape,
                });
            }
            self.read_f32_vec(&m)?
        } else {
            vec![0.0_f32; channels]
        };

        let bn_w_meta = self
            .weights
            .tensor(&format!("{conv_prefix}.batch_norm.weight"))?
            .clone();
        let bn_b_meta = self
            .weights
            .tensor(&format!("{conv_prefix}.batch_norm.bias"))?
            .clone();
        let bn_m_meta = self
            .weights
            .tensor(&format!("{conv_prefix}.batch_norm.running_mean"))?
            .clone();
        let bn_v_meta = self
            .weights
            .tensor(&format!("{conv_prefix}.batch_norm.running_var"))?
            .clone();
        for m in [&bn_w_meta, &bn_b_meta, &bn_m_meta, &bn_v_meta] {
            if m.shape != [channels] {
                return Err(CohereWeightsError::ShapeMismatch {
                    name: m.name.clone(),
                    expected: format!("[{channels}]"),
                    actual: m.shape.clone(),
                });
            }
        }
        let bn_w = self.read_f32_vec(&bn_w_meta)?;
        let bn_b = self.read_f32_vec(&bn_b_meta)?;
        let bn_mean = self.read_f32_vec(&bn_m_meta)?;
        let bn_var = self.read_f32_vec(&bn_v_meta)?;

        let (folded_w, folded_b) = fold_batch_norm_1d_fp64(
            &dw_w,
            &dw_b,
            &bn_w,
            &bn_b,
            &bn_mean,
            &bn_var,
            channels,
            kernel_size,
            &bn_v_meta.name,
        )?;
        Ok((
            upload_f32_slice(self.device, &folded_w)?,
            upload_f32_slice(self.device, &folded_b)?,
        ))
    }

    /// Pre-tile `aux_ctc.boundary_head.enc_proj` (`[H, D]`) `8x` vertically into `[8 * H, D]` BF16
    /// and fold `enc_proj.bias[c] + sub[s, c]` in FP64 into `[8 * H]` F32 bias.
    fn load_tiled_enc_proj_8x(
        &mut self,
        aln_hidden: usize,
        enc_hidden: usize,
    ) -> Result<CohereLinear, CohereWeightsError> {
        let w_meta = self
            .weights
            .tensor("aux_ctc.boundary_head.enc_proj.weight")?
            .clone();
        let b_meta = self
            .weights
            .tensor("aux_ctc.boundary_head.enc_proj.bias")?
            .clone();
        let sub_meta = self.weights.tensor("aux_ctc.boundary_head.sub")?.clone();

        if w_meta.shape != [aln_hidden, enc_hidden] {
            return Err(CohereWeightsError::ShapeMismatch {
                name: w_meta.name,
                expected: format!("[{aln_hidden}, {enc_hidden}]"),
                actual: w_meta.shape,
            });
        }
        if b_meta.shape != [aln_hidden] {
            return Err(CohereWeightsError::ShapeMismatch {
                name: b_meta.name,
                expected: format!("[{aln_hidden}]"),
                actual: b_meta.shape,
            });
        }
        if sub_meta.shape != [8, aln_hidden] {
            return Err(CohereWeightsError::ShapeMismatch {
                name: sub_meta.name,
                expected: format!("[8, {aln_hidden}]"),
                actual: sub_meta.shape,
            });
        }

        let base_bf16_bytes: Vec<u8> = match w_meta.dtype {
            Dtype::Bf16 => self.read_raw_bytes(&w_meta)?.to_vec(),
            Dtype::F16 | Dtype::F32 => {
                let vals = self.read_f32_vec(&w_meta)?;
                let mut out = Vec::with_capacity(vals.len() * 2);
                for v in vals {
                    out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                out
            }
            other => {
                return Err(CohereWeightsError::DtypeMismatch {
                    name: w_meta.name,
                    expected: "BF16, F16, or F32".to_owned(),
                    actual: other,
                });
            }
        };
        let mut tiled_w = Vec::with_capacity(base_bf16_bytes.len() * 8);
        for _ in 0..8 {
            tiled_w.extend_from_slice(&base_bf16_bytes);
        }
        let weight_buf = self.device.buffer_from_bytes(&tiled_w)?;

        let enc_b = self.read_f32_vec(&b_meta)?;
        let sub = self.read_f32_vec(&sub_meta)?;
        let mut tiled_b = Vec::with_capacity(8 * aln_hidden);
        for s in 0..8 {
            for c in 0..aln_hidden {
                let sum = (f64::from(enc_b[c]) + f64::from(sub[s * aln_hidden + c])) as f32;
                tiled_b.push(sum);
            }
        }
        let bias_buf = upload_f32_slice(self.device, &tiled_b)?;

        Ok(CohereLinear {
            out_features: 8 * aln_hidden,
            in_features: enc_hidden,
            weight: GpuLinearStorage::Bf16(weight_buf),
            bias: Some((bias_buf, ParamDtype::F32)),
        })
    }
}

/// Static FP64 `BatchNorm1d` (`eps = 1e-5`) fold into depthwise Conv1d weights and biases.
#[allow(clippy::too_many_arguments)]
pub fn fold_batch_norm_1d_fp64(
    dw_weight: &[f32],
    dw_bias: &[f32],
    bn_weight: &[f32],
    bn_bias: &[f32],
    running_mean: &[f32],
    running_var: &[f32],
    channels: usize,
    kernel_size: usize,
    var_tensor_name: &str,
) -> Result<(Vec<f32>, Vec<f32>), CohereWeightsError> {
    let mut folded_w = vec![0.0_f32; channels * kernel_size];
    let mut folded_b = vec![0.0_f32; channels];
    for c in 0..channels {
        let var = f64::from(running_var[c]);
        if !var.is_finite() || var < 0.0 {
            return Err(CohereWeightsError::InvalidTensor {
                name: var_tensor_name.to_owned(),
                reason: format!("channel {c} has invalid running_var={var}"),
            });
        }
        let scale = f64::from(bn_weight[c]) / (var + BATCH_NORM_EPS).sqrt();
        folded_b[c] = ((f64::from(dw_bias[c]) - f64::from(running_mean[c])) * scale
            + f64::from(bn_bias[c])) as f32;
        let base = c * kernel_size;
        for k in 0..kernel_size {
            folded_w[base + k] = (f64::from(dw_weight[base + k]) * scale) as f32;
        }
    }
    Ok((folded_w, folded_b))
}

fn dtype_to_param_dtype(meta: &TensorMeta) -> Result<ParamDtype, CohereWeightsError> {
    match meta.dtype {
        Dtype::Bf16 => Ok(ParamDtype::Bf16),
        Dtype::F32 => Ok(ParamDtype::F32),
        other => Err(CohereWeightsError::DtypeMismatch {
            name: meta.name.clone(),
            expected: "BF16 or F32".to_owned(),
            actual: other,
        }),
    }
}

fn upload_f32_slice(device: &Device, values: &[f32]) -> Result<Buffer, CohereWeightsError> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(device.buffer_from_bytes(&bytes)?)
}

/// Exact bit-conversion from IEEE-754 BF16 (`u16`) to `f32`.
#[inline]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Round-to-nearest-even conversion from `f32` to BF16 (`u16`).
#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if v.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Exact IEEE-754 FP16 (`u16`) to `f32` conversion.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = 127 - 14;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (f << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (frac << 13));
    }
    f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (frac << 13))
}

/// Header-only planning helper for `genie plan` (no Metal device opened).
pub fn planning_bytes(dir: &Path) -> Result<CohereAsrV2PlanningBytes, CohereWeightsError> {
    let inspected = CohereAsrV2Weights::inspect_headers(dir)?;
    Ok(inspected.planning_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_batch_norm_1d_matches_two_step_fp64() {
        let channels = 4;
        let k = 3;
        let dw_w: Vec<f32> = (0..channels * k).map(|i| (i as f32) * 0.25 - 1.0).collect();
        let dw_b = vec![0.1, -0.2, 0.3, -0.4];
        let bn_w = vec![1.2, 0.8, 1.5, 0.5];
        let bn_b = vec![-0.3, 0.4, -0.1, 0.2];
        let mean = vec![0.05, -0.1, 0.2, 0.0];
        let var = vec![0.25, 1.0, 0.01, 4.0];

        let (fw, fb) =
            fold_batch_norm_1d_fp64(&dw_w, &dw_b, &bn_w, &bn_b, &mean, &var, channels, k, "var")
                .unwrap();

        let x = [0.7_f64, -1.3, 2.1];
        for c in 0..channels {
            let mut conv_out = f64::from(dw_b[c]);
            for j in 0..k {
                conv_out += x[j] * f64::from(dw_w[c * k + j]);
            }
            let bn_ref = (conv_out - f64::from(mean[c]))
                / (f64::from(var[c]) + BATCH_NORM_EPS).sqrt()
                * f64::from(bn_w[c])
                + f64::from(bn_b[c]);

            let mut folded_out = f64::from(fb[c]);
            for j in 0..k {
                folded_out += x[j] * f64::from(fw[c * k + j]);
            }
            assert!(
                (bn_ref - folded_out).abs() < 1e-5,
                "channel {c}: ref={bn_ref}, folded={folded_out}"
            );
        }

        // Negative variance rejected.
        assert!(fold_batch_norm_1d_fp64(
            &dw_w,
            &dw_b,
            &bn_w,
            &bn_b,
            &mean,
            &[-0.1, 1.0, 1.0, 1.0],
            channels,
            k,
            "var",
        )
        .is_err());
    }
}
