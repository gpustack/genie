//! The weight directory: the index document, the shard set it names,
//! and the mixed-precision affine group-64 (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`)
//! and unquantized `BF16` tensors it resolves.
//!
//! Three directory layouts are supported:
//!
//! 1. Genie's converted directory (`index.json` carrying
//!    `metadata.quantization` and `weight_map`).
//! 2. Sharded Hugging Face / `mlx-community` / Unsloth Dynamic directories
//!    (`model.safetensors.index.json` plus `config.json`, either unquantized
//!    `BF16` or with `quantization` / `quantization_config`).
//! 3. Single-file Hugging Face / `mlx-community` / Unsloth Dynamic directories
//!    (`model.safetensors` plus `config.json`, either unquantized `BF16` or
//!    with `quantization` / `quantization_config`).
//!
//! Every layout validates affine group-64 quantization (`bits` in `{4, 5, 6, 8}`,
//! `group_size == 64`, or `false` for unquantized `BF16` modules) or pure
//! unquantized `BF16` checkpoints, refusing unsupported modes, bit widths, or
//! group sizes by name.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub use blocks::NormWeightCentering;
use serde::{Deserialize, Deserializer};

use metal::identity::StreamingDigest;

use crate::safetensors::{Dtype, Shard, ShardError, Tensor, PAD_PREFIX};

/// The shard index and byte span of a resolved tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorLocation {
    /// Index into [`Weights::shards`].
    pub shard_index: usize,
    /// Byte offset from the start of the shard mapping.
    pub offset: usize,
    /// Byte length of the tensor payload.
    pub len: usize,
}

/// Shard locations for the three tensors of a quantized module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantizedLocation {
    /// Location of the packed `U32` weights.
    pub packed: TensorLocation,
    /// Location of the `BF16` group scales.
    pub scales: TensorLocation,
    /// Location of the `BF16` group biases.
    pub biases: TensorLocation,
}

/// Shard location(s) of a resolved linear or embedding module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearLocation {
    /// Affine group-64 quantized module (`weight` + `scales` + `biases`).
    Quantized(QuantizedLocation),
    /// Unquantized `BF16` dense weight tensor.
    Bf16(TensorLocation),
}

/// The quantization mode this crate implements.
pub const QUANT_MODE: &str = "affine";
/// Default affine bit width.
pub const QUANT_BITS: u32 = 4;
/// The group size this crate implements.
pub const QUANT_GROUP: usize = 64;
/// The mode sentinel used for pure unquantized Hugging Face `BF16` checkpoints.
pub const UNQUANTIZED_BF16_MODE: &str = "bf16";
/// Bit width recorded for unquantized `BF16` checkpoints.
pub const UNQUANTIZED_BF16_BITS: u32 = 16;
/// Group size recorded for unquantized `BF16` checkpoints (no quantization groups).
pub const UNQUANTIZED_BF16_GROUP: usize = 0;

/// Supported affine quantization bit widths (`group_size = 64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantBits {
    /// 4-bit affine (`Q4G64`, 8 `u32` words = 32 bytes per 64-weight group).
    Q4,
    /// 5-bit affine (`Q5G64`, 10 `u32` words = 40 bytes per 64-weight group).
    Q5,
    /// 6-bit affine (`Q6G64`, 12 `u32` words = 48 bytes per 64-weight group).
    Q6,
    /// 8-bit affine (`Q8G64`, 16 `u32` words = 64 bytes per 64-weight group).
    Q8,
}

impl QuantBits {
    /// Convert a numeric bit width (`4`, `5`, `6`, or `8`) into [`QuantBits`].
    pub const fn from_u32(bits: u32) -> Option<Self> {
        match bits {
            4 => Some(Self::Q4),
            5 => Some(Self::Q5),
            6 => Some(Self::Q6),
            8 => Some(Self::Q8),
            _ => None,
        }
    }

    /// Numeric bit width (`4`, `5`, `6`, or `8`).
    pub const fn bits(self) -> u32 {
        match self {
            Self::Q4 => 4,
            Self::Q5 => 5,
            Self::Q6 => 6,
            Self::Q8 => 8,
        }
    }

    /// Number of packed `u32` words per 64-weight quantization group.
    pub const fn words_per_group(self) -> usize {
        match self {
            Self::Q4 => 8,
            Self::Q5 => 10,
            Self::Q6 => 12,
            Self::Q8 => 16,
        }
    }
}

fn default_quant_mode() -> String {
    QUANT_MODE.to_string()
}

/// Per-module quantization override when a module is quantized at a specific
/// bit width rather than skipped (`false` / `None`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct ModuleQuantization {
    /// Quantization mode (defaults to `"affine"` when omitted in an override).
    #[serde(default = "default_quant_mode")]
    pub mode: String,
    /// Bit width (`4`, `5`, `6`, or `8`).
    pub bits: u32,
    /// Group size (`64`).
    pub group_size: usize,
}

fn deserialize_overrides<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<String, Option<ModuleQuantization>>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw: BTreeMap<String, serde_json::Value> = BTreeMap::deserialize(deserializer)?;
    let mut out = BTreeMap::new();
    for (module, value) in raw {
        match value {
            serde_json::Value::Bool(false) => {
                out.insert(module, None);
            }
            serde_json::Value::Bool(true) => {
                return Err(serde::de::Error::custom(format!(
                    "override '{module}' boolean must be false"
                )));
            }
            serde_json::Value::Object(obj) => {
                let mode = match obj.get("mode") {
                    None | Some(serde_json::Value::Null) => QUANT_MODE.to_string(),
                    Some(v) => v
                        .as_str()
                        .ok_or_else(|| {
                            serde::de::Error::custom(format!(
                                "override '{module}' mode must be a string"
                            ))
                        })?
                        .to_string(),
                };
                let bits = obj
                    .get("bits")
                    .and_then(serde_json::Value::as_u64)
                    .ok_or_else(|| {
                        serde::de::Error::custom(format!(
                            "override '{module}' is missing integer 'bits'"
                        ))
                    })? as u32;
                let group_size = obj
                    .get("group_size")
                    .and_then(serde_json::Value::as_u64)
                    .ok_or_else(|| {
                        serde::de::Error::custom(format!(
                            "override '{module}' is missing integer 'group_size'"
                        ))
                    })? as usize;
                out.insert(
                    module,
                    Some(ModuleQuantization {
                        mode,
                        bits,
                        group_size,
                    }),
                );
            }
            other => {
                return Err(serde::de::Error::custom(format!(
                    "override '{module}' must be false or an object, got {other}"
                )));
            }
        }
    }
    Ok(out)
}

/// The metadata block of the converter's index.
#[derive(Debug, Clone, Deserialize)]
pub struct IndexMetadata {
    /// The real emitted tensor bytes, padding excluded.
    #[serde(default)]
    pub total_size: u64,
    /// The quantization the converter used.
    pub quantization: Quantization,
}

/// The quantization record the converter or MLX config declares.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Quantization {
    /// The base quantization mode (`"affine"`, or `"bf16"` for unquantized HF checkpoints).
    pub mode: String,
    /// The base bit width (`4`, `5`, `6`, `8`, or `16` for unquantized `BF16`).
    pub bits: u32,
    /// The base group size (`64`, or `0` for unquantized `BF16`).
    pub group_size: usize,
    /// Optional per-module overrides (`None` means `false` / unquantized `BF16`).
    #[serde(default, deserialize_with = "deserialize_overrides")]
    pub overrides: BTreeMap<String, Option<ModuleQuantization>>,
}

impl Quantization {
    /// Metadata record representing a pure unquantized Hugging Face `BF16` checkpoint.
    pub fn unquantized_bf16() -> Self {
        Self {
            mode: UNQUANTIZED_BF16_MODE.to_string(),
            bits: UNQUANTIZED_BF16_BITS,
            group_size: UNQUANTIZED_BF16_GROUP,
            overrides: BTreeMap::new(),
        }
    }

    /// Whether this record describes an unquantized `BF16` checkpoint.
    pub fn is_unquantized_bf16(&self) -> bool {
        self.mode == UNQUANTIZED_BF16_MODE
            && self.bits == UNQUANTIZED_BF16_BITS
            && self.group_size == UNQUANTIZED_BF16_GROUP
            && self.overrides.is_empty()
    }
}

/// The converter's `index.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct Index {
    /// The metadata block.
    pub metadata: IndexMetadata,
    /// Every emitted tensor name and the output shard that owns it.
    pub weight_map: BTreeMap<String, String>,
    /// The alignment padding each shard carries, keyed by shard.
    #[serde(default)]
    pub padding_map: BTreeMap<String, Vec<String>>,
}

/// Why a weight directory could not be used.
#[derive(Debug)]
pub enum WeightsError {
    /// The index could not be read or is not valid JSON.
    Index { path: PathBuf, reason: String },
    /// A shard named by the index could not be read.
    Shard(ShardError),
    /// The index declares a quantization this crate does not implement.
    UnsupportedQuantization(String),
    /// A quantized module was named by something other than a `.weight` key.
    NotAWeightKey(String),
    /// The index is missing a tensor the model needs.
    MissingTensor(String),
    /// A quantized module does not carry all three of its tensors.
    IncompleteModule { base: String, missing: String },
    /// A quantized module's three tensors disagree with each other.
    ShapeDisagreement { base: String, reason: String },
    /// A preserved tensor is not a shape this kernel accepts.
    UnsupportedShape { key: String, reason: String },
}

impl std::fmt::Display for WeightsError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Index { path, reason } => {
                write!(formatter, "{}: {reason}", path.display())
            }
            Self::Shard(error) => write!(formatter, "{error}"),
            Self::UnsupportedQuantization(reason) => {
                write!(
                    formatter,
                    "the index declares a quantization this engine does not implement: {reason}"
                )
            }
            Self::NotAWeightKey(key) => write!(
                formatter,
                "'{key}' is not a quantized module source key; it must end in '.weight'"
            ),
            Self::MissingTensor(key) => write!(formatter, "the index has no tensor named '{key}'"),
            Self::IncompleteModule { base, missing } => {
                write!(
                    formatter,
                    "quantized module '{base}' has no '{missing}' tensor"
                )
            }
            Self::ShapeDisagreement { base, reason } => {
                write!(
                    formatter,
                    "quantized module '{base}' is inconsistent: {reason}"
                )
            }
            Self::UnsupportedShape { key, reason } => {
                write!(
                    formatter,
                    "tensor '{key}' has a shape this engine does not accept: {reason}"
                )
            }
        }
    }
}

impl std::error::Error for WeightsError {}

/// One affine group-64 weight (`Q4G64`, `Q5G64`, `Q6G64`, or `Q8G64`), borrowed from its shard.
///
/// The three tensors are kept separate rather than dequantized: the matmul
/// kernel reads the packed words in place, so materializing a float copy would
/// waste memory bandwidth and capacity.
#[derive(Debug, Clone, Copy)]
pub struct Quantized<'a> {
    /// Affine bit width (`Q4`, `Q5`, `Q6`, or `Q8`).
    pub bits: QuantBits,
    /// The packed `U32` words, `[out, in * bits / 32]`.
    pub packed: Tensor<'a>,
    /// The per-group scales, `[out, in / 64]`, bfloat16.
    pub scales: Tensor<'a>,
    /// The per-group biases, `[out, in / 64]`, bfloat16.
    pub biases: Tensor<'a>,
    /// The logical `[out, in]` shape this weight restores to.
    pub shape: (usize, usize),
}

/// One resolved linear or embedding weight (`Q4G64`, `Q5G64`, `Q6G64`, `Q8G64`, or `BF16`).
#[derive(Debug, Clone, Copy)]
pub enum LinearWeight<'a> {
    /// Affine group-64 quantized module.
    Quantized(Quantized<'a>),
    /// Unquantized `BF16` module (`[out, in]`).
    Bf16 {
        /// Raw `BF16` `[out, in]` weight tensor.
        weight: Tensor<'a>,
        /// Logical `(out_features, in_features)` shape.
        shape: (usize, usize),
    },
}

impl LinearWeight<'_> {
    /// Logical `(out_features, in_features)` shape.
    pub const fn shape(&self) -> (usize, usize) {
        match self {
            Self::Quantized(q) => q.shape,
            Self::Bf16 { shape, .. } => *shape,
        }
    }
}

/// An open quantized weight directory.
pub struct Weights {
    directory: PathBuf,
    index: Index,
    shards: Vec<Shard>,
    /// Canonical Genie tensor key -> actual key stored in `index.weight_map`.
    canonical_map: BTreeMap<String, String>,
    /// Storage convention for RMSNorm weights detected from checkpoint layout
    /// (`OneCentered` when `mlx_lm`'s `sanitize()` already added `+1.0` and
    /// transposed `conv1d.weight` to `[C, K, 1]`; `ZeroCentered` otherwise).
    norm_weight_centering: NormWeightCentering,
}

/// The tag that opens the weight identity's encoding.
///
/// The version lives inside the encoding so an identity from a later rule
/// cannot collide with one from this rule.
const WEIGHT_IDENTITY_VERSION: &str = "genie.weight-identity/1";

/// How many bytes of one shard the identity digest holds at a time.
///
/// A shard is multi-gigabyte. The digest walks each shard's own mapping in
/// pieces of this size and never holds more than one of them, so identifying a
/// weight set costs a fixed buffer rather than a second copy of the weights.
const WEIGHT_DIGEST_CHUNK_BYTES: usize = 1 << 20;

/// Minimal Hugging Face / MLX `model.safetensors.index.json`.
#[derive(Debug, Deserialize)]
struct HfSafetensorsIndex {
    #[serde(default)]
    metadata: HfIndexMetadata,
    weight_map: BTreeMap<String, String>,
}

#[derive(Debug, Default, Deserialize)]
struct HfIndexMetadata {
    #[serde(default)]
    total_size: u64,
}

/// Whether the weight map carries any quantized `.scales` or `.biases` companion tensors.
fn has_quantized_companions(weight_map: &BTreeMap<String, String>) -> bool {
    weight_map
        .keys()
        .any(|key| key.ends_with(".scales") || key.ends_with(".biases"))
}

/// Read and validate quantization metadata from `config.json` for a Hugging Face
/// or MLX checkpoint directory.
///
/// When `config.json` has no `quantization` / `quantization_config` block (or it
/// is `null`) AND `weight_map` contains no `.scales`/`.biases` companion tensors,
/// returns [`Quantization::unquantized_bf16`]. If `.scales`/`.biases` companions
/// exist without a quantization block, returns [`WeightsError::UnsupportedQuantization`].
fn read_mlx_quantization(
    directory: &Path,
    weight_map: &BTreeMap<String, String>,
) -> Result<Quantization, WeightsError> {
    let config_path = directory.join("config.json");
    let raw_bytes = std::fs::read(&config_path).map_err(|error| WeightsError::Index {
        path: config_path.clone(),
        reason: format!("cannot read config.json for quantization metadata: {error}"),
    })?;
    let doc: serde_json::Value =
        serde_json::from_slice(&raw_bytes).map_err(|error| WeightsError::Index {
            path: config_path.clone(),
            reason: format!("config.json is not valid JSON: {error}"),
        })?;

    let raw_quant = doc
        .get("quantization")
        .filter(|v| !v.is_null())
        .or_else(|| doc.get("quantization_config").filter(|v| !v.is_null()));

    let Some(raw_quant) = raw_quant else {
        if has_quantized_companions(weight_map) {
            return Err(WeightsError::UnsupportedQuantization(
                "config.json has no quantization block, but checkpoint contains quantized .scales/.biases tensors"
                    .to_string(),
            ));
        }
        return Ok(Quantization::unquantized_bf16());
    };

    let quant_obj = raw_quant.as_object().ok_or_else(|| {
        WeightsError::UnsupportedQuantization(
            "config.json quantization block must be a JSON object".to_string(),
        )
    })?;

    let mode = match quant_obj.get("mode") {
        None | Some(serde_json::Value::Null) => QUANT_MODE.to_string(),
        Some(value) => value
            .as_str()
            .ok_or_else(|| {
                WeightsError::UnsupportedQuantization("quantization.mode is not a string".into())
            })?
            .to_string(),
    };
    let bits = quant_obj
        .get("bits")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| {
            WeightsError::UnsupportedQuantization("quantization.bits is missing or invalid".into())
        })? as u32;
    let group_size = quant_obj
        .get("group_size")
        .and_then(serde_json::Value::as_u64)
        .ok_or_else(|| {
            WeightsError::UnsupportedQuantization(
                "quantization.group_size is missing or invalid".into(),
            )
        })? as usize;

    check_quantization(&mode, bits, group_size)?;

    let mut overrides = BTreeMap::new();
    for (field, value) in quant_obj {
        if matches!(field.as_str(), "mode" | "bits" | "group_size") {
            continue;
        }
        match value {
            serde_json::Value::Bool(false) => {
                overrides.insert(field.clone(), None);
            }
            serde_json::Value::Bool(true) => {
                return Err(WeightsError::UnsupportedQuantization(format!(
                    "module override '{field}' must be false or an object, got true"
                )));
            }
            serde_json::Value::Object(override_obj) => {
                let ov_mode = match override_obj.get("mode") {
                    None | Some(serde_json::Value::Null) => mode.as_str(),
                    Some(v) => v.as_str().ok_or_else(|| {
                        WeightsError::UnsupportedQuantization(format!(
                            "module override '{field}' mode is not a string"
                        ))
                    })?,
                };
                let ov_bits = match override_obj.get("bits") {
                    None => bits,
                    Some(v) => v.as_u64().ok_or_else(|| {
                        WeightsError::UnsupportedQuantization(format!(
                            "module override '{field}' bits is invalid"
                        ))
                    })? as u32,
                };
                let ov_group = match override_obj.get("group_size") {
                    None => group_size,
                    Some(v) => v.as_u64().ok_or_else(|| {
                        WeightsError::UnsupportedQuantization(format!(
                            "module override '{field}' group_size is invalid"
                        ))
                    })? as usize,
                };
                check_override_quantization(field, ov_mode, ov_bits, ov_group)?;
                overrides.insert(
                    field.clone(),
                    Some(ModuleQuantization {
                        mode: ov_mode.to_string(),
                        bits: ov_bits,
                        group_size: ov_group,
                    }),
                );
            }
            other => {
                return Err(WeightsError::UnsupportedQuantization(format!(
                    "module override '{field}' must be false or an object, got {other}"
                )));
            }
        }
    }

    Ok(Quantization {
        mode,
        bits,
        group_size,
        overrides,
    })
}

fn check_quantization(mode: &str, bits: u32, group_size: usize) -> Result<(), WeightsError> {
    if mode != QUANT_MODE || QuantBits::from_u32(bits).is_none() || group_size != QUANT_GROUP {
        return Err(WeightsError::UnsupportedQuantization(format!(
            "mode '{mode}', {bits} bits, group {group_size}"
        )));
    }
    Ok(())
}

fn check_override_quantization(
    module: &str,
    mode: &str,
    bits: u32,
    group_size: usize,
) -> Result<(), WeightsError> {
    if mode != QUANT_MODE || QuantBits::from_u32(bits).is_none() || group_size != QUANT_GROUP {
        return Err(WeightsError::UnsupportedQuantization(format!(
            "module override '{module}' uses mode '{mode}', {bits} bits, group {group_size}"
        )));
    }
    Ok(())
}

fn validate_quantization_record(
    quantization: &Quantization,
    weight_map: &BTreeMap<String, String>,
) -> Result<(), WeightsError> {
    if quantization.mode == UNQUANTIZED_BF16_MODE {
        if !quantization.is_unquantized_bf16() {
            return Err(WeightsError::UnsupportedQuantization(format!(
                "mode '{}', {} bits, group {} (overrides={})",
                quantization.mode,
                quantization.bits,
                quantization.group_size,
                quantization.overrides.len()
            )));
        }
        if has_quantized_companions(weight_map) {
            return Err(WeightsError::UnsupportedQuantization(
                "unquantized BF16 index must not contain quantized .scales/.biases tensors"
                    .to_string(),
            ));
        }
        return Ok(());
    }
    check_quantization(
        &quantization.mode,
        quantization.bits,
        quantization.group_size,
    )?;
    for (module, spec) in &quantization.overrides {
        if let Some(mq) = spec {
            check_override_quantization(module, &mq.mode, mq.bits, mq.group_size)?;
        }
    }
    Ok(())
}

/// Normalize a module path (from either Genie `model.language_model.*` / `lm_head`
/// or MLX `language_model.model.*` / `language_model.lm_head` / `model.layers.*` /
/// `vision_tower`) into Genie's canonical module path namespace.
fn canonical_module_path(raw: &str) -> String {
    let trimmed = raw.strip_suffix(".weight").unwrap_or(raw);
    if trimmed == "language_model.lm_head" {
        return "lm_head".to_string();
    }
    if trimmed == "language_model.model" || trimmed == "language_model" {
        return "model.language_model".to_string();
    }
    if let Some(rest) = trimmed.strip_prefix("language_model.model.") {
        return format!("model.language_model.{rest}");
    }
    if let Some(rest) = trimmed.strip_prefix("language_model.") {
        return format!("model.language_model.{rest}");
    }
    if trimmed == "vision_tower" {
        return "model.visual".to_string();
    }
    if let Some(rest) = trimmed.strip_prefix("vision_tower.") {
        return format!("model.visual.{rest}");
    }
    if trimmed == "embed_tokens" || trimmed.starts_with("layers.") {
        return format!("model.language_model.{trimmed}");
    }
    if trimmed == "model.embed_tokens"
        || trimmed.starts_with("model.layers.")
        || trimmed == "model.layers"
        || trimmed == "model.norm"
    {
        if let Some(rest) = trimmed.strip_prefix("model.") {
            return format!("model.language_model.{rest}");
        }
    }
    trimmed.to_string()
}

/// Map an `mlx-community` or text-only tensor key into Genie's canonical key
/// namespace (`model.language_model.*`, `lm_head.*`, `model.visual.*`).
fn canonical_alias(raw_key: &str) -> Option<String> {
    if let Some(rest) = raw_key.strip_prefix("language_model.model.") {
        return Some(format!("model.language_model.{rest}"));
    }
    if let Some(rest) = raw_key.strip_prefix("language_model.lm_head.") {
        return Some(format!("lm_head.{rest}"));
    }
    if let Some(rest) = raw_key.strip_prefix("vision_tower.") {
        return Some(format!("model.visual.{rest}"));
    }
    if raw_key.starts_with("model.embed_tokens.")
        || raw_key.starts_with("model.layers.")
        || raw_key.starts_with("model.norm.")
    {
        if let Some(rest) = raw_key.strip_prefix("model.") {
            return Some(format!("model.language_model.{rest}"));
        }
    }
    None
}

fn build_canonical_map(weight_map: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut aliases = BTreeMap::new();
    for raw_key in weight_map.keys() {
        if let Some(canonical) = canonical_alias(raw_key) {
            if !weight_map.contains_key(&canonical) {
                aliases.insert(canonical, raw_key.clone());
            }
        }
    }
    aliases
}

/// Detect whether the checkpoint stores raw zero-centered RMSNorm weights (`w`)
/// or pre-sanitized one-centered weights (`1 + w`) produced by `mlx_lm.convert`.
///
/// Matches `mlx_lm/models/qwen3_5.py`: when `linear_attn.conv1d.weight` has
/// trailing axis 1 (`[C, K, 1]`), RMSNorm weights already include `+1.0`
/// ([`NormWeightCentering::OneCentered`]); otherwise they remain zero-centered
/// ([`NormWeightCentering::ZeroCentered`]).
fn detect_norm_weight_centering(
    index: &Index,
    shards: &[Shard],
) -> Result<NormWeightCentering, WeightsError> {
    let Some((key, owner)) = index
        .weight_map
        .iter()
        .find(|(key, _)| key.ends_with(".linear_attn.conv1d.weight"))
    else {
        return Ok(NormWeightCentering::ZeroCentered);
    };
    let Some(shard) = shards.iter().find(|shard| {
        shard
            .path()
            .file_name()
            .map(|name| name == owner.as_str())
            .unwrap_or(false)
    }) else {
        return Ok(NormWeightCentering::ZeroCentered);
    };
    let Some(tensor) = shard.tensor(key).map_err(WeightsError::Shard)? else {
        return Ok(NormWeightCentering::ZeroCentered);
    };
    if tensor.shape.len() == 3 && tensor.shape[2] == 1 {
        Ok(NormWeightCentering::OneCentered)
    } else {
        Ok(NormWeightCentering::ZeroCentered)
    }
}

/// Decode one IEEE-754 binary16 bit pattern into `f32`.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal half-precision value.
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        // Infinity or NaN.
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

impl Weights {
    /// Whether `directory` holds an `uzu` `LanguageModelConfig` checkpoint.
    pub fn is_uzu_directory(directory: &Path) -> bool {
        crate::uzu_weights::is_uzu_model_dir(directory)
    }

    /// Open a quantized weight directory and map every shard it names.
    ///
    /// Supports Genie converted directories (`index.json`) as well as direct
    /// `mlx-community` 4-bit group-64 checkpoints (`model.safetensors.index.json`
    /// or single-file `model.safetensors` with quantization declared in
    /// `config.json`).
    pub fn open(directory: &Path) -> Result<Self, WeightsError> {
        let genie_index_path = directory.join("index.json");
        let hf_index_path = directory.join("model.safetensors.index.json");
        let single_shard_path = directory.join("model.safetensors");

        let (index, shards) = if genie_index_path.is_file() {
            let document =
                std::fs::read(&genie_index_path).map_err(|error| WeightsError::Index {
                    path: genie_index_path.clone(),
                    reason: format!("cannot read the index: {error}"),
                })?;
            let index: Index =
                serde_json::from_slice(&document).map_err(|error| WeightsError::Index {
                    path: genie_index_path.clone(),
                    reason: format!("the index is not valid: {error}"),
                })?;
            validate_quantization_record(&index.metadata.quantization, &index.weight_map)?;
            let shards = Self::open_shards(directory, &index.weight_map)?;
            (index, shards)
        } else if hf_index_path.is_file() {
            let document = std::fs::read(&hf_index_path).map_err(|error| WeightsError::Index {
                path: hf_index_path.clone(),
                reason: format!("cannot read the index: {error}"),
            })?;
            let hf_index: HfSafetensorsIndex =
                serde_json::from_slice(&document).map_err(|error| WeightsError::Index {
                    path: hf_index_path.clone(),
                    reason: format!("the index is not valid: {error}"),
                })?;
            let quantization = read_mlx_quantization(directory, &hf_index.weight_map)?;
            let index = Index {
                metadata: IndexMetadata {
                    total_size: hf_index.metadata.total_size,
                    quantization,
                },
                weight_map: hf_index.weight_map,
                padding_map: BTreeMap::new(),
            };
            let shards = Self::open_shards(directory, &index.weight_map)?;
            (index, shards)
        } else if single_shard_path.is_file() {
            let shard = Shard::open(&single_shard_path).map_err(WeightsError::Shard)?;
            let mut weight_map = BTreeMap::new();
            let mut total_size = 0u64;
            for name in shard.names() {
                if name.starts_with(PAD_PREFIX) {
                    continue;
                }
                if let Some(tensor) = shard.tensor(&name).map_err(WeightsError::Shard)? {
                    total_size = total_size.saturating_add(tensor.nbytes() as u64);
                }
                weight_map.insert(name, "model.safetensors".to_string());
            }
            let quantization = read_mlx_quantization(directory, &weight_map)?;
            let index = Index {
                metadata: IndexMetadata {
                    total_size,
                    quantization,
                },
                weight_map,
                padding_map: BTreeMap::new(),
            };
            (index, vec![shard])
        } else {
            return Err(WeightsError::Index {
                path: genie_index_path,
                reason: "cannot read the index: neither index.json, model.safetensors.index.json, nor model.safetensors exists".to_string(),
            });
        };

        let canonical_map = build_canonical_map(&index.weight_map);
        let norm_weight_centering = detect_norm_weight_centering(&index, &shards)?;

        Ok(Self {
            directory: directory.to_path_buf(),
            index,
            shards,
            canonical_map,
            norm_weight_centering,
        })
    }

    fn open_shards(
        directory: &Path,
        weight_map: &BTreeMap<String, String>,
    ) -> Result<Vec<Shard>, WeightsError> {
        let mut names: Vec<&String> = weight_map.values().collect();
        names.sort();
        names.dedup();

        let mut shards = Vec::with_capacity(names.len());
        for name in names {
            let path = directory.join(name);
            shards.push(Shard::open(&path).map_err(WeightsError::Shard)?);
        }
        Ok(shards)
    }

    /// Storage convention for RMSNorm weights in this directory
    /// ([`NormWeightCentering::OneCentered`] for `mlx-community` checkpoints
    /// exported by `mlx_lm.convert`, [`NormWeightCentering::ZeroCentered`] for
    /// raw Hugging Face and Genie converted checkpoints).
    pub const fn norm_weight_centering(&self) -> NormWeightCentering {
        self.norm_weight_centering
    }

    /// Sample representative RMSNorm tensors across layers and return a
    /// load-time sanity warning if their aggregate mean contradicts the
    /// structurally detected [`NormWeightCentering`].
    pub fn norm_weight_centering_warning(&self, num_layers: usize) -> Option<String> {
        let mut keys = Vec::new();
        if num_layers > 0 {
            let mut layer_indices = vec![0, num_layers / 2, num_layers - 1];
            layer_indices.sort_unstable();
            layer_indices.dedup();
            for layer_idx in layer_indices {
                keys.push(format!(
                    "model.language_model.layers.{layer_idx}.input_layernorm.weight"
                ));
                keys.push(format!(
                    "model.language_model.layers.{layer_idx}.post_attention_layernorm.weight"
                ));
            }
        }
        keys.push("model.language_model.norm.weight".to_string());

        let mut sample_means = Vec::new();
        for key in &keys {
            if let Ok(Some(tensor)) = self.tensor(key) {
                let values = self.read_f32(tensor);
                if !values.is_empty() {
                    let mean = (values.iter().map(|&v| f64::from(v)).sum::<f64>()
                        / (values.len() as f64)) as f32;
                    sample_means.push(mean);
                }
            }
        }

        blocks::norm_weight_centering_warning("qwen3_5", self.norm_weight_centering, &sample_means)
    }

    /// The index this directory was opened with.
    pub fn index(&self) -> &Index {
        &self.index
    }

    /// The directory this set was opened from.
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// The shards this directory mapped, in the stable name order `open` fixed.
    ///
    /// The order is the one the identity digest walks, so a caller that hashes
    /// the shards itself walks them the same way this crate does.
    pub fn shards(&self) -> &[Shard] {
        &self.shards
    }

    /// How many real tensors the index declares.
    pub fn len(&self) -> usize {
        self.index.weight_map.len()
    }

    /// Whether the index declares no tensors at all.
    pub fn is_empty(&self) -> bool {
        self.index.weight_map.is_empty()
    }

    /// Required tensor names for an embedded 1-layer native MTP (`mtp.*`) head.
    pub const MTP_REQUIRED_WEIGHTS: [&'static str; 15] = [
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.fc.weight",
        "mtp.layers.0.input_layernorm.weight",
        "mtp.layers.0.post_attention_layernorm.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.self_attn.k_proj.weight",
        "mtp.layers.0.self_attn.v_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight",
        "mtp.layers.0.self_attn.q_norm.weight",
        "mtp.layers.0.self_attn.k_norm.weight",
        "mtp.layers.0.mlp.gate_proj.weight",
        "mtp.layers.0.mlp.up_proj.weight",
        "mtp.layers.0.mlp.down_proj.weight",
        "mtp.norm.weight",
    ];

    /// Whether this weight set contains a complete embedded 1-layer MTP head.
    pub fn contains_mtp(&self) -> bool {
        Self::MTP_REQUIRED_WEIGHTS
            .iter()
            .all(|key| self.index.weight_map.contains_key(*key))
    }

    /// Fast metadata-only probe for a complete embedded 1-layer MTP head in
    /// `directory` (returns `false` for `uzu` directories or missing weights).
    pub fn has_mtp_weights(directory: &Path) -> bool {
        if Self::is_uzu_directory(directory) {
            return false;
        }
        let genie_index = directory.join("index.json");
        if genie_index.is_file() {
            if let Ok(bytes) = std::fs::read(&genie_index) {
                if let Ok(index) = serde_json::from_slice::<Index>(&bytes) {
                    return Self::MTP_REQUIRED_WEIGHTS
                        .iter()
                        .all(|key| index.weight_map.contains_key(*key));
                }
            }
            return false;
        }
        let hf_index = directory.join("model.safetensors.index.json");
        if hf_index.is_file() {
            if let Ok(bytes) = std::fs::read(&hf_index) {
                if let Ok(index) = serde_json::from_slice::<HfSafetensorsIndex>(&bytes) {
                    return Self::MTP_REQUIRED_WEIGHTS
                        .iter()
                        .all(|key| index.weight_map.contains_key(*key));
                }
            }
            return false;
        }
        let single_shard = directory.join("model.safetensors");
        if single_shard.is_file() {
            if let Ok(shard) = Shard::open(&single_shard) {
                return Self::MTP_REQUIRED_WEIGHTS
                    .iter()
                    .all(|key| shard.tensor(key).ok().flatten().is_some());
            }
        }
        false
    }

    /// This directory's weight identity.
    ///
    /// This is a digest of the **actual shard bytes**, taken from the very
    /// mappings the device upload reads its tensors from, so it describes the
    /// bytes this load saw rather than a second read of the files by path that
    /// might differ from the first.
    ///
    /// What that does and does not claim, stated plainly:
    ///
    /// It does claim to cover the mapping as it stood when it was read. Two
    /// directories whose shard bytes differ produce different identities, and a
    /// same-length edit cannot slip past it.
    ///
    /// It does **not** claim that the files on disk cannot change afterwards.
    /// The digest is taken once, at open, over a mapping this process holds; a
    /// rewrite by something else after that read is neither prevented nor
    /// detected here, and the device holds its own copy of the bytes that were
    /// read. So the identity binds the cache to *the mapping this load read*,
    /// not to a guarantee about the file after the fact. A caller that needs that
    /// guarantee has to enforce it itself, by making the directory immutable
    /// while the model is resident.
    ///
    /// What it covers, precisely:
    ///
    /// * the encoding version, so a later rule cannot collide with this one;
    /// * the quantization mode, bit width and group size the directory declares;
    /// * for every shard, in the sorted name order [`Weights::open`] already
    ///   fixes, the shard's file name and then its mapped bytes.
    ///
    /// Every field is framed by its byte length, so no two different weight sets
    /// can produce one digest by moving a boundary between two shards.
    ///
    /// What it does **not** use: the converter's per-shard `source_sha256`. That
    /// field records the input source a shard came from, not the bytes the
    /// converter emitted, so treating it as an identity would describe the
    /// conversion rather than the weights.
    ///
    /// Cost is one pass over the shards' bytes. Nothing larger than
    /// `WEIGHT_DIGEST_CHUNK_BYTES` is ever resident, and the mapping itself is
    /// not copied.
    pub fn weight_identity(&self) -> String {
        let mut digest = StreamingDigest::new();
        digest.update_framed(WEIGHT_IDENTITY_VERSION.as_bytes());

        let quantization = &self.index.metadata.quantization;
        digest.update_framed(quantization.mode.as_bytes());
        digest.update_framed(&quantization.bits.to_be_bytes());
        digest.update_framed(&quantization.group_size.to_be_bytes());
        digest.update_framed(&(quantization.overrides.len() as u64).to_be_bytes());
        for (module, spec) in &quantization.overrides {
            digest.update_framed(module.as_bytes());
            match spec {
                None => digest.update_framed(&[0u8]),
                Some(mq) => {
                    digest.update_framed(&[1u8]);
                    digest.update_framed(mq.mode.as_bytes());
                    digest.update_framed(&mq.bits.to_be_bytes());
                    digest.update_framed(&mq.group_size.to_be_bytes());
                }
            }
        }

        // `open` built this list by sorting and deduplicating the names the
        // `weight_map` carries, so iterating `shards` is that stable order and
        // not whatever order the map happened to enumerate.
        for shard in &self.shards {
            let name = shard
                .path()
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            digest.update_framed(name.as_bytes());
            for piece in shard.mapped_chunks(WEIGHT_DIGEST_CHUNK_BYTES) {
                digest.update(piece);
            }
        }

        digest.finish_hex()
    }

    /// Look up one tensor by its canonical or emitted name.
    pub fn tensor(&self, key: &str) -> Result<Option<Tensor<'_>>, WeightsError> {
        Ok(self.tensor_located(key)?.map(|(tensor, _)| tensor))
    }

    /// Look up one tensor by name along with its shard index and byte span.
    pub fn tensor_located(
        &self,
        key: &str,
    ) -> Result<Option<(Tensor<'_>, TensorLocation)>, WeightsError> {
        let resolved_key = if self.index.weight_map.contains_key(key) {
            key
        } else if let Some(alias) = self.canonical_map.get(key) {
            alias.as_str()
        } else {
            return Ok(None);
        };
        let Some(owner) = self.index.weight_map.get(resolved_key) else {
            return Ok(None);
        };
        let shard_index = self
            .shards
            .iter()
            .position(|shard| {
                shard
                    .path()
                    .file_name()
                    .map(|name| name == owner.as_str())
                    .unwrap_or(false)
            })
            .ok_or_else(|| WeightsError::MissingTensor(key.to_string()))?;
        let Some((tensor, span)) = self.shards[shard_index]
            .tensor_with_span(resolved_key)
            .map_err(WeightsError::Shard)?
        else {
            return Ok(None);
        };
        Ok(Some((
            tensor,
            TensorLocation {
                shard_index,
                offset: span.offset,
                len: span.len,
            },
        )))
    }

    /// Look up a preserved tensor, refusing a shape no kernel accepts.
    pub fn preserved(&self, key: &str, want: &[usize]) -> Result<Tensor<'_>, WeightsError> {
        let tensor = self
            .tensor(key)?
            .ok_or_else(|| WeightsError::MissingTensor(key.to_string()))?;
        if tensor.shape != want {
            return Err(WeightsError::UnsupportedShape {
                key: key.to_string(),
                reason: format!("expected {want:?}, found {:?}", tensor.shape),
            });
        }
        if tensor.dtype != crate::safetensors::Dtype::Bf16 {
            return Err(WeightsError::UnsupportedShape {
                key: key.to_string(),
                reason: format!("expected BF16, found {:?}", tensor.dtype),
            });
        }
        Ok(tensor)
    }

    /// Match `module_base` against `quantization.overrides` (supporting both
    /// Genie canonical names and MLX module names, as well as dot-bounded
    /// ancestor prefixes such as `"vision_tower"` or `"language_model.model.layers.0.mlp"`).
    ///
    /// Returns `Some(None)` for an explicit `false` (`BF16`) override,
    /// `Some(Some(bits))` for an explicit bit-width override, or `None` when
    /// no override matched `module_base`.
    fn matched_override(
        &self,
        module_base: &str,
    ) -> Result<Option<Option<QuantBits>>, WeightsError> {
        let target = canonical_module_path(module_base);
        let mut best: Option<(usize, bool, Option<&ModuleQuantization>, &str)> = None;

        for (raw_key, spec) in &self.index.metadata.quantization.overrides {
            let cand = canonical_module_path(raw_key);
            let matches = cand == target
                || (target.starts_with(&cand) && target.as_bytes().get(cand.len()) == Some(&b'.'));
            if !matches {
                continue;
            }
            let exact_raw = raw_key.strip_suffix(".weight").unwrap_or(raw_key) == module_base;
            let replace = match best {
                None => true,
                Some((best_len, best_raw, _, _)) => {
                    cand.len() > best_len || (cand.len() == best_len && exact_raw && !best_raw)
                }
            };
            if replace {
                best = Some((cand.len(), exact_raw, spec.as_ref(), raw_key.as_str()));
            }
        }

        match best {
            None => Ok(None),
            Some((_, _, None, _)) => Ok(Some(None)),
            Some((_, _, Some(mq), raw_key)) => {
                let bits = QuantBits::from_u32(mq.bits).ok_or_else(|| {
                    WeightsError::UnsupportedQuantization(format!(
                        "module override '{raw_key}' uses unsupported {} bits",
                        mq.bits
                    ))
                })?;
                Ok(Some(Some(bits)))
            }
        }
    }

    /// Resolve a linear or embedding module (`Q4G64`, `Q6G64`, `Q8G64`, or
    /// unquantized `BF16`) from its `.weight` key.
    pub fn linear(&self, weight_key: &str) -> Result<LinearWeight<'_>, WeightsError> {
        Ok(self.linear_located(weight_key)?.0)
    }

    /// Resolve a linear or embedding module along with its shard byte location(s).
    pub fn linear_located(
        &self,
        weight_key: &str,
    ) -> Result<(LinearWeight<'_>, LinearLocation), WeightsError> {
        let Some(base) = weight_key.strip_suffix(".weight") else {
            return Err(WeightsError::NotAWeightKey(weight_key.to_string()));
        };
        if base.is_empty() {
            return Err(WeightsError::NotAWeightKey(weight_key.to_string()));
        }

        let scales_key = format!("{base}.scales");
        let biases_key = format!("{base}.biases");

        let (weight_tensor, weight_loc) =
            self.tensor_located(weight_key)?
                .ok_or_else(|| WeightsError::IncompleteModule {
                    base: base.to_string(),
                    missing: "weight".to_string(),
                })?;
        let scales_opt = self.tensor_located(&scales_key)?;
        let biases_opt = self.tensor_located(&biases_key)?;

        let override_match = self.matched_override(base)?;
        let treat_as_bf16 = if self.index.metadata.quantization.is_unquantized_bf16() {
            true
        } else {
            match override_match {
                Some(None) => true,
                Some(Some(_)) => false,
                None => {
                    scales_opt.is_none()
                        && biases_opt.is_none()
                        && weight_tensor.dtype == Dtype::Bf16
                }
            }
        };

        if treat_as_bf16 {
            if scales_opt.is_some() || biases_opt.is_some() {
                return Err(WeightsError::ShapeDisagreement {
                    base: base.to_string(),
                    reason: "unquantized BF16 module must not carry .scales or .biases".to_string(),
                });
            }
            if weight_tensor.dtype != Dtype::Bf16 {
                return Err(WeightsError::ShapeDisagreement {
                    base: base.to_string(),
                    reason: format!(
                        "unquantized module weight dtype is {:?}, not BF16",
                        weight_tensor.dtype
                    ),
                });
            }
            let &[out, in_features] = weight_tensor.shape else {
                return Err(WeightsError::ShapeDisagreement {
                    base: base.to_string(),
                    reason: format!(
                        "unquantized BF16 weight needs rank-2 [out, in] shape, got {:?}",
                        weight_tensor.shape
                    ),
                });
            };
            if out == 0 || in_features == 0 {
                return Err(WeightsError::ShapeDisagreement {
                    base: base.to_string(),
                    reason: format!(
                        "unquantized BF16 weight has zero axis {:?}",
                        weight_tensor.shape
                    ),
                });
            }
            return Ok((
                LinearWeight::Bf16 {
                    weight: weight_tensor,
                    shape: (out, in_features),
                },
                LinearLocation::Bf16(weight_loc),
            ));
        }

        let bits = match override_match {
            Some(Some(b)) => b,
            Some(None) => unreachable!("handled above"),
            None => {
                QuantBits::from_u32(self.index.metadata.quantization.bits).ok_or_else(|| {
                    WeightsError::UnsupportedQuantization(format!(
                        "{} bits",
                        self.index.metadata.quantization.bits
                    ))
                })?
            }
        };

        let (scales, scales_loc) = scales_opt.ok_or_else(|| WeightsError::IncompleteModule {
            base: base.to_string(),
            missing: "scales".to_string(),
        })?;
        let (biases, biases_loc) = biases_opt.ok_or_else(|| WeightsError::IncompleteModule {
            base: base.to_string(),
            missing: "biases".to_string(),
        })?;

        let packed = weight_tensor;
        let packed_loc = weight_loc;
        if packed.dtype != Dtype::U32 {
            return Err(WeightsError::ShapeDisagreement {
                base: base.to_string(),
                reason: format!("packed dtype is {:?}, not U32", packed.dtype),
            });
        }
        if scales.dtype != Dtype::Bf16 || biases.dtype != Dtype::Bf16 {
            return Err(WeightsError::ShapeDisagreement {
                base: base.to_string(),
                reason: "scales and biases must both be BF16".to_string(),
            });
        }

        let &[out, packed_width, ref tail @ ..] = packed.shape else {
            return Err(WeightsError::ShapeDisagreement {
                base: base.to_string(),
                reason: format!(
                    "packed tensor needs at least two axes, got {:?}",
                    packed.shape
                ),
            });
        };
        if out == 0 || packed_width == 0 || tail.iter().any(|&dim| dim != 1) {
            return Err(WeightsError::ShapeDisagreement {
                base: base.to_string(),
                reason: format!("invalid packed shape {:?}", packed.shape),
            });
        }

        let bit_width = bits.bits() as usize;
        let words_per_group = bits.words_per_group();
        if !packed_width.is_multiple_of(words_per_group) {
            return Err(WeightsError::ShapeDisagreement {
                base: base.to_string(),
                reason: format!(
                    "packed [{out}, {packed_width}] is not a multiple of {words_per_group} u32 words per {QUANT_GROUP}-weight {bit_width}-bit group"
                ),
            });
        }
        let groups = packed_width / words_per_group;
        let in_features =
            groups
                .checked_mul(QUANT_GROUP)
                .ok_or_else(|| WeightsError::ShapeDisagreement {
                    base: base.to_string(),
                    reason: format!(
                        "packed width {packed_width} overflows in_features calculation"
                    ),
                })?;
        if in_features == 0 || packed_width * 32 != in_features * bit_width {
            return Err(WeightsError::ShapeDisagreement {
                base: base.to_string(),
                reason: format!(
                    "packed [{out}, {packed_width}] restores in_features={in_features}, which disagrees with {bit_width}-bit group {QUANT_GROUP}"
                ),
            });
        }

        if scales.shape != [out, in_features / QUANT_GROUP]
            || biases.shape != [out, in_features / QUANT_GROUP]
        {
            return Err(WeightsError::ShapeDisagreement {
                base: base.to_string(),
                reason: format!(
                    "{bit_width}-bit packed [{out}, {packed_width}] (in_features={in_features}) does not match scales {:?} and biases {:?}",
                    scales.shape, biases.shape
                ),
            });
        }

        Ok((
            LinearWeight::Quantized(Quantized {
                bits,
                packed,
                scales,
                biases,
                shape: (out, in_features),
            }),
            LinearLocation::Quantized(QuantizedLocation {
                packed: packed_loc,
                scales: scales_loc,
                biases: biases_loc,
            }),
        ))
    }

    /// Resolve an affine group-64 quantized module from its source `.weight` key.
    ///
    /// A module with source key `<...>.q_proj.weight` is emitted as
    /// `<...>.q_proj.weight`, `<...>.q_proj.scales` and `<...>.q_proj.biases`.
    /// All three must be present and must agree on the shape and bit width they
    /// restore. For mixed-precision checkpoints that may also contain unquantized
    /// `BF16` modules, prefer [`Weights::linear`] / [`Weights::linear_located`].
    pub fn quantized(&self, weight_key: &str) -> Result<Quantized<'_>, WeightsError> {
        Ok(self.quantized_located(weight_key)?.0)
    }

    /// Resolve a quantized module along with its three shard byte locations.
    pub fn quantized_located(
        &self,
        weight_key: &str,
    ) -> Result<(Quantized<'_>, QuantizedLocation), WeightsError> {
        match self.linear_located(weight_key)? {
            (LinearWeight::Quantized(q), LinearLocation::Quantized(loc)) => Ok((q, loc)),
            (LinearWeight::Bf16 { .. }, _) => {
                let base = weight_key.strip_suffix(".weight").unwrap_or(weight_key);
                Err(WeightsError::IncompleteModule {
                    base: base.to_string(),
                    missing: "scales".to_string(),
                })
            }
            _ => unreachable!("linear_located pairs LinearWeight and LinearLocation variants"),
        }
    }

    /// Read a whole floating-point tensor (`BF16`, `F16`, or `F32`) into float32.
    pub fn read_f32(&self, tensor: Tensor<'_>) -> Vec<f32> {
        let mut out = Vec::with_capacity(tensor.elements());
        match tensor.dtype {
            Dtype::Bf16 => {
                for pair in tensor.bytes.as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes([pair[0], pair[1]]);
                    out.push(f32::from_bits(u32::from(bits) << 16));
                }
            }
            Dtype::F16 => {
                for pair in tensor.bytes.as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes([pair[0], pair[1]]);
                    out.push(f16_to_f32(bits));
                }
            }
            Dtype::F32 => {
                for quad in tensor.bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]));
                }
            }
            Dtype::U32 | Dtype::U8 => {
                for pair in tensor.bytes.as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes([pair[0], pair[1]]);
                    out.push(f32::from_bits(u32::from(bits) << 16));
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod identity_tests {
    use super::{Weights, QUANT_BITS, QUANT_GROUP, QUANT_MODE};

    const SHARD: &str = "model-00001-of-00001-q4g64.safetensors";

    /// Write a weight directory holding one shard whose data region is `data`,
    /// and return where it was written.
    ///
    /// The header is an empty tensor map, which is legal: `Shard::open` checks
    /// every entry the header declares and there are none. `Weights::open` only
    /// needs the quantization record to match and the named shard to map, so a
    /// directory like this is enough to exercise the identity.
    fn write_directory(tag: &str, shard_name: &str, data: &[u8]) -> std::path::PathBuf {
        let root = std::env::temp_dir().join(format!(
            "genie-weight-identity-{}-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("the temp directory is writable");

        let header = b"{}";
        let mut shard = Vec::new();
        shard.extend((header.len() as u64).to_le_bytes());
        shard.extend_from_slice(header);
        shard.extend_from_slice(data);
        std::fs::write(root.join(shard_name), &shard).expect("the shard is writable");

        // Built by concatenation rather than by a `format!` with escaped
        // braces, so there is no doubled-brace counting to get wrong.
        let mut index = String::from("{\"metadata\":{\"quantization\":{\"mode\":\"");
        index.push_str(QUANT_MODE);
        index.push_str("\",\"bits\":");
        index.push_str(&QUANT_BITS.to_string());
        index.push_str(",\"group_size\":");
        index.push_str(&QUANT_GROUP.to_string());
        index.push_str("}},\"weight_map\":{\"embed.weight\":\"");
        index.push_str(shard_name);
        index.push_str("\"}}");
        std::fs::write(root.join("index.json"), index).expect("the index is writable");
        root
    }

    #[test]
    fn quantized_loader_preserves_axes_and_rejects_incomplete_shapes() {
        use serde_json::json;
        for (packed, scales, biases, valid) in [
            (vec![2, 8], vec![2, 1], vec![2, 1], true),
            (vec![2, 8, 1], vec![2, 1], vec![2, 1], true),
            (vec![16], vec![2, 1], vec![2, 1], false),
            (vec![], vec![2, 1], vec![2, 1], false),
            (vec![2, 8], vec![2, 1, 1], vec![2, 1], false),
            (vec![2, 8], vec![2, 1], vec![2, 1, 1], false),
        ] {
            let root = write_directory("packed-rank", SHARD, &[]);
            let packed_bytes = packed.iter().product::<usize>() * 4;
            let header = json!({
                "p.weight": {"dtype":"U32","shape":packed,"data_offsets":[0,packed_bytes]},
                "p.scales": {"dtype":"BF16","shape":scales,"data_offsets":[64,68]},
                "p.biases": {"dtype":"BF16","shape":biases,"data_offsets":[128,132]}
            });
            let bytes = serde_json::to_vec(&header).unwrap();
            let mut shard = (bytes.len() as u64).to_le_bytes().to_vec();
            shard.extend(bytes);
            shard.resize(shard.len() + 132, 0);
            std::fs::write(root.join(SHARD), shard).unwrap();
            let index = json!({
                "metadata":{"quantization":{"mode":QUANT_MODE,"bits":QUANT_BITS,"group_size":QUANT_GROUP}},
                "weight_map":{"p.weight":SHARD,"p.scales":SHARD,"p.biases":SHARD}
            });
            std::fs::write(root.join("index.json"), index.to_string()).unwrap();
            let weights = Weights::open(&root).unwrap();
            let result = weights.quantized("p.weight");
            if valid {
                let matrix = result.unwrap();
                assert_eq!(matrix.shape, (2, 64));
                assert_eq!(matrix.packed.shape, packed);
                assert_eq!(matrix.packed.bytes.len(), 64);
            } else {
                assert!(
                    matches!(result, Err(super::WeightsError::ShapeDisagreement { base, .. }) if base == "p")
                );
            }
            std::fs::remove_dir_all(root).unwrap();
        }
    }

    /// The identity is a stable function of the bytes it covers. If it moved
    /// between two runs of one unchanged directory, every stored page would be
    /// silently discarded and nothing would say why.
    #[test]
    fn the_same_directory_yields_the_same_identity_twice() {
        let root = write_directory("stable", SHARD, b"the same weight bytes");
        let weights = Weights::open(&root).expect("the directory opens");
        assert_eq!(
            weights.weight_identity(),
            weights.weight_identity(),
            "one directory has one identity"
        );

        let again = Weights::open(&root).expect("the directory reopens");
        assert_eq!(
            again.weight_identity(),
            weights.weight_identity(),
            "reopening the same bytes must not change the identity"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The case an index-and-sizes identity cannot catch: two files of exactly
    /// the same length whose contents differ. Nothing but a content digest
    /// tells them apart, so this is the test that decides whether the identity
    /// is real.
    #[test]
    fn same_length_different_content_yields_different_identities() {
        let left = write_directory("left", SHARD, b"weight-bytes-aaaa");
        let right = write_directory("right", SHARD, b"weight-bytes-bbbb");
        assert_eq!(
            left.join(SHARD).metadata().expect("the shard exists").len(),
            right
                .join(SHARD)
                .metadata()
                .expect("the shard exists")
                .len(),
            "the premise of this case is that the files are the same length"
        );

        let left_identity = Weights::open(&left)
            .expect("the directory opens")
            .weight_identity();
        let right_identity = Weights::open(&right)
            .expect("the directory opens")
            .weight_identity();
        assert_ne!(
            left_identity, right_identity,
            "a same-length content change must change the weight identity"
        );
        let _ = std::fs::remove_dir_all(&left);
        let _ = std::fs::remove_dir_all(&right);
    }

    /// One byte is enough. The identity is over content, not over a block
    /// digest or a rounded sample, so the smallest possible edit has to show.
    #[test]
    fn a_single_changed_byte_yields_a_different_identity() {
        let before = write_directory("before", SHARD, &[0x00, 0x01, 0x02, 0x03]);
        let after = write_directory("after", SHARD, &[0x00, 0x01, 0x02, 0x04]);
        assert_ne!(
            Weights::open(&before)
                .expect("the directory opens")
                .weight_identity(),
            Weights::open(&after)
                .expect("the directory opens")
                .weight_identity(),
            "one changed byte in four must change the identity"
        );
        let _ = std::fs::remove_dir_all(&before);
        let _ = std::fs::remove_dir_all(&after);
    }

    /// The shard name is part of the identity, so the same bytes stored under
    /// two different names are not the same directory.
    #[test]
    fn the_shard_name_is_part_of_the_identity() {
        let here = write_directory("here", "shard-00001.safetensors", b"identical bytes");
        let there = write_directory("there", "shard-00002.safetensors", b"identical bytes");
        assert_ne!(
            Weights::open(&here)
                .expect("the directory opens")
                .weight_identity(),
            Weights::open(&there)
                .expect("the directory opens")
                .weight_identity(),
            "the shard name must not be droppable"
        );
        let _ = std::fs::remove_dir_all(&here);
        let _ = std::fs::remove_dir_all(&there);
    }

    /// The digest walks the mapping in bounded pieces, and splitting the input
    /// must not change what it covers. This is the property that lets the
    /// identity be computed without ever holding a whole shard in memory.
    #[test]
    fn the_bounded_walk_covers_the_same_bytes_as_the_whole_mapping() {
        use super::Shard;
        use metal::identity::StreamingDigest;

        let root = write_directory("walk", SHARD, &(0u8..=255).collect::<Vec<u8>>());
        let weights = Weights::open(&root).expect("the directory opens");
        let shard: &Shard = weights
            .shards()
            .first()
            .expect("the directory maps one shard");

        let mut whole = StreamingDigest::new();
        whole.update(shard.mapped_bytes());
        let whole = whole.finish_hex();

        for chunk in [1usize, 7, 64, 4096] {
            let mut split = StreamingDigest::new();
            for piece in shard.mapped_chunks(chunk) {
                split.update(piece);
            }
            assert_eq!(
                split.finish_hex(),
                whole,
                "a {chunk} byte walk covered different bytes than the whole mapping"
            );
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    fn write_raw_shard(path: &std::path::Path, header: &serde_json::Value, payload: &[u8]) {
        let header_bytes = serde_json::to_vec(header).expect("header serializes");
        let mut shard = (header_bytes.len() as u64).to_le_bytes().to_vec();
        shard.extend_from_slice(&header_bytes);
        shard.extend_from_slice(payload);
        std::fs::write(path, shard).expect("shard writes");
    }

    fn make_temp_dir(tag: &str) -> std::path::PathBuf {
        let root =
            std::env::temp_dir().join(format!("genie-mlx-weights-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).expect("temp dir creates");
        root
    }

    #[test]
    fn opens_sharded_mlx_checkpoint_with_key_aliases_and_presanitized_norms() {
        use serde_json::json;

        let root = make_temp_dir("sharded");
        let shard_name = "model-00001-of-00001.safetensors";
        // Packed [2, 8] U32 = 64B, scales [2, 1] BF16 = 4B, biases [2, 1] BF16 = 4B,
        // conv1d [2, 4, 1] BF16 = 16B, vision pos_embed [2, 2] BF16 = 8B.
        // Intentionally unaligned offsets (64, 68, 72, 88) + __metadata__.
        let header = json!({
            "__metadata__": {"format": "mlx"},
            "language_model.model.embed_tokens.weight": {"dtype": "U32", "shape": [2, 8], "data_offsets": [0, 64]},
            "language_model.model.embed_tokens.scales": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [64, 68]},
            "language_model.model.embed_tokens.biases": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [68, 72]},
            "language_model.lm_head.weight": {"dtype": "U32", "shape": [2, 8], "data_offsets": [0, 64]},
            "language_model.lm_head.scales": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [64, 68]},
            "language_model.lm_head.biases": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [68, 72]},
            "language_model.model.layers.0.linear_attn.conv1d.weight": {"dtype": "BF16", "shape": [2, 4, 1], "data_offsets": [72, 88]},
            "vision_tower.pos_embed.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [88, 96]}
        });
        write_raw_shard(&root.join(shard_name), &header, &[0u8; 96]);

        let hf_index = json!({
            "metadata": {"total_size": 96},
            "weight_map": {
                "language_model.model.embed_tokens.weight": shard_name,
                "language_model.model.embed_tokens.scales": shard_name,
                "language_model.model.embed_tokens.biases": shard_name,
                "language_model.lm_head.weight": shard_name,
                "language_model.lm_head.scales": shard_name,
                "language_model.lm_head.biases": shard_name,
                "language_model.model.layers.0.linear_attn.conv1d.weight": shard_name,
                "vision_tower.pos_embed.weight": shard_name
            }
        });
        std::fs::write(
            root.join("model.safetensors.index.json"),
            hf_index.to_string(),
        )
        .unwrap();
        let config = json!({
            "quantization": {
                "group_size": 64,
                "bits": 4,
                "mode": "affine",
                "vision_tower": false
            }
        });
        std::fs::write(root.join("config.json"), config.to_string()).unwrap();

        let weights = Weights::open(&root).expect("sharded MLX directory opens");
        assert_eq!(
            weights.norm_weight_centering(),
            super::NormWeightCentering::OneCentered,
            "conv1d [C, 4, 1] indicates pre-sanitized MLX norms"
        );
        assert_eq!(weights.norm_weight_centering().load_shift(), 0.0);
        let embed = weights
            .quantized("model.language_model.embed_tokens.weight")
            .expect("canonical embed key resolves");
        assert_eq!(embed.shape, (2, 64));
        let head = weights
            .quantized("lm_head.weight")
            .expect("canonical lm_head key resolves");
        assert_eq!(head.shape, (2, 64));
        let vis = weights
            .tensor("model.visual.pos_embed.weight")
            .unwrap()
            .expect("canonical vision key resolves");
        assert_eq!(vis.shape, &[2, 2]);
        assert!(!weights.weight_identity().is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn opens_single_file_mlx_checkpoint_and_detects_unsanitized_conv1d() {
        use serde_json::json;

        let root = make_temp_dir("single");
        let header = json!({
            "__metadata__": {"format": "mlx"},
            "model.layers.0.linear_attn.conv1d.weight": {"dtype": "BF16", "shape": [2, 1, 4], "data_offsets": [0, 16]},
            "model.norm.weight": {"dtype": "F16", "shape": [2], "data_offsets": [16, 20]}
        });
        // F16 1.0 = 0x3C00, -2.5 = 0xC100
        let mut payload = vec![0u8; 16];
        payload.extend_from_slice(&0x3C00u16.to_le_bytes());
        payload.extend_from_slice(&0xC100u16.to_le_bytes());
        write_raw_shard(&root.join("model.safetensors"), &header, &payload);

        // Omit `mode` to verify default `"affine"` matches mlx-lm.
        let config = json!({
            "quantization_config": {
                "group_size": 64,
                "bits": 4
            }
        });
        std::fs::write(root.join("config.json"), config.to_string()).unwrap();

        let weights = Weights::open(&root).expect("single-file MLX directory opens");
        assert_eq!(
            weights.norm_weight_centering(),
            super::NormWeightCentering::ZeroCentered,
            "conv1d [C, 1, 4] indicates unsanitized HF norms"
        );
        assert_eq!(weights.norm_weight_centering().load_shift(), 1.0);
        let norm = weights
            .tensor("model.language_model.norm.weight")
            .unwrap()
            .expect("text-only model.norm aliases to model.language_model.norm");
        let values = weights.read_f32(norm);
        assert_eq!(values, vec![1.0f32, -2.5f32]);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mlx_loader_refuses_incompatible_quantization_and_mixed_precision_overrides() {
        use serde_json::json;

        for (tag, config_json, expect_fragment) in [
            (
                "wrong-bits-3",
                json!({"quantization": {"bits": 3, "group_size": 64, "mode": "affine"}}),
                "3 bits",
            ),
            (
                "wrong-bits-7",
                json!({"quantization": {"bits": 7, "group_size": 64, "mode": "affine"}}),
                "7 bits",
            ),
            (
                "wrong-group",
                json!({"quantization": {"bits": 4, "group_size": 128, "mode": "affine"}}),
                "group 128",
            ),
            (
                "wrong-mode",
                json!({"quantization": {"bits": 4, "group_size": 64, "mode": "mxfp4"}}),
                "mxfp4",
            ),
            (
                "bad-override-bits",
                json!({
                    "quantization": {
                        "bits": 4,
                        "group_size": 64,
                        "mode": "affine",
                        "language_model.lm_head": {"bits": 3, "group_size": 64}
                    }
                }),
                "language_model.lm_head",
            ),
            (
                "bad-override-group",
                json!({
                    "quantization": {
                        "bits": 4,
                        "group_size": 64,
                        "mode": "affine",
                        "language_model.lm_head": {"bits": 6, "group_size": 32}
                    }
                }),
                "group 32",
            ),
            (
                "non-object-quant",
                json!({"quantization": "affine"}),
                "JSON object",
            ),
        ] {
            let root = make_temp_dir(tag);
            write_raw_shard(&root.join("model.safetensors"), &json!({}), &[]);
            std::fs::write(root.join("config.json"), config_json.to_string()).unwrap();
            let err = Weights::open(&root)
                .err()
                .expect("incompatible MLX quantization must fail");
            assert!(
                matches!(err, super::WeightsError::UnsupportedQuantization(_)),
                "{tag}: got {err:?}"
            );
            assert!(
                err.to_string().contains(expect_fragment),
                "{tag}: expected '{expect_fragment}' in '{err}'"
            );
            let _ = std::fs::remove_dir_all(&root);
        }

        // Unquantized config.json paired with quantized `.scales`/`.biases` tensors must fail.
        let unquant_with_scales = make_temp_dir("unquant-with-scales");
        let header = json!({
            "model.layers.0.mlp.gate_proj.weight": {"dtype": "U32", "shape": [2, 8], "data_offsets": [0, 64]},
            "model.layers.0.mlp.gate_proj.scales": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [64, 68]},
            "model.layers.0.mlp.gate_proj.biases": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [68, 72]}
        });
        write_raw_shard(
            &unquant_with_scales.join("model.safetensors"),
            &header,
            &[0u8; 72],
        );
        std::fs::write(unquant_with_scales.join("config.json"), "{}").unwrap();
        let err = Weights::open(&unquant_with_scales)
            .err()
            .expect("unquantized config with .scales/.biases must fail");
        assert!(
            matches!(err, super::WeightsError::UnsupportedQuantization(_)),
            "got {err:?}"
        );
        assert!(
            err.to_string().contains("no quantization block"),
            "expected 'no quantization block' in '{err}'"
        );
        let _ = std::fs::remove_dir_all(&unquant_with_scales);
    }

    #[test]
    fn opens_pure_unquantized_hf_bf16_sharded_and_single_file_checkpoints() {
        use super::{LinearLocation, LinearWeight, Quantization};
        use serde_json::json;

        // Logical [2, 64] BF16 weights (256B each) + conv1d [2, 1, 4] BF16 (16B).
        let header = json!({
            "model.embed_tokens.weight": {"dtype": "BF16", "shape": [2, 64], "data_offsets": [0, 256]},
            "model.layers.0.mlp.gate_proj.weight": {"dtype": "BF16", "shape": [2, 64], "data_offsets": [256, 512]},
            "model.layers.0.linear_attn.conv1d.weight": {"dtype": "BF16", "shape": [2, 1, 4], "data_offsets": [512, 528]},
            "lm_head.weight": {"dtype": "BF16", "shape": [2, 64], "data_offsets": [528, 784]}
        });
        let payload = vec![0x3Fu8; 784];

        // 1. Single-file pure HF BF16 (`model.safetensors`, config.json has no quantization block).
        let single_dir = make_temp_dir("hf-bf16-single");
        write_raw_shard(&single_dir.join("model.safetensors"), &header, &payload);
        let hf_config = json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "torch_dtype": "bfloat16"
        });
        std::fs::write(single_dir.join("config.json"), hf_config.to_string()).unwrap();

        let single_weights = Weights::open(&single_dir).expect("single-file HF BF16 opens");
        assert_eq!(
            single_weights.index().metadata.quantization,
            Quantization::unquantized_bf16()
        );
        assert!(single_weights
            .index()
            .metadata
            .quantization
            .is_unquantized_bf16());
        assert_eq!(
            single_weights.norm_weight_centering(),
            super::NormWeightCentering::ZeroCentered
        );

        for key in [
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.mlp.gate_proj.weight",
            "lm_head.weight",
        ] {
            let (weight, loc) = single_weights
                .linear_located(key)
                .expect("BF16 projection resolves");
            match (weight, loc) {
                (LinearWeight::Bf16 { shape, weight }, LinearLocation::Bf16(tloc)) => {
                    assert_eq!(shape, (2, 64));
                    assert_eq!(weight.bytes.len(), 256);
                    assert_eq!(tloc.len, 256);
                }
                other => panic!("expected Bf16 for {key}, got {other:?}"),
            }
        }
        let single_bf16_id = single_weights.weight_identity();

        // Compare `weight_identity` against a quantized config over the exact same shard bytes.
        let quant_config = json!({
            "quantization": {"mode": "affine", "bits": 4, "group_size": 64}
        });
        std::fs::write(single_dir.join("config.json"), quant_config.to_string()).unwrap();
        let quant_weights = Weights::open(&single_dir).expect("reopen with affine config");
        assert_ne!(
            single_bf16_id,
            quant_weights.weight_identity(),
            "unquantized BF16 identity must differ from quantized identity"
        );
        let _ = std::fs::remove_dir_all(&single_dir);

        // 2. Sharded pure HF BF16 (`model.safetensors.index.json`, explicit `"quantization_config": null`).
        let sharded_dir = make_temp_dir("hf-bf16-sharded");
        let shard1 = "model-00001-of-00002.safetensors";
        let shard2 = "model-00002-of-00002.safetensors";
        let header1 = json!({
            "model.language_model.embed_tokens.weight": {"dtype": "BF16", "shape": [2, 64], "data_offsets": [0, 256]},
            "model.language_model.layers.0.mlp.gate_proj.weight": {"dtype": "BF16", "shape": [2, 64], "data_offsets": [256, 512]}
        });
        let header2 = json!({
            "lm_head.weight": {"dtype": "BF16", "shape": [2, 64], "data_offsets": [0, 256]}
        });
        write_raw_shard(&sharded_dir.join(shard1), &header1, &payload[..512]);
        write_raw_shard(&sharded_dir.join(shard2), &header2, &payload[528..784]);
        let hf_index = json!({
            "metadata": {"total_size": 768},
            "weight_map": {
                "model.language_model.embed_tokens.weight": shard1,
                "model.language_model.layers.0.mlp.gate_proj.weight": shard1,
                "lm_head.weight": shard2
            }
        });
        std::fs::write(
            sharded_dir.join("model.safetensors.index.json"),
            hf_index.to_string(),
        )
        .unwrap();
        let sharded_config = json!({
            "torch_dtype": "bfloat16",
            "quantization_config": null
        });
        std::fs::write(sharded_dir.join("config.json"), sharded_config.to_string()).unwrap();

        let sharded_weights = Weights::open(&sharded_dir).expect("sharded HF BF16 opens");
        assert!(sharded_weights
            .index()
            .metadata
            .quantization
            .is_unquantized_bf16());
        let (lm_head, lm_loc) = sharded_weights
            .linear_located("lm_head.weight")
            .expect("sharded lm_head resolves as BF16");
        assert!(matches!(lm_head, LinearWeight::Bf16 { shape: (2, 64), .. }));
        assert!(matches!(lm_loc, LinearLocation::Bf16(loc) if loc.shard_index == 1));
        assert!(!sharded_weights.weight_identity().is_empty());

        // Sharded unquantized config paired with `.scales` companion must fail.
        let bad_hf_index = json!({
            "metadata": {"total_size": 768},
            "weight_map": {
                "model.language_model.embed_tokens.weight": shard1,
                "model.language_model.embed_tokens.scales": shard1
            }
        });
        std::fs::write(
            sharded_dir.join("model.safetensors.index.json"),
            bad_hf_index.to_string(),
        )
        .unwrap();
        assert!(matches!(
            Weights::open(&sharded_dir),
            Err(super::WeightsError::UnsupportedQuantization(_))
        ));
        let _ = std::fs::remove_dir_all(&sharded_dir);
    }

    #[test]
    fn q5_base_and_q5_dynamic_mixed_overrides_validate_10_u32_per_group() {
        use super::{LinearLocation, LinearWeight, QuantBits};
        use serde_json::json;

        // Logical shape [2, 128] (2 groups of 64):
        // - Q5 packed: [2, 20] U32 = 160B (10 u32 / 40B per 64-weight group), scales/biases: [2, 2] BF16 = 8B each
        // - Q6 packed: [2, 24] U32 = 192B, scales/biases: [2, 2] BF16 = 8B each
        // - Q8 packed: [2, 32] U32 = 256B, scales/biases: [2, 2] BF16 = 8B each
        // - BF16 dense: [2, 128] BF16 = 512B
        // - Bad Q5 width [2, 16] U32 = 128B (Q4 width, NOT a multiple of 10 u32/group)
        // - Bad Q5 width [2, 15] U32 = 120B (not a multiple of 10 u32/group)
        let header = json!({
            "language_model.model.layers.0.mlp.gate_proj.weight": {"dtype": "U32", "shape": [2, 20], "data_offsets": [0, 160]},
            "language_model.model.layers.0.mlp.gate_proj.scales": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [160, 168]},
            "language_model.model.layers.0.mlp.gate_proj.biases": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [168, 176]},
            "language_model.model.layers.0.mlp.down_proj.weight": {"dtype": "U32", "shape": [2, 24], "data_offsets": [176, 368]},
            "language_model.model.layers.0.mlp.down_proj.scales": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [368, 376]},
            "language_model.model.layers.0.mlp.down_proj.biases": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [376, 384]},
            "language_model.model.embed_tokens.weight": {"dtype": "U32", "shape": [2, 32], "data_offsets": [384, 640]},
            "language_model.model.embed_tokens.scales": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [640, 648]},
            "language_model.model.embed_tokens.biases": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [648, 656]},
            "language_model.model.layers.0.linear_attn.in_proj_a.weight": {"dtype": "BF16", "shape": [2, 128], "data_offsets": [656, 1168]},
            "language_model.model.layers.0.bad_q4_width.weight": {"dtype": "U32", "shape": [2, 16], "data_offsets": [0, 128]},
            "language_model.model.layers.0.bad_q4_width.scales": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [160, 168]},
            "language_model.model.layers.0.bad_q4_width.biases": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [168, 176]},
            "language_model.model.layers.0.bad_odd_width.weight": {"dtype": "U32", "shape": [2, 15], "data_offsets": [0, 120]},
            "language_model.model.layers.0.bad_odd_width.scales": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [160, 168]},
            "language_model.model.layers.0.bad_odd_width.biases": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [168, 176]}
        });
        let payload = vec![0x5Au8; 1168];

        // 1. `q5-dynamic` checkpoint: base Q5 with Q6, Q8, and BF16 overrides.
        let q5_dir = make_temp_dir("q5-dynamic");
        write_raw_shard(&q5_dir.join("model.safetensors"), &header, &payload);
        let q5_config = json!({
            "quantization": {
                "mode": "affine",
                "bits": 5,
                "group_size": 64,
                "language_model.model.embed_tokens": {"bits": 8, "group_size": 64},
                "language_model.model.layers.0.mlp.down_proj": {"bits": 6, "group_size": 64},
                "language_model.model.layers.0.linear_attn.in_proj_a": false
            }
        });
        std::fs::write(q5_dir.join("config.json"), q5_config.to_string()).unwrap();

        let weights = Weights::open(&q5_dir).expect("q5-dynamic checkpoint opens");
        assert_eq!(QuantBits::from_u32(5), Some(QuantBits::Q5));
        assert_eq!(QuantBits::Q5.bits(), 5);
        assert_eq!(QuantBits::Q5.words_per_group(), 10);

        match weights
            .linear_located("model.language_model.layers.0.mlp.gate_proj.weight")
            .expect("base Q5 gate_proj resolves")
        {
            (LinearWeight::Quantized(q), LinearLocation::Quantized(loc)) => {
                assert_eq!(q.bits, QuantBits::Q5);
                assert_eq!(q.shape, (2, 128));
                assert_eq!(q.packed.shape, &[2, 20]);
                assert_eq!(loc.packed.len, 160);
            }
            other => panic!("expected Q5 gate_proj, got {other:?}"),
        }
        match weights
            .linear("model.language_model.layers.0.mlp.down_proj.weight")
            .unwrap()
        {
            LinearWeight::Quantized(q) => {
                assert_eq!(q.bits, QuantBits::Q6);
                assert_eq!(q.shape, (2, 128));
            }
            other => panic!("expected Q6 down_proj, got {other:?}"),
        }
        match weights
            .linear("model.language_model.embed_tokens.weight")
            .unwrap()
        {
            LinearWeight::Quantized(q) => {
                assert_eq!(q.bits, QuantBits::Q8);
                assert_eq!(q.shape, (2, 128));
            }
            other => panic!("expected Q8 embed_tokens, got {other:?}"),
        }
        match weights
            .linear("model.language_model.layers.0.linear_attn.in_proj_a.weight")
            .unwrap()
        {
            LinearWeight::Bf16 { shape, .. } => assert_eq!(shape, (2, 128)),
            other => panic!("expected BF16 in_proj_a, got {other:?}"),
        }

        // Wrong packed widths under Q5 must fail fast with ShapeDisagreement.
        for bad_key in [
            "model.language_model.layers.0.bad_q4_width.weight",
            "model.language_model.layers.0.bad_odd_width.weight",
        ] {
            assert!(
                matches!(
                    weights.linear(bad_key),
                    Err(super::WeightsError::ShapeDisagreement { .. })
                ),
                "{bad_key} must fail Q5 packed width check"
            );
        }

        // 2. Q4 base with Q5 per-module override.
        let q4_base_q5_ov = json!({
            "quantization": {
                "mode": "affine",
                "bits": 4,
                "group_size": 64,
                "language_model.model.layers.0.mlp.gate_proj": {"bits": 5, "group_size": 64}
            }
        });
        std::fs::write(q5_dir.join("config.json"), q4_base_q5_ov.to_string()).unwrap();
        let weights_ov = Weights::open(&q5_dir).expect("Q4 base with Q5 override opens");
        match weights_ov
            .linear("model.language_model.layers.0.mlp.gate_proj.weight")
            .unwrap()
        {
            LinearWeight::Quantized(q) => {
                assert_eq!(q.bits, QuantBits::Q5);
                assert_eq!(q.shape, (2, 128));
            }
            other => panic!("expected Q5 override gate_proj, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&q5_dir);
    }

    #[test]
    fn mixed_precision_mlx_and_genie_loaders_resolve_q4_q6_q8_bf16_and_track_identity() {
        use super::{LinearWeight, QuantBits};
        use serde_json::json;

        // Logical shape [2, 64] for each module:
        // - Q4 packed: [2, 8] U32 = 64B, scales/biases: [2, 1] BF16 = 4B each
        // - Q6 packed: [2, 12] U32 = 96B, scales/biases: [2, 1] BF16 = 4B each
        // - Q8 packed: [2, 16] U32 = 128B, scales/biases: [2, 1] BF16 = 4B each
        // - BF16 dense: [2, 64] BF16 = 256B
        let header = json!({
            "language_model.model.embed_tokens.weight": {"dtype": "U32", "shape": [2, 16], "data_offsets": [0, 128]},
            "language_model.model.embed_tokens.scales": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [128, 132]},
            "language_model.model.embed_tokens.biases": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [132, 136]},
            "language_model.lm_head.weight": {"dtype": "U32", "shape": [2, 12], "data_offsets": [136, 232]},
            "language_model.lm_head.scales": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [232, 236]},
            "language_model.lm_head.biases": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [236, 240]},
            "language_model.model.layers.0.mlp.gate_proj.weight": {"dtype": "U32", "shape": [2, 8], "data_offsets": [240, 304]},
            "language_model.model.layers.0.mlp.gate_proj.scales": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [304, 308]},
            "language_model.model.layers.0.mlp.gate_proj.biases": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [308, 312]},
            "language_model.model.layers.0.mlp.down_proj.weight": {"dtype": "U32", "shape": [2, 12], "data_offsets": [312, 408]},
            "language_model.model.layers.0.mlp.down_proj.scales": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [408, 412]},
            "language_model.model.layers.0.mlp.down_proj.biases": {"dtype": "BF16", "shape": [2, 1], "data_offsets": [412, 416]},
            "language_model.model.layers.0.linear_attn.in_proj_a.weight": {"dtype": "BF16", "shape": [2, 64], "data_offsets": [416, 672]},
            "language_model.model.layers.0.linear_attn.in_proj_b.weight": {"dtype": "BF16", "shape": [2, 64], "data_offsets": [672, 928]}
        });
        let payload = vec![0xA5u8; 928];

        // 1. MLX single-file checkpoint with mixed overrides (`8`, `6`, `false`, plus implicit BF16 lacking scales/biases).
        let mlx_dir = make_temp_dir("mlx-mixed");
        write_raw_shard(&mlx_dir.join("model.safetensors"), &header, &payload);
        let mlx_config = json!({
            "quantization": {
                "mode": "affine",
                "bits": 4,
                "group_size": 64,
                "language_model.model.embed_tokens": {"bits": 8, "group_size": 64},
                "language_model.lm_head": {"bits": 6, "group_size": 64},
                "model.language_model.layers.0.mlp.down_proj": {"bits": 6, "group_size": 64},
                "language_model.model.layers.0.linear_attn.in_proj_a": false
            }
        });
        std::fs::write(mlx_dir.join("config.json"), mlx_config.to_string()).unwrap();

        let weights = Weights::open(&mlx_dir).expect("mixed MLX checkpoint opens");
        match weights
            .linear("model.language_model.embed_tokens.weight")
            .unwrap()
        {
            LinearWeight::Quantized(q) => {
                assert_eq!(q.bits, QuantBits::Q8);
                assert_eq!(q.shape, (2, 64));
            }
            other => panic!("expected Q8 embed_tokens, got {other:?}"),
        }
        match weights.linear("lm_head.weight").unwrap() {
            LinearWeight::Quantized(q) => {
                assert_eq!(q.bits, QuantBits::Q6);
                assert_eq!(q.shape, (2, 64));
            }
            other => panic!("expected Q6 lm_head, got {other:?}"),
        }
        match weights
            .linear("model.language_model.layers.0.mlp.gate_proj.weight")
            .unwrap()
        {
            LinearWeight::Quantized(q) => {
                assert_eq!(q.bits, QuantBits::Q4);
                assert_eq!(q.shape, (2, 64));
            }
            other => panic!("expected Q4 gate_proj, got {other:?}"),
        }
        match weights
            .linear("model.language_model.layers.0.mlp.down_proj.weight")
            .unwrap()
        {
            LinearWeight::Quantized(q) => {
                assert_eq!(q.bits, QuantBits::Q6);
                assert_eq!(q.shape, (2, 64));
            }
            other => panic!("expected Q6 down_proj, got {other:?}"),
        }
        for bf16_key in [
            "model.language_model.layers.0.linear_attn.in_proj_a.weight",
            "model.language_model.layers.0.linear_attn.in_proj_b.weight",
        ] {
            match weights.linear(bf16_key).unwrap() {
                LinearWeight::Bf16 { shape, .. } => assert_eq!(shape, (2, 64)),
                other => panic!("expected BF16 for {bf16_key}, got {other:?}"),
            }
        }
        let id_before = weights.weight_identity();

        // Changing an override in `config.json` with identical shard bytes MUST change `weight_identity`.
        let mlx_config_alt = json!({
            "quantization": {
                "mode": "affine",
                "bits": 4,
                "group_size": 64,
                "language_model.model.embed_tokens": {"bits": 6, "group_size": 64},
                "language_model.lm_head": {"bits": 6, "group_size": 64},
                "model.language_model.layers.0.mlp.down_proj": {"bits": 6, "group_size": 64},
                "language_model.model.layers.0.linear_attn.in_proj_a": false
            }
        });
        std::fs::write(mlx_dir.join("config.json"), mlx_config_alt.to_string()).unwrap();
        let weights_alt = Weights::open(&mlx_dir).expect("reopen with changed override");
        assert_ne!(
            id_before,
            weights_alt.weight_identity(),
            "weight_identity must include quantization overrides"
        );
        // And packed shape [2, 16] under a 6-bit override must fail fast with ShapeDisagreement!
        assert!(matches!(
            weights_alt.linear("model.language_model.embed_tokens.weight"),
            Err(super::WeightsError::ShapeDisagreement { .. })
        ));
        let _ = std::fs::remove_dir_all(&mlx_dir);

        // 2. Genie `index.json` with `metadata.quantization.overrides` + invalid override rejection.
        let genie_dir = make_temp_dir("genie-mixed");
        let shard_name = "model-00001-of-00001.safetensors";
        write_raw_shard(&genie_dir.join(shard_name), &header, &payload);
        let mut weight_map = std::collections::BTreeMap::new();
        for k in header.as_object().unwrap().keys() {
            weight_map.insert(k.clone(), shard_name.to_string());
        }
        let genie_index = json!({
            "metadata": {
                "total_size": 928,
                "quantization": {
                    "mode": "affine",
                    "bits": 4,
                    "group_size": 64,
                    "overrides": {
                        "model.language_model.embed_tokens": {"bits": 8, "group_size": 64},
                        "lm_head": {"bits": 6, "group_size": 64, "mode": "affine"},
                        "model.language_model.layers.0.mlp": {"bits": 6, "group_size": 64},
                        "model.language_model.layers.0.mlp.gate_proj": {"bits": 4, "group_size": 64},
                        "model.language_model.layers.0.linear_attn.in_proj_a": false
                    }
                }
            },
            "weight_map": weight_map
        });
        std::fs::write(genie_dir.join("index.json"), genie_index.to_string()).unwrap();
        let g_weights = Weights::open(&genie_dir).expect("Genie mixed index opens");
        match g_weights
            .linear("model.language_model.layers.0.mlp.down_proj.weight")
            .unwrap()
        {
            LinearWeight::Quantized(q) => assert_eq!(q.bits, QuantBits::Q6),
            other => panic!("expected ancestor prefix override Q6, got {other:?}"),
        }
        match g_weights
            .linear("model.language_model.layers.0.mlp.gate_proj.weight")
            .unwrap()
        {
            LinearWeight::Quantized(q) => assert_eq!(q.bits, QuantBits::Q4),
            other => {
                panic!("expected specific child override Q4 to win over prefix Q6, got {other:?}")
            }
        }

        // Invalid bit width (`bits = 3`) in Genie `index.json` overrides must fail with UnsupportedQuantization.
        let bad_genie_index = json!({
            "metadata": {
                "quantization": {
                    "mode": "affine",
                    "bits": 4,
                    "group_size": 64,
                    "overrides": {
                        "lm_head": {"bits": 3, "group_size": 64}
                    }
                }
            },
            "weight_map": weight_map
        });
        std::fs::write(genie_dir.join("index.json"), bad_genie_index.to_string()).unwrap();
        assert!(matches!(
            Weights::open(&genie_dir),
            Err(super::WeightsError::UnsupportedQuantization(_))
        ));
        let _ = std::fs::remove_dir_all(&genie_dir);
    }

    #[test]
    fn has_mtp_weights_requires_all_fifteen_keys_and_skips_uzu() {
        use serde_json::json;
        let dir = std::env::temp_dir().join(format!(
            "genie-mtp-probe-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        // Missing index -> false.
        assert!(!Weights::has_mtp_weights(&dir));

        // Partial MTP keys (missing mtp.norm.weight) -> false.
        let mut map = serde_json::Map::new();
        for key in &Weights::MTP_REQUIRED_WEIGHTS[..Weights::MTP_REQUIRED_WEIGHTS.len() - 1] {
            map.insert(
                (*key).to_string(),
                json!("model-00001-of-00001.safetensors"),
            );
        }
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            json!({ "weight_map": map }).to_string(),
        )
        .unwrap();
        assert!(!Weights::has_mtp_weights(&dir));

        // Complete 15-key MTP head -> true.
        map.insert(
            Weights::MTP_REQUIRED_WEIGHTS[Weights::MTP_REQUIRED_WEIGHTS.len() - 1].to_string(),
            json!("model-00001-of-00001.safetensors"),
        );
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            json!({ "weight_map": map }).to_string(),
        )
        .unwrap();
        assert!(Weights::has_mtp_weights(&dir));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn norm_weight_centering_warning_detects_contradictory_norms_only() {
        use serde_json::json;

        let bf16_bytes = |vals: &[f32]| -> Vec<u8> {
            vals.iter()
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect()
        };

        // Helper to write a 3-layer checkpoint with chosen conv1d shape and norm fill value.
        let build_case = |tag: &str, conv_shape: [usize; 3], norm_val: f32| -> Weights {
            let root = make_temp_dir(tag);
            let conv = vec![0u8; 16];
            let norm = bf16_bytes(&[norm_val; 4]);
            let mut payload = Vec::new();
            let mut header = serde_json::Map::new();
            let mut push_tensor = |name: &str, shape: serde_json::Value, bytes: &[u8]| {
                let start = payload.len();
                payload.extend_from_slice(bytes);
                let end = payload.len();
                header.insert(
                    name.to_string(),
                    json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, end]}),
                );
            };
            push_tensor(
                "model.layers.0.linear_attn.conv1d.weight",
                json!(conv_shape),
                &conv,
            );
            for layer_idx in 0..3 {
                push_tensor(
                    &format!("model.layers.{layer_idx}.input_layernorm.weight"),
                    json!([4]),
                    &norm,
                );
                push_tensor(
                    &format!("model.layers.{layer_idx}.post_attention_layernorm.weight"),
                    json!([4]),
                    &norm,
                );
            }
            push_tensor("model.norm.weight", json!([4]), &norm);
            write_raw_shard(
                &root.join("model.safetensors"),
                &serde_json::Value::Object(header),
                &payload,
            );
            std::fs::write(root.join("config.json"), "{}").unwrap();
            let weights = Weights::open(&root).expect("synthetic checkpoint opens");
            let _ = std::fs::remove_dir_all(&root);
            weights
        };

        // Consistent zero-centered: conv1d [2, 1, 4] + norms around 0.0 -> no warning.
        let zero_ok = build_case("norm-warn-zero-ok", [2, 1, 4], 0.05);
        assert_eq!(
            zero_ok.norm_weight_centering(),
            super::NormWeightCentering::ZeroCentered
        );
        assert_eq!(zero_ok.norm_weight_centering_warning(3), None);

        // Contradictory zero-centered: conv1d [2, 1, 4] + norms already ~1.0 -> warns.
        let zero_bad = build_case("norm-warn-zero-bad", [2, 1, 4], 1.05);
        assert_eq!(
            zero_bad.norm_weight_centering(),
            super::NormWeightCentering::ZeroCentered
        );
        let warn = zero_bad
            .norm_weight_centering_warning(3)
            .expect("contradictory pre-shifted weights must warn");
        assert!(warn.starts_with("genie: warning: qwen3_5:"), "got: {warn}");

        // Consistent one-centered: conv1d [2, 4, 1] + norms around 1.0 -> no warning.
        let one_ok = build_case("norm-warn-one-ok", [2, 4, 1], 1.05);
        assert_eq!(
            one_ok.norm_weight_centering(),
            super::NormWeightCentering::OneCentered
        );
        assert_eq!(one_ok.norm_weight_centering_warning(3), None);

        // Contradictory one-centered: conv1d [2, 4, 1] + norms around 0.0 -> warns.
        let one_bad = build_case("norm-warn-one-bad", [2, 4, 1], 0.02);
        assert_eq!(
            one_bad.norm_weight_centering(),
            super::NormWeightCentering::OneCentered
        );
        let warn = one_bad
            .norm_weight_centering_warning(3)
            .expect("contradictory zero-centered weights must warn");
        assert!(warn.starts_with("genie: warning: qwen3_5:"), "got: {warn}");
    }
}
