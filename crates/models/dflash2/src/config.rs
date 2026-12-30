//! The drafter's `config.json`, and the geometry derived from it.
//!
//! Every number this module exposes comes from the checkpoint's own
//! configuration. Nothing is inferred from a fixture, from a parameter count, or
//! from a producer's restatement of a value. A sibling drafter with different
//! layer counts, a different block size or shapes that do not divide the
//! quantization block is expected to load through this same code.

use std::collections::BTreeSet;
use std::fmt;
use std::path::Path;

/// The suffix a checkpoint uses for the block-scale tensor of a quantized
/// weight. The value stored under it is already inverted; see
/// [`crate::quant`].
pub const SCALE_SUFFIX: &str = ".weight_scale_inv";

/// The leaf a checkpoint appends to an ordinary weight name.
pub(crate) const TENSOR_LEAF: &str = ".weight";

/// The scale element format this crate can read. The configuration names it.
const SCALE_FORMAT_FLOAT: &str = "float";

/// The quantized weight format this crate can read.
const QUANT_FORMAT_E4M3: &str = "e4m3";

/// The quantization method this crate can read.
const QUANT_METHOD_FP8: &str = "fp8";

/// The configuration field naming each quantization block edge, so an error
/// names the field the caller would edit.
const BLOCK_EDGE_FIELDS: [&str; 2] = [
    "quantization_config.weight_block_size[0]",
    "quantization_config.weight_block_size[1]",
];

/// The `config.json` shape this crate reads.
///
/// Unknown fields are ignored on purpose: a checkpoint carries many more keys
/// than the front end needs, and refusing them would tie the loader to one
/// producer's revision.
#[derive(Debug, serde::Deserialize)]
struct RawConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    #[serde(default)]
    num_target_layers: Option<usize>,
    vocab_size: usize,
    is_causal: bool,
    #[serde(default)]
    sliding_window: Option<usize>,
    /// The query head count, which the projections' width is checked against.
    #[serde(default)]
    num_attention_heads: Option<usize>,
    /// The key-value head count, which the projections' width is checked
    /// against.
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    /// The rotary embedding as an object, as the drafter's own checkpoint
    /// states it.
    #[serde(default)]
    rope_parameters: Option<RawRope>,
    /// The rotary embedding as the target's older flat fields. A checkpoint
    /// that predates the object form states it this way instead, and both are
    /// read because neither is assumed.
    #[serde(default)]
    rope_theta: Option<f32>,
    /// Optional per-layer attention type (`"sliding_attention"` or `"full_attention"`).
    /// When absent, all layers default to sliding-window attention.
    #[serde(default)]
    layer_types: Option<Vec<String>>,
    /// Optional 0-based layer indices that omit rotary embeddings (NoPE).
    #[serde(default)]
    no_rope_layers: Option<Vec<usize>>,
    /// Optional target hidden-state tap mode (`"block_readout"` or `"default"`).
    #[serde(default)]
    tap_mode: Option<String>,
    dflash_config: RawDflashConfig,
    /// Optional FP8 blockwise quantization config. Absent on unquantized BF16
    /// DFlash2 checkpoints, which Genie quantizes selectively on load.
    #[serde(default)]
    quantization_config: Option<RawQuantizationConfig>,
    /// Scoring/scaling keys that the drafter front end does not apply.
    #[serde(flatten)]
    unsupported: RawUnsupportedScoringKeys,
    /// Top-level `final_logit_softcapping` is unsupported (only `dflash_config.final_logit_softcapping` is applied).
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
    /// Top-level `selector_softcap_mode` is unsupported (only `dflash_config.selector_softcap_mode` is applied).
    #[serde(default)]
    selector_softcap_mode: Option<String>,
}

/// Shared fail-closed scoring/scaling keys unsupported at both top level and
/// inside `dflash_config`. Keeping a single struct prevents key drift between
/// `RawConfig` and `RawDflashConfig`.
#[derive(Debug, Default, serde::Deserialize)]
struct RawUnsupportedScoringKeys {
    #[serde(default)]
    output_multiplier: Option<f32>,
    #[serde(default)]
    logit_scale: Option<f32>,
    #[serde(default)]
    attn_logit_softcapping: Option<f32>,
    #[serde(default)]
    attention_logit_softcapping: Option<f32>,
    #[serde(default)]
    qk_scale_factor: Option<f32>,
    #[serde(default)]
    embedding_scale: Option<f32>,
    #[serde(default)]
    embed_scale: Option<f32>,
    #[serde(default)]
    output_scale: Option<f32>,
    #[serde(default)]
    scale_embeddings: Option<bool>,
    #[serde(default)]
    embedding_norm: Option<bool>,
    #[serde(default)]
    draft_embedding_norm: Option<bool>,
}

impl RawUnsupportedScoringKeys {
    fn validate(&self, nested: bool) -> Result<(), ConfigError> {
        let (
            f_out_mul,
            f_logit_scale,
            f_qk_scale,
            f_emb_scale,
            f_embed_scale,
            f_out_scale,
            f_attn_cap,
            f_attention_cap,
            f_scale_emb,
            f_emb_norm,
            f_draft_emb_norm,
        ) = if nested {
            (
                "dflash_config.output_multiplier",
                "dflash_config.logit_scale",
                "dflash_config.qk_scale_factor",
                "dflash_config.embedding_scale",
                "dflash_config.embed_scale",
                "dflash_config.output_scale",
                "dflash_config.attn_logit_softcapping",
                "dflash_config.attention_logit_softcapping",
                "dflash_config.scale_embeddings",
                "dflash_config.embedding_norm",
                "dflash_config.draft_embedding_norm",
            )
        } else {
            (
                "output_multiplier",
                "logit_scale",
                "qk_scale_factor",
                "embedding_scale",
                "embed_scale",
                "output_scale",
                "attn_logit_softcapping",
                "attention_logit_softcapping",
                "scale_embeddings",
                "embedding_norm",
                "draft_embedding_norm",
            )
        };
        reject_non_unit_scale(f_out_mul, self.output_multiplier)?;
        reject_non_unit_scale(f_logit_scale, self.logit_scale)?;
        reject_non_unit_scale(f_qk_scale, self.qk_scale_factor)?;
        reject_non_unit_scale(f_emb_scale, self.embedding_scale)?;
        reject_non_unit_scale(f_embed_scale, self.embed_scale)?;
        reject_non_unit_scale(f_out_scale, self.output_scale)?;
        reject_unsupported_option(f_attn_cap, self.attn_logit_softcapping)?;
        reject_unsupported_option(f_attention_cap, self.attention_logit_softcapping)?;
        reject_unsupported_flag(f_scale_emb, self.scale_embeddings)?;
        reject_unsupported_flag(f_emb_norm, self.embedding_norm)?;
        reject_unsupported_flag(f_draft_emb_norm, self.draft_embedding_norm)?;
        Ok(())
    }
}

/// The rotary embedding the drafter's own layers use.
///
/// The angle base is the only value the drafter needs: the rotation is applied
/// at the head dimension the projections imply, so the pair count is derived
/// rather than configured. The type names which rotation the kernel applies and
/// is checked rather than ignored.
#[derive(Debug, serde::Deserialize)]
struct RawRope {
    rope_theta: f32,
    #[serde(default = "default_rope_type")]
    rope_type: String,
}

/// The rotary embedding type a checkpoint that omits `rope_type` means.
fn default_rope_type() -> String {
    "default".to_string()
}

/// The rotary embedding type this front end implements: the plain rotation,
/// with no scaling of the angle positions.
const ROPE_TYPE_DEFAULT: &str = "default";

/// Per-layer attention window mode for a DFlash2 drafter layer.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DflashLayerType {
    /// Fixed `sliding_window` ring-buffer attention (existing default).
    #[default]
    SlidingAttention,
    /// Full-context linear attention bounded by active `max_context` rather than `sliding_window`.
    FullAttention,
}

/// How the target model taps hidden states for the drafter's capture projection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DflashTapMode {
    /// Standard per-layer residual-stream tap (`default` / omitted).
    #[default]
    Default,
    /// Block-readout tap mode (`"block_readout"`, e.g. wide-residual targets).
    BlockReadout,
}

/// How `final_logit_softcapping` is ordered relative to pairwise edge scores.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SelectorSoftcapMode {
    /// Softcap unary logits before adding pairwise codebook correction (`default`).
    #[default]
    BeforeCorrection,
    /// Add pairwise codebook correction first, then softcap combined scores (`after_correction`).
    AfterCorrection,
}

#[derive(Debug, serde::Deserialize)]
struct RawDflashConfig {
    block_size: usize,
    conv_group_size: usize,
    conv_kernel_size: usize,
    selector_rank: usize,
    selector_top_k: usize,
    target_layer_ids: Vec<usize>,
    #[serde(default)]
    num_target_layers: Option<usize>,
    /// The token a draft proposal is filled with, beside the other block
    /// geometry the drafter's own section carries.
    #[serde(default)]
    mask_token_id: Option<u32>,
    /// Optional tanh softcap scale applied to draft selector scores.
    #[serde(default)]
    final_logit_softcapping: Option<f32>,
    /// Optional ordering of `final_logit_softcapping` (`before_correction` vs `after_correction`).
    #[serde(default)]
    selector_softcap_mode: Option<String>,
    /// Optional per-layer attention type override inside `dflash_config`.
    #[serde(default)]
    layer_types: Option<Vec<String>>,
    /// Optional 0-based layer indices that omit rotary embeddings inside `dflash_config`.
    #[serde(default)]
    no_rope_layers: Option<Vec<usize>>,
    /// Optional target hidden-state tap mode (`"block_readout"` or `"default"`).
    #[serde(default)]
    tap_mode: Option<String>,
    /// Unsupported scoring/scaling keys inside `dflash_config`, parsed so
    /// non-trivial values fail closed instead of being silently ignored.
    #[serde(flatten)]
    unsupported: RawUnsupportedScoringKeys,
}

#[derive(Debug, serde::Deserialize)]
struct RawQuantizationConfig {
    fmt: String,
    quant_method: String,
    scale_fmt: String,
    weight_block_size: Vec<usize>,
    modules_to_not_convert: Vec<String>,
}

/// How the checkpoint's quantized weights are stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Quantization {
    /// The quantization block's edge length along each dimension of a weight.
    pub weight_block_size: [usize; 2],
    /// Modules the producer kept out of quantization, in the checkpoint's own
    /// order. A tensor belonging to one of these must not be quantized.
    pub retained_modules: Vec<String>,
}

impl Quantization {
    /// Whether the checkpoint on disk is unquantized BF16 (no `quantization_config`).
    pub fn is_unquantized(&self) -> bool {
        self.weight_block_size == [0, 0]
    }

    /// The scale grid a weight of `shape` is covered by.
    ///
    /// The grid is `ceil(dim / block)` per dimension, so a shape whose edge is
    /// not a multiple of the block still gets a full trailing tile; that tile is
    /// partially outside the weight and is bounds-checked at read time rather
    /// than refused here.
    pub fn grid_for(&self, shape: &[usize]) -> Vec<usize> {
        shape
            .iter()
            .zip(self.weight_block_size)
            .map(|(dim, block)| dim.div_ceil(block))
            .collect()
    }

    /// Whether a tensor name belongs to a module the producer retained.
    pub fn retains(&self, tensor: &str) -> bool {
        self.retained_modules
            .iter()
            .any(|module| tensor_matches_module(tensor, module))
    }
}

/// The validated drafter geometry.
///
/// Equality is `PartialEq` only: `rope_theta` is a float, so the type does not
/// implement `Eq`.
#[derive(Debug, Clone, PartialEq)]
pub struct DflashConfig {
    /// The **total** number of noisy rows in a block: one anchor plus at most
    /// `block_size - 1` proposals. The configuration supplies the count.
    pub block_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    /// The target layers whose hidden state the drafter reads.
    pub target_layer_ids: Vec<usize>,
    pub conv_group_size: usize,
    pub conv_kernel_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_target_layers: usize,
    pub vocab_size: usize,
    /// Whether the drafter's own block is causal. The reference declares it
    /// non-causal; the selector's in-order walk is what keeps a parallel block
    /// self-consistent.
    pub is_causal: bool,
    /// The rotary embedding angle base, from `rope_parameters.rope_theta`.
    pub rope_theta: f32,
    /// The context window a layer's own attention reaches back over, from
    /// `sliding_window`.
    pub sliding_window: usize,
    /// The token a draft proposal is filled with, from `mask_token_id`.
    pub mask_token_id: u32,
    /// The head counts the checkpoint states.
    pub attention_heads: AttentionHeads,
    pub quant: Quantization,
    /// Optional tanh softcapping scale on draft selector scores.
    pub final_logit_softcapping: Option<f32>,
    /// Whether softcapping runs before or after pairwise codebook correction.
    pub selector_softcap_mode: SelectorSoftcapMode,
    /// Optional per-layer attention type (`None` means all layers are `SlidingAttention`).
    pub layer_types: Option<Vec<DflashLayerType>>,
    /// 0-based layer indices that skip rotary positional embeddings (NoPE).
    pub no_rope_layers: Vec<usize>,
    /// Target hidden-state tap mode (`Default` when omitted, `BlockReadout` for `"block_readout"`).
    pub tap_mode: DflashTapMode,
}

/// The query and key-value head counts a checkpoint states.
///
/// They are stated rather than derived here because the projections' widths only
/// give a product; the split into heads needs the count, and a checkpoint that
/// disagrees with its own projections is refused when the geometry is checked
/// rather than by dispatching a kernel with inconsistent numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionHeads {
    /// `num_attention_heads`.
    pub query: usize,
    /// `num_key_value_heads`.
    pub kv: usize,
}

impl DflashConfig {
    /// The rotary embedding type this front end implements.
    ///
    /// The plain rotation is the only one the drafter's kernels compute, so a
    /// checkpoint naming a scaled variant is refused at load rather than being
    /// silently run as the default and producing wrong proposals.
    pub const ROPE_TYPE: &'static str = ROPE_TYPE_DEFAULT;

    /// The number of rotary pairs in one query head, `head_dim / 2`.
    ///
    /// The drafter's rope is a rotation over pairs of neighbouring head
    /// dimensions, so the head dimension has to be even.
    pub fn rope_pairs(&self, head_dim: usize) -> Result<usize, ConfigError> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(ConfigError::Invalid {
                field: "head_dim",
                value: head_dim.to_string(),
                reason: "not a whole number of rotary pairs",
            });
        }
        Ok(head_dim / 2)
    }

    /// The absolute position a block row sits at.
    ///
    /// Row `r` of the block at `position` is `position + r`: the anchor is the
    /// position the block continues from, and each proposal sits one token
    /// after it.
    pub fn row_position(&self, position: u64, row: usize) -> u64 {
        position.saturating_add(row as u64)
    }

    /// The distance a block row keeps from its own layer's context.
    ///
    /// The drafter's ring holds `sliding_window` tokens per KV head, and the
    /// reference wraps a ring write at its own width rather than dropping it,
    /// so the reachable context is one window regardless of how long the block
    /// has been running.
    pub fn context_limit(&self) -> u64 {
        self.sliding_window as u64
    }

    /// Target hidden-state tap mode (`Default` or `BlockReadout`).
    pub fn tap_mode(&self) -> DflashTapMode {
        self.tap_mode
    }

    /// Target layer indices captured by this drafter.
    pub fn target_layer_ids(&self) -> &[usize] {
        &self.target_layer_ids
    }

    /// Mask token ID used to fill draft proposal slots.
    pub fn mask_token_id(&self) -> u32 {
        self.mask_token_id
    }

    /// Whether `layer_idx` applies rotary positional embeddings (`false` for `no_rope_layers`).
    pub fn layer_uses_rope(&self, layer_idx: usize) -> bool {
        layer_idx < self.num_hidden_layers && !self.no_rope_layers.contains(&layer_idx)
    }

    /// Whether `layer_idx` uses active-context-bounded full attention rather than a sliding window.
    pub fn layer_is_full_attention(&self, layer_idx: usize) -> bool {
        self.layer_types
            .as_ref()
            .and_then(|types| types.get(layer_idx))
            .copied()
            == Some(DflashLayerType::FullAttention)
    }

    /// Whether any drafter layer uses full attention.
    pub fn has_full_attention_layers(&self) -> bool {
        self.layer_types
            .as_ref()
            .is_some_and(|types| types.contains(&DflashLayerType::FullAttention))
    }
}

impl DflashConfig {
    /// The number of rows the drafter proposes after the anchor.
    ///
    /// This is `block_size - 1`, derived rather than configured, and it is the
    /// count the target verifies per block together with the anchor.
    pub fn max_proposals(&self) -> usize {
        self.block_size.saturating_sub(1)
    }

    /// The rows the target verifies for one block: the anchor and the proposals.
    pub fn verify_rows(&self) -> usize {
        self.block_size
    }

    /// The scale-grid width a capture projection must have to mix the captured
    /// layers. A projection whose second dimension is not divisible by the
    /// capture count is refused; a divisible one reports the width each
    /// captured layer contributes.
    pub fn capture_width(&self, projection_input: usize) -> Result<usize, ConfigError> {
        let count = self.target_layer_ids.len();
        if !projection_input.is_multiple_of(count) {
            return Err(ConfigError::CaptureWidth {
                projection_input,
                capture_layers: count,
            });
        }
        Ok(projection_input / count)
    }

    /// Validate that this drafter is compatible with a standard non-MTP target
    /// model (`target_num_hidden_layers`, `target_hidden_size`, and
    /// `target_vocab_size`).
    ///
    /// Enforces `id < target_num_hidden_layers` for every ID in
    /// [`Self::target_layer_ids`] (rejecting trailing MTP layers such as
    /// `qwen4exp` `blk.40` on a 40-layer target), `hidden_size ==
    /// target_hidden_size`, `vocab_size == target_vocab_size`, and
    /// `mask_token_id < target_vocab_size`.
    pub fn validate_against_target(
        &self,
        target_num_hidden_layers: usize,
        target_hidden_size: usize,
        target_vocab_size: usize,
    ) -> Result<(), ConfigError> {
        if target_num_hidden_layers == 0 {
            return Err(ConfigError::Invalid {
                field: "target_num_hidden_layers",
                value: "0".to_string(),
                reason: "target must have at least one transformer layer",
            });
        }
        if self.hidden_size != target_hidden_size {
            return Err(ConfigError::TargetMismatch {
                field: "hidden_size",
                drafter_value: self.hidden_size,
                target_value: target_hidden_size,
            });
        }
        if self.vocab_size != target_vocab_size {
            return Err(ConfigError::TargetMismatch {
                field: "vocab_size",
                drafter_value: self.vocab_size,
                target_value: target_vocab_size,
            });
        }
        if (self.mask_token_id as usize) >= target_vocab_size {
            return Err(ConfigError::MaskTokenOutOfRange {
                id: self.mask_token_id,
                vocab_size: target_vocab_size,
            });
        }
        for &id in &self.target_layer_ids {
            if id >= target_num_hidden_layers {
                return Err(ConfigError::CaptureOutOfRange {
                    id,
                    num_target_layers: target_num_hidden_layers,
                });
            }
        }
        Ok(())
    }
}

/// Why a `config.json` could not be used.
#[derive(Debug)]
pub enum ConfigError {
    /// The file could not be read.
    Io {
        path: std::path::PathBuf,
        source: std::io::Error,
    },
    /// The file is not JSON, or a field this front end needs is the wrong type.
    Parse {
        path: std::path::PathBuf,
        message: String,
    },
    /// A field the front end needs is absent.
    Missing {
        path: std::path::PathBuf,
        field: &'static str,
    },
    /// A field is present but is not a value this front end supports. The
    /// message names the value found so the caller can see what was rejected.
    Unsupported { field: &'static str, found: String },
    /// A field is present but not usable, such as a zero that would make a
    /// derived count meaningless.
    Invalid {
        field: &'static str,
        value: String,
        reason: &'static str,
    },
    /// A capture layer id is outside the target the drafter names.
    CaptureOutOfRange { id: usize, num_target_layers: usize },
    /// The same capture layer is listed twice.
    DuplicateCapture { id: usize },
    /// The capture projection's width is not a whole number of captured layers.
    CaptureWidth {
        projection_input: usize,
        capture_layers: usize,
    },
    /// The draft mask token is outside the vocabulary the drafter names.
    MaskTokenOutOfRange { id: u32, vocab_size: usize },
    /// A drafter dimension disagrees with the target model it is paired with.
    TargetMismatch {
        field: &'static str,
        drafter_value: usize,
        target_value: usize,
    },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(formatter, "cannot read {}: {source}", path.display())
            }
            Self::Parse { path, message } => {
                write!(formatter, "{} is not usable: {message}", path.display())
            }
            Self::Missing { path, field } => {
                write!(formatter, "{} has no {field}", path.display())
            }
            Self::Unsupported { field, found } => {
                write!(
                    formatter,
                    "{field} is {found}, which this front end cannot read"
                )
            }
            Self::Invalid {
                field,
                value,
                reason,
            } => {
                write!(formatter, "{field} is {value}, which is {reason}")
            }
            Self::CaptureOutOfRange {
                id,
                num_target_layers,
            } => write!(
                formatter,
                "capture layer {id} is outside the {num_target_layers} layers the drafter targets"
            ),
            Self::DuplicateCapture { id } => {
                write!(formatter, "capture layer {id} is listed twice")
            }
            Self::CaptureWidth {
                projection_input,
                capture_layers,
            } => write!(
                formatter,
                "capture projection mixes {projection_input} values, which is not a whole \
                 number of {capture_layers} captured layers"
            ),
            Self::MaskTokenOutOfRange { id, vocab_size } => write!(
                formatter,
                "draft mask token {id} is outside the {vocab_size} tokens of the vocabulary"
            ),
            Self::TargetMismatch {
                field,
                drafter_value,
                target_value,
            } => write!(
                formatter,
                "drafter {field} ({drafter_value}) disagrees with target {field} ({target_value})"
            ),
        }
    }
}

impl std::error::Error for ConfigError {}

impl From<serde_json::Error> for ConfigError {
    fn from(error: serde_json::Error) -> Self {
        Self::Parse {
            path: std::path::PathBuf::new(),
            message: error.to_string(),
        }
    }
}

/// Read and validate a drafter `config.json`.
///
/// Validation is refused here rather than deferred, because a configuration the
/// front end cannot honour would otherwise surface as a shape error much later
/// and further from its cause.
pub fn read(path: &Path) -> Result<DflashConfig, ConfigError> {
    let text = std::fs::read_to_string(path).map_err(|source| ConfigError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let raw: RawConfig = serde_json::from_str(&text).map_err(|error| ConfigError::Parse {
        path: path.to_path_buf(),
        message: error.to_string(),
    })?;
    DflashConfig::from_raw(raw)
}

impl DflashConfig {
    fn from_raw(raw: RawConfig) -> Result<Self, ConfigError> {
        let dflash = raw.dflash_config;
        let quantization = raw.quantization_config;

        require_positive("block_size", dflash.block_size)?;
        require_positive("selector_rank", dflash.selector_rank)?;
        require_positive("selector_top_k", dflash.selector_top_k)?;
        require_positive("conv_kernel_size", dflash.conv_kernel_size)?;
        require_positive("hidden_size", raw.hidden_size)?;
        require_positive("intermediate_size", raw.intermediate_size)?;
        require_positive("num_hidden_layers", raw.num_hidden_layers)?;
        require_positive("vocab_size", raw.vocab_size)?;
        require_positive("sliding_window", raw.sliding_window.unwrap_or(0))?;
        require_positive("num_attention_heads", raw.num_attention_heads.unwrap_or(0))?;
        require_positive("num_key_value_heads", raw.num_key_value_heads.unwrap_or(0))?;

        // Both rope forms are read: the drafter's own checkpoint states
        // `rope_parameters` as an object, a sibling that predates it states a flat
        // `rope_theta`. Neither is assumed, and a checkpoint that states neither
        // is refused by name rather than run at some default angle base.
        let rope_type = match &raw.rope_parameters {
            Some(rope) => rope.rope_type.clone(),
            None => ROPE_TYPE_DEFAULT.to_string(),
        };
        let rope_theta = match (&raw.rope_parameters, raw.rope_theta) {
            (Some(rope), _) => rope.rope_theta,
            (None, Some(theta)) => theta,
            (None, None) => {
                return Err(ConfigError::Missing {
                    path: std::path::PathBuf::new(),
                    field: "rope_parameters",
                })
            }
        };
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(ConfigError::Invalid {
                field: "rope_parameters.rope_theta",
                value: rope_theta.to_string(),
                reason: "not a positive finite angle base",
            });
        }
        if rope_type != ROPE_TYPE_DEFAULT {
            return Err(ConfigError::Unsupported {
                field: "rope_parameters.rope_type",
                found: rope_type,
            });
        }
        let mask_token_id = dflash.mask_token_id.ok_or(ConfigError::Missing {
            path: std::path::PathBuf::new(),
            field: "dflash_config.mask_token_id",
        })?;
        if mask_token_id as usize >= raw.vocab_size {
            return Err(ConfigError::MaskTokenOutOfRange {
                id: mask_token_id,
                vocab_size: raw.vocab_size,
            });
        }

        let quant = match quantization {
            Some(quantization) => {
                if quantization.fmt != QUANT_FORMAT_E4M3 {
                    return Err(ConfigError::Unsupported {
                        field: "quantization_config.fmt",
                        found: quantization.fmt,
                    });
                }
                if quantization.quant_method != QUANT_METHOD_FP8 {
                    return Err(ConfigError::Unsupported {
                        field: "quantization_config.quant_method",
                        found: quantization.quant_method,
                    });
                }
                if quantization.scale_fmt != SCALE_FORMAT_FLOAT {
                    return Err(ConfigError::Unsupported {
                        field: "quantization_config.scale_fmt",
                        found: quantization.scale_fmt,
                    });
                }
                if quantization.weight_block_size.len() != 2 {
                    return Err(ConfigError::Invalid {
                        field: "quantization_config.weight_block_size",
                        value: format!("{:?}", quantization.weight_block_size),
                        reason: "not a pair of block edges",
                    });
                }
                for (field, edge) in BLOCK_EDGE_FIELDS
                    .iter()
                    .copied()
                    .zip(quantization.weight_block_size.iter().copied())
                {
                    require_positive(field, edge)?;
                }
                Quantization {
                    weight_block_size: [
                        quantization.weight_block_size[0],
                        quantization.weight_block_size[1],
                    ],
                    retained_modules: quantization.modules_to_not_convert,
                }
            }
            None => Quantization {
                weight_block_size: [0, 0],
                retained_modules: Vec::new(),
            },
        };
        // `is_multiple_of(0)` returns false rather than trapping, so a zero
        // group size would otherwise fall through to the check below and be
        // reported as a `hidden_size` that is not a whole number of groups. That
        // would send the caller to edit the wrong field. The group size is
        // refused here instead, by name.
        require_positive("conv_group_size", dflash.conv_group_size)?;
        if !raw.hidden_size.is_multiple_of(dflash.conv_group_size) {
            return Err(ConfigError::Invalid {
                field: "hidden_size",
                value: raw.hidden_size.to_string(),
                reason: "not a whole number of conv groups",
            });
        }
        if dflash.target_layer_ids.is_empty() {
            return Err(ConfigError::Invalid {
                field: "target_layer_ids",
                value: "[]".to_string(),
                reason: "empty, so nothing would be captured",
            });
        }
        let num_target_layers = match raw.num_target_layers.or(dflash.num_target_layers) {
            Some(explicit) => {
                require_positive("num_target_layers", explicit)?;
                explicit
            }
            None => dflash
                .target_layer_ids
                .iter()
                .copied()
                .max()
                .expect("target_layer_ids was checked to be non-empty")
                .saturating_add(1),
        };

        if let Some(cap) = dflash.final_logit_softcapping {
            if !cap.is_finite() || cap <= 0.0 {
                return Err(ConfigError::Invalid {
                    field: "dflash_config.final_logit_softcapping",
                    value: cap.to_string(),
                    reason: "must be finite and greater than zero",
                });
            }
        }
        let selector_softcap_mode = match dflash.selector_softcap_mode.as_deref() {
            None | Some("before_correction") => SelectorSoftcapMode::BeforeCorrection,
            Some("after_correction") => SelectorSoftcapMode::AfterCorrection,
            Some(other) => {
                return Err(ConfigError::Unsupported {
                    field: "dflash_config.selector_softcap_mode",
                    found: other.to_string(),
                });
            }
        };

        let parse_layer_types = |raw_types: Vec<String>,
                                 field: &'static str|
         -> Result<Vec<DflashLayerType>, ConfigError> {
            if raw_types.len() != raw.num_hidden_layers {
                return Err(ConfigError::Invalid {
                    field,
                    value: format!("length {}", raw_types.len()),
                    reason: "does not match num_hidden_layers",
                });
            }
            let mut parsed = Vec::with_capacity(raw_types.len());
            for entry in raw_types {
                match entry.as_str() {
                    "sliding_attention" => parsed.push(DflashLayerType::SlidingAttention),
                    "full_attention" => parsed.push(DflashLayerType::FullAttention),
                    _ => {
                        return Err(ConfigError::Unsupported {
                            field,
                            found: entry,
                        });
                    }
                }
            }
            Ok(parsed)
        };
        let top_layer_types = raw
            .layer_types
            .map(|v| parse_layer_types(v, "layer_types"))
            .transpose()?;
        let nested_layer_types = dflash
            .layer_types
            .map(|v| parse_layer_types(v, "dflash_config.layer_types"))
            .transpose()?;
        let layer_types = match (top_layer_types, nested_layer_types) {
            (Some(top), Some(nested)) => {
                if top != nested {
                    return Err(ConfigError::Invalid {
                        field: "layer_types",
                        value: format!("{top:?} vs {nested:?}"),
                        reason: "top-level layer_types and dflash_config.layer_types disagree",
                    });
                }
                Some(top)
            }
            (Some(v), None) | (None, Some(v)) => Some(v),
            (None, None) => None,
        };

        let validate_no_rope =
            |layers: Vec<usize>, field: &'static str| -> Result<Vec<usize>, ConfigError> {
                for &layer_idx in &layers {
                    if layer_idx >= raw.num_hidden_layers {
                        return Err(ConfigError::Invalid {
                            field,
                            value: layer_idx.to_string(),
                            reason: "layer index is outside 0..num_hidden_layers",
                        });
                    }
                }
                Ok(layers)
            };
        let top_no_rope = raw
            .no_rope_layers
            .map(|v| validate_no_rope(v, "no_rope_layers"))
            .transpose()?;
        let nested_no_rope = dflash
            .no_rope_layers
            .map(|v| validate_no_rope(v, "dflash_config.no_rope_layers"))
            .transpose()?;
        let no_rope_layers = match (top_no_rope, nested_no_rope) {
            (Some(top), Some(nested)) => {
                let top_set: BTreeSet<usize> = top.iter().copied().collect();
                let nested_set: BTreeSet<usize> = nested.iter().copied().collect();
                if top_set != nested_set {
                    return Err(ConfigError::Invalid {
                        field: "no_rope_layers",
                        value: format!("{top:?} vs {nested:?}"),
                        reason:
                            "top-level no_rope_layers and dflash_config.no_rope_layers disagree",
                    });
                }
                top
            }
            (Some(v), None) | (None, Some(v)) => v,
            (None, None) => Vec::new(),
        };

        let parse_tap_mode =
            |raw_mode: &str, field: &'static str| -> Result<DflashTapMode, ConfigError> {
                match raw_mode {
                    "default" => Ok(DflashTapMode::Default),
                    "block_readout" => Ok(DflashTapMode::BlockReadout),
                    other => Err(ConfigError::Unsupported {
                        field,
                        found: other.to_string(),
                    }),
                }
            };
        let top_tap_mode = raw
            .tap_mode
            .as_deref()
            .map(|v| parse_tap_mode(v, "tap_mode"))
            .transpose()?;
        let nested_tap_mode = dflash
            .tap_mode
            .as_deref()
            .map(|v| parse_tap_mode(v, "dflash_config.tap_mode"))
            .transpose()?;
        let tap_mode = match (top_tap_mode, nested_tap_mode) {
            (Some(top), Some(nested)) => {
                if top != nested {
                    return Err(ConfigError::Invalid {
                        field: "dflash_config.tap_mode",
                        value: format!("{top:?} vs {nested:?}"),
                        reason: "top-level tap_mode and dflash_config.tap_mode disagree",
                    });
                }
                top
            }
            (Some(v), None) | (None, Some(v)) => v,
            (None, None) => DflashTapMode::Default,
        };

        // Fail closed on scoring/scaling keys this drafter does not apply.
        raw.unsupported.validate(false)?;
        reject_unsupported_option("final_logit_softcapping", raw.final_logit_softcapping)?;
        reject_unsupported_option("selector_softcap_mode", raw.selector_softcap_mode)?;
        dflash.unsupported.validate(true)?;

        let mut seen = BTreeSet::new();
        for id in &dflash.target_layer_ids {
            // `0..num_target_layers` index transformer layer visits; `id == num_target_layers`
            // addresses the target's post-final-norm hidden state when requested (e.g. Inkling2).
            if *id > num_target_layers {
                return Err(ConfigError::CaptureOutOfRange {
                    id: *id,
                    num_target_layers,
                });
            }
            if !seen.insert(*id) {
                return Err(ConfigError::DuplicateCapture { id: *id });
            }
        }

        Ok(Self {
            block_size: dflash.block_size,
            selector_rank: dflash.selector_rank,
            selector_top_k: dflash.selector_top_k,
            target_layer_ids: dflash.target_layer_ids,
            conv_group_size: dflash.conv_group_size,
            conv_kernel_size: dflash.conv_kernel_size,
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_target_layers,
            vocab_size: raw.vocab_size,
            is_causal: raw.is_causal,
            rope_theta,
            sliding_window: raw
                .sliding_window
                .expect("sliding_window was checked to be present and positive"),
            mask_token_id,
            attention_heads: AttentionHeads {
                query: raw
                    .num_attention_heads
                    .expect("num_attention_heads was checked to be present"),
                kv: raw
                    .num_key_value_heads
                    .expect("num_key_value_heads was checked to be present"),
            },
            quant,
            final_logit_softcapping: dflash.final_logit_softcapping,
            selector_softcap_mode,
            layer_types,
            no_rope_layers,
            tap_mode,
        })
    }
}

fn require_positive(field: &'static str, value: usize) -> Result<(), ConfigError> {
    if value == 0 {
        return Err(ConfigError::Invalid {
            field,
            value: value.to_string(),
            reason: "zero, so a count derived from it would be meaningless",
        });
    }
    Ok(())
}

fn reject_non_unit_scale(field: &'static str, value: Option<f32>) -> Result<(), ConfigError> {
    if let Some(scale) = value {
        if scale != 1.0 {
            return Err(ConfigError::Unsupported {
                field,
                found: scale.to_string(),
            });
        }
    }
    Ok(())
}

fn reject_unsupported_option<T: fmt::Display>(
    field: &'static str,
    value: Option<T>,
) -> Result<(), ConfigError> {
    if let Some(found) = value {
        return Err(ConfigError::Unsupported {
            field,
            found: found.to_string(),
        });
    }
    Ok(())
}

fn reject_unsupported_flag(field: &'static str, value: Option<bool>) -> Result<(), ConfigError> {
    if value == Some(true) {
        return Err(ConfigError::Unsupported {
            field,
            found: "true".to_string(),
        });
    }
    Ok(())
}

/// Whether a tensor name belongs to the module `retained_modules` names.
///
/// The retained list mixes whole module paths with dotted suffixes a producer
/// uses to exclude a whole family, and a tensor carries its module plus a leaf
/// such as `.weight`. So the tensor's module is compared against the entry
/// directly, as a trailing dotted segment, or as a prefix: `fc` retains
/// `fc.weight`, and `.attention_conv.kernel_projection` retains
/// `layers.3.attention_conv.kernel_projection.weight`.
pub(crate) fn tensor_matches_module(tensor: &str, module: &str) -> bool {
    let leaf = tensor
        .strip_suffix(SCALE_SUFFIX)
        .or_else(|| tensor.strip_suffix(".weight"))
        .unwrap_or(tensor);
    if leaf == module {
        return true;
    }
    if leaf.ends_with(module) {
        let boundary = leaf.len() - module.len();
        // Either the entry carries its own leading dot, or the tensor's module
        // must end on a segment boundary so `q_proj` does not retain `mlp_proj`.
        if module.starts_with('.') || leaf[..boundary].ends_with('.') {
            return true;
        }
    }
    leaf.starts_with(module) && leaf[module.len()..].starts_with('.')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config() -> DflashConfig {
        DflashConfig {
            block_size: 8,
            selector_rank: 64,
            selector_top_k: 8,
            target_layer_ids: vec![1, 13, 25, 39],
            conv_group_size: 16,
            conv_kernel_size: 2,
            hidden_size: 2560,
            intermediate_size: 5120,
            num_hidden_layers: 5,
            num_target_layers: 40,
            vocab_size: 248_320,
            is_causal: false,
            rope_theta: 1_000_000.0,
            sliding_window: 512,
            mask_token_id: 248_070,
            attention_heads: AttentionHeads { query: 8, kv: 2 },
            quant: Quantization {
                weight_block_size: [128, 128],
                retained_modules: Vec::new(),
            },
            final_logit_softcapping: None,
            selector_softcap_mode: SelectorSoftcapMode::BeforeCorrection,
            layer_types: None,
            no_rope_layers: Vec::new(),
            tap_mode: DflashTapMode::Default,
        }
    }

    #[test]
    fn validate_against_target_enforces_strict_bounds() {
        let cfg = sample_config();
        assert!(cfg.validate_against_target(40, 2560, 248_320).is_ok());

        // Trailing MTP layer (blk.40 on a 40-layer target) must fail closed.
        let mut mtp_cfg = cfg.clone();
        mtp_cfg.target_layer_ids = vec![1, 13, 25, 40];
        let err = mtp_cfg
            .validate_against_target(40, 2560, 248_320)
            .unwrap_err();
        assert!(matches!(
            err,
            ConfigError::CaptureOutOfRange {
                id: 40,
                num_target_layers: 40
            }
        ));

        // Mismatched hidden_size and off-by-one vocab_size must fail closed.
        let err = cfg.validate_against_target(40, 2048, 248_320).unwrap_err();
        assert!(matches!(
            err,
            ConfigError::TargetMismatch {
                field: "hidden_size",
                ..
            }
        ));

        for bad_vocab in [248_319usize, 248_321usize] {
            let err = cfg
                .validate_against_target(40, 2560, bad_vocab)
                .unwrap_err();
            assert!(matches!(
                err,
                ConfigError::TargetMismatch {
                    field: "vocab_size",
                    ..
                }
            ));
        }
    }
}
