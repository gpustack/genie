#![forbid(unsafe_code)]

//! `DeepSeek-V4.1-Flash` GGUF (`deepseek41.*`) metadata configuration,
//! geometry validation, YaRN RoPE resolution, and UMA/NVMe budgeting helpers.

use std::fmt;

use blocks::gguf::{
    GgufFile, GgufMetadataArray, GgufMetadataValue, GgufShardSet, MmprojHeaderMetadata,
    MmprojPrecision, PLE_TENSOR_NAME,
};
use blocks::moe_cache::LayerExpertSpec;
use metal::nn::mla::{yarn_cancel_mscale_attn_factor, YarnRopeConfig};

use crate::vision_preprocess::{DeepSeekV4VisionPreprocessConfig, DEFAULT_VISION_MAX_IMAGE_TOKENS};

/// Canonical GGUF `general.architecture` identifier for DeepSeek-V4.1-Flash.
pub const ARCHITECTURE: &str = "deepseek41";

/// Canonical `clip.projector_type` for `DeepSeek-V4.1-Flash` `mmproj` GGUF files.
pub const VISION_PROJECTOR_TYPE: &str = "deepseek41v";

/// Fixed 2D Vision RoPE frequency base (`10000.0`) for `deepseek41v`.
pub const DEFAULT_VISION_ROPE_THETA: f32 = 10_000.0;

/// Default RMSNorm epsilon (`1e-20`) across all norms, unweighted mHC, and Engram.
pub const DEFAULT_RMS_EPS: f32 = 1.0e-20;

/// Canonical hyper-connection stream count (`4`).
pub const DEFAULT_MHC_STREAMS: usize = 4;

/// Default Sinkhorn-Knopp iteration count (`20`).
pub const DEFAULT_MHC_SINKHORN_ITERS: usize = 20;

/// Default hyper-connection additive epsilon (`1e-6`).
pub const DEFAULT_MHC_EPS: f32 = 1.0e-6;

/// Default SwiGLU clamp limit (`10.0`) on both routed and shared experts.
pub const DEFAULT_SWIGLU_CLAMP: f32 = 10.0;

/// Canonical GGML `LLAMA_EXPERT_GATING_FUNC_TYPE_SQRTSOFTPLUS` (`4`).
pub const EXPERT_GATING_SQRTSOFTPLUS: u32 = 4;

/// Default candidate block pin (`+1e30f`) for Level-1 two-level DSA indexing.
pub const DEFAULT_CAND_PIN: f32 = 1.0e30;

/// Default DSpark hidden-state tap layers on the 40-layer backbone (`[37, 38, 39]`).
pub const DEFAULT_DSPARK_TAP_LAYERS: [usize; 3] = [37, 38, 39];

/// Errors returned while parsing or validating `deepseek41.*` GGUF metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeepSeekV4ConfigError {
    /// Required GGUF metadata key is missing.
    MissingKey(&'static str),
    /// Metadata key has an unexpected value type or invalid value.
    InvalidKey { key: &'static str, reason: String },
    /// `general.architecture` was not `"deepseek41"`.
    UnsupportedArchitecture(String),
    /// Cross-field geometry or layer routing invariant failed validation.
    InvalidGeometry(String),
}

impl fmt::Display for DeepSeekV4ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingKey(key) => write!(f, "missing required deepseek41 GGUF key '{key}'"),
            Self::InvalidKey { key, reason } => {
                write!(f, "invalid deepseek41 GGUF key '{key}': {reason}")
            }
            Self::UnsupportedArchitecture(arch) => write!(
                f,
                "unsupported GGUF architecture '{arch}', expected '{ARCHITECTURE}'"
            ),
            Self::InvalidGeometry(reason) => write!(f, "invalid deepseek41 geometry: {reason}"),
        }
    }
}

impl std::error::Error for DeepSeekV4ConfigError {}

/// RoPE and YaRN scaling hyperparameters parsed from `deepseek41.rope.*`.
#[derive(Debug, Clone, PartialEq)]
pub struct DeepSeekV4RopeConfig {
    /// Trailing rotary channel width (`deepseek41.rope.dimension_count`).
    pub rotary_dim: usize,
    /// Base RoPE frequency for SWA-only (`ratio == 0`) layers (`deepseek41.rope.freq_base`).
    pub freq_base: f32,
    /// Compressed-layer YaRN frequency base (`deepseek41.attention.compress_rope_freq_base`).
    pub compress_freq_base: f32,
    /// Scaling type (`"yarn"`, `"none"`, etc.).
    pub scaling_type: String,
    /// Context scaling factor (`deepseek41.rope.scaling.factor`, default `1.0`).
    pub scaling_factor: f32,
    /// Original pre-YaRN context length (`deepseek41.rope.scaling.original_context_length`).
    pub original_context_length: usize,
    /// Finetuned YaRN flag (`deepseek41.rope.scaling.finetuned`).
    pub finetuned: bool,
    /// YaRN extrapolation factor (`deepseek41.rope.scaling.yarn_ext_factor`).
    pub yarn_ext_factor: f32,
    /// YaRN attention factor from metadata (note `deepseek41` cancels internal mscale).
    pub yarn_attn_factor: f32,
    /// YaRN fast beta (`deepseek41.rope.scaling.yarn_beta_fast`).
    pub yarn_beta_fast: f32,
    /// YaRN slow beta (`deepseek41.rope.scaling.yarn_beta_slow`).
    pub yarn_beta_slow: f32,
}

/// Two-level DSA indexer hyperparameters parsed from `deepseek41.attention.indexer.*`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeepSeekV4IndexerConfig {
    /// Number of indexer query heads (`deepseek41.attention.indexer.head_count`).
    pub num_heads: usize,
    /// Indexer key/query head dimension (`deepseek41.attention.indexer.key_length`).
    pub key_length: usize,
    /// Final fine top-K compressed tokens selected (`deepseek41.attention.indexer.top_k`).
    pub top_k: usize,
    /// Layer indices owning `indexer.attn_q_b` / `indexer.proj` and producing top-K selections.
    pub source_layers: Vec<usize>,
    /// Optional Level-1 candidate-block producer layer (canonical `20`).
    pub candidate_source_layer: Option<usize>,
    /// Number of candidate blocks retained by `candidate_source_layer` (canonical `2048`).
    pub candidate_top_k_blocks: usize,
    /// Tokens per candidate block (canonical `8`).
    pub candidate_block_size: usize,
}

/// 4-stream Sinkhorn-20 hyper-connection configuration (`deepseek41.hyper_connection.*`).
#[derive(Debug, Clone, PartialEq)]
pub struct DeepSeekV4MhcConfig {
    /// Stream multiplicity (must be `4`).
    pub count: usize,
    /// Sinkhorn-Knopp projection iteration count (canonical `20`).
    pub sinkhorn_iterations: usize,
    /// Additive Sinkhorn / pre-mix epsilon (canonical `1e-6`).
    pub epsilon: f32,
}

/// Sparse MoE and shared-expert configuration (`deepseek41.expert_*`, `deepseek41.swiglu_clamp_*`).
#[derive(Debug, Clone, PartialEq)]
pub struct DeepSeekV4MoeConfig {
    /// Total routed experts per layer (canonical `384`).
    pub num_experts: usize,
    /// Active routed experts per token (canonical `6`).
    pub num_experts_used: usize,
    /// Routed (and per-shared-expert) FFN intermediate size (canonical `2304`).
    pub expert_intermediate_size: usize,
    /// Number of shared experts (canonical `1`).
    pub shared_expert_count: usize,
    /// GGML gating function ID (`4` = `SqrtSoftplus`, `2` = `Sigmoid`, `1` = `Softmax`).
    pub gating_func: u32,
    /// Whether selected unbiased weights are normalized by `sum + 1e-20f` when `num_experts_used > 1`.
    pub weights_norm: bool,
    /// Post-normalization routing weight multiplier (`deepseek41.expert_weights_scale`).
    pub weights_scale: f32,
    /// Optional `noaux_tc` expert group count (`> 1` enables group routing).
    pub group_count: usize,
    /// Optional `noaux_tc` active expert group count.
    pub group_used_count: usize,
    /// Per-layer routed expert `PreClampedSwiGlu` clamp limit (`10.0`).
    pub swiglu_clamp_exp: Vec<f32>,
    /// Per-layer shared expert `PreClampedSwiGlu` clamp limit (`10.0`).
    pub swiglu_clamp_shexp: Vec<f32>,
}

/// External NVMe `IQ4_NL` PLE / Engram configuration (`deepseek41.ple.*`, `deepseek41.engram.*`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeepSeekV4EngramConfig {
    /// Backbone layer indices executing `build_engram` (canonical `[1, 14]`), strictly ascending.
    pub layers: Vec<usize>,
    /// Maximum n-gram order (`2..=4`, canonical `4` -> orders `2, 3, 4`).
    pub ngram_size: usize,
    /// Heads per n-gram order (canonical `8` -> `24` heads/layer).
    pub heads_per_ngram: usize,
    /// Per-head Engram embedding width (`deepseek41.embedding_length_per_layer_input`, canonical `256`).
    pub head_dim: usize,
    /// Precomputed odd rolling-hash multipliers (`layers.len() * ngram_size`).
    pub layer_multipliers: Vec<u64>,
    /// Cumulative row offsets inside `per_layer_token_embd.weight` (`layers.len() * heads_per_layer()`).
    pub head_offsets: Vec<u64>,
    /// Prime moduli per head (`layers.len() * heads_per_layer()`).
    pub head_vocab_sizes: Vec<u64>,
    /// Raw pad token ID (`deepseek41.engram.pad_token_id`).
    pub pad_token_id: u32,
    /// Canonical token compression table (`deepseek41.engram.token_map`).
    pub token_map: Vec<i32>,
}

impl DeepSeekV4EngramConfig {
    /// Total Engram heads per Engram layer (`(ngram_size - 1) * heads_per_ngram`, canonical `24`).
    pub const fn heads_per_layer(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// Concatenated input width fed into `engram_kv.weight` (`heads_per_layer * head_dim`, canonical `6144`).
    pub const fn concat_width(&self) -> usize {
        self.heads_per_layer() * self.head_dim
    }

    /// Minimum required row count in `per_layer_token_embd.weight`.
    pub fn min_table_rows(&self) -> u64 {
        self.head_offsets
            .iter()
            .zip(self.head_vocab_sizes.iter())
            .map(|(&off, &sz)| off.saturating_add(sz))
            .max()
            .unwrap_or(0)
    }
}

/// Validated `deepseek41v` visual encoder & aligner configuration parsed from
/// an `mmproj` GGUF header ([`MmprojHeaderMetadata`]).
#[derive(Debug, Clone, PartialEq)]
pub struct DeepSeekV4VisionConfig {
    /// ViT hidden width (`clip.vision.embedding_length`, canonical `1024`).
    pub embedding_length: usize,
    /// Number of ViT transformer blocks (`clip.vision.block_count`, canonical `32`).
    pub block_count: usize,
    /// Number of ViT attention heads (`clip.vision.attention.head_count`, canonical `16`).
    pub num_heads: usize,
    /// Per-head attention width (`embedding_length / num_heads`, canonical `64`).
    pub head_dim: usize,
    /// ViT SwiGLU FFN intermediate width (`clip.vision.feed_forward_length`, canonical `2816`).
    pub feed_forward_length: usize,
    /// Patch edge in pixels (`clip.vision.patch_size`, canonical `14`).
    pub patch_size: usize,
    /// Nominal image edge (`clip.vision.image_size`, canonical `672`).
    pub image_size: usize,
    /// Minimum pixel area threshold for upscaling small images (`clip.vision.image_min_pixels`).
    pub image_min_pixels: usize,
    /// Per-channel RGB normalization mean (`clip.vision.image_mean`).
    pub image_mean: [f32; 3],
    /// Per-channel RGB normalization std (`clip.vision.image_std`).
    pub image_std: [f32; 3],
    /// ViT RMSNorm epsilon (`clip.vision.attention.layer_norm_epsilon`, canonical `1e-6`).
    pub layer_norm_epsilon: f32,
    /// Spatial unfold factor per axis (`clip.vision.projector.scale_factor`, canonical `3`).
    pub projector_scale_factor: usize,
    /// Aligner output / LLM embedding width (`clip.vision.projection_dim`, canonical `5120`).
    pub projection_dim: usize,
    /// 2D Vision RoPE base frequency (`10000.0`).
    pub rope_theta: f32,
    /// Inferred 2D matrix weight precision (`Bf16` or `Q8_0`).
    pub precision: MmprojPrecision,
}

impl DeepSeekV4VisionConfig {
    /// Construct and validate a [`DeepSeekV4VisionConfig`] from parsed `mmproj`
    /// GGUF header metadata and the backbone's expected hidden size.
    pub fn from_mmproj_metadata(
        metadata: &MmprojHeaderMetadata,
        expected_projection_dim: usize,
    ) -> Result<Self, DeepSeekV4ConfigError> {
        if metadata.projector_type != VISION_PROJECTOR_TYPE {
            return Err(DeepSeekV4ConfigError::InvalidKey {
                key: "clip.projector_type",
                reason: format!(
                    "unsupported mmproj projector_type '{}', expected '{VISION_PROJECTOR_TYPE}'",
                    metadata.projector_type
                ),
            });
        }
        if !metadata.has_vision_encoder {
            return Err(DeepSeekV4ConfigError::InvalidKey {
                key: "clip.has_vision_encoder",
                reason: "mmproj does not enable a vision encoder".to_owned(),
            });
        }
        if expected_projection_dim == 0 {
            return Err(DeepSeekV4ConfigError::InvalidGeometry(
                "expected_projection_dim must be non-zero".to_owned(),
            ));
        }
        if metadata.projection_dim != expected_projection_dim {
            return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                "mmproj projection_dim ({}) does not match backbone hidden_size ({expected_projection_dim})",
                metadata.projection_dim
            )));
        }
        if metadata.embedding_length == 0
            || metadata.block_count == 0
            || metadata.head_count == 0
            || metadata.feed_forward_length == 0
            || metadata.patch_size == 0
            || metadata.projector_scale_factor == 0
        {
            return Err(DeepSeekV4ConfigError::InvalidGeometry(
                "vision dimensions must all be non-zero".to_owned(),
            ));
        }
        if !metadata
            .embedding_length
            .is_multiple_of(metadata.head_count)
        {
            return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                "vision embedding_length ({}) must be divisible by head_count ({})",
                metadata.embedding_length, metadata.head_count
            )));
        }
        let head_dim = metadata.embedding_length / metadata.head_count;
        if head_dim == 0 || !head_dim.is_multiple_of(4) {
            return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                "vision head_dim ({head_dim}) must be non-zero and divisible by 4 for 2D Vision RoPE"
            )));
        }
        if !metadata.layer_norm_epsilon.is_finite() || metadata.layer_norm_epsilon <= 0.0 {
            return Err(DeepSeekV4ConfigError::InvalidKey {
                key: "clip.vision.attention.layer_norm_epsilon",
                reason: format!(
                    "must be finite and positive, got {}",
                    metadata.layer_norm_epsilon
                ),
            });
        }
        for (channel, (&mean, &std)) in metadata
            .image_mean
            .iter()
            .zip(metadata.image_std.iter())
            .enumerate()
        {
            if !mean.is_finite() {
                return Err(DeepSeekV4ConfigError::InvalidKey {
                    key: "clip.vision.image_mean",
                    reason: format!("channel {channel} mean must be finite"),
                });
            }
            if !std.is_finite() || std <= 0.0 {
                return Err(DeepSeekV4ConfigError::InvalidKey {
                    key: "clip.vision.image_std",
                    reason: format!("channel {channel} std must be finite and positive, got {std}"),
                });
            }
        }

        // Guard derived feature dimensions against checked overflow.
        let _patch_in = metadata
            .patch_size
            .checked_mul(metadata.patch_size)
            .and_then(|area| area.checked_mul(3))
            .ok_or_else(|| {
                DeepSeekV4ConfigError::InvalidGeometry("3 * patch_size^2 overflow".to_owned())
            })?;
        let _aligner_in = metadata
            .projector_scale_factor
            .checked_mul(metadata.projector_scale_factor)
            .and_then(|area| area.checked_mul(metadata.embedding_length))
            .ok_or_else(|| {
                DeepSeekV4ConfigError::InvalidGeometry(
                    "embedding_length * scale_factor^2 overflow".to_owned(),
                )
            })?;

        Ok(Self {
            embedding_length: metadata.embedding_length,
            block_count: metadata.block_count,
            num_heads: metadata.head_count,
            head_dim,
            feed_forward_length: metadata.feed_forward_length,
            patch_size: metadata.patch_size,
            image_size: metadata.image_size,
            image_min_pixels: metadata.effective_image_min_pixels(),
            image_mean: metadata.image_mean,
            image_std: metadata.image_std,
            layer_norm_epsilon: metadata.layer_norm_epsilon,
            projector_scale_factor: metadata.projector_scale_factor,
            projection_dim: metadata.projection_dim,
            rope_theta: DEFAULT_VISION_ROPE_THETA,
            precision: metadata.precision,
        })
    }

    /// Flattened patch-conv input width (`3 * patch_size * patch_size`, canonical `588`).
    pub const fn patch_in_features(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }

    /// Flattened spatial-unfold aligner input width
    /// (`embedding_length * projector_scale_factor^2`, canonical `9216`).
    pub const fn aligner_in_features(&self) -> usize {
        self.embedding_length * self.projector_scale_factor * self.projector_scale_factor
    }

    /// Build the matching [`DeepSeekV4VisionPreprocessConfig`] from this `mmproj` metadata.
    pub const fn preprocess_config(&self) -> DeepSeekV4VisionPreprocessConfig {
        DeepSeekV4VisionPreprocessConfig {
            patch_size: self.patch_size,
            merge_size: self.projector_scale_factor,
            image_min_pixels: self.image_min_pixels,
            max_image_tokens: DEFAULT_VISION_MAX_IMAGE_TOKENS,
            image_mean: self.image_mean,
            image_std: self.image_std,
        }
    }

    /// Exact tensor payload byte footprint of an `mmproj` GGUF file for UMA budgeting.
    pub fn mmproj_resident_bytes(file: &GgufFile) -> u64 {
        file.tensor_bytes()
    }
}

/// Complete validated `DeepSeek-V4.1-Flash` model configuration parsed from GGUF metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct DeepSeekV4FlashConfig {
    /// Vocabulary size (`token_embd.weight` `ne[1]` or `tokenizer.ggml.tokens` length).
    pub vocab_size: usize,
    /// Maximum context length (`deepseek41.context_length`).
    pub max_context_length: usize,
    /// Residual stream width (`deepseek41.embedding_length`, canonical `5120`).
    pub hidden_size: usize,
    /// Transformer block count (`deepseek41.block_count`, canonical `40`).
    pub num_layers: usize,
    /// Optional dense FFN length (`deepseek41.feed_forward_length`, `0` on pure-MoE Flash).
    pub dense_intermediate_size: usize,
    /// Query attention head count (`deepseek41.attention.head_count`).
    pub num_q_heads: usize,
    /// Shared KV head count (always `1` on `deepseek41`, `K == V`).
    pub num_kv_heads: usize,
    /// Attention key/value head dimension (`deepseek41.attention.key_length == value_length`).
    pub head_dim: usize,
    /// Global RMSNorm epsilon (`deepseek41.attention.layer_norm_rms_epsilon`, canonical `1e-20`).
    pub rms_eps: f32,
    /// Low-rank query bottleneck (`deepseek41.attention.q_lora_rank`, canonical `1280`).
    pub q_lora_rank: usize,
    /// Raw SWA window size (`deepseek41.attention.sliding_window`, canonical `128`).
    pub sliding_window: usize,
    /// Grouped output projection group count (`deepseek41.attention.output_group_count`, canonical `8`).
    pub output_group_count: usize,
    /// Per-group output LoRA rank (`deepseek41.attention.output_lora_rank`, canonical `1024`).
    pub output_lora_rank: usize,
    /// Per-layer compression ratio (`0` = SWA-only, `2` = 2:1 gated pool, `1` = 1:1 DSA).
    pub compress_ratios: Vec<usize>,
    /// Producer layers owning `attn_compressor_*` and `indexer.attn_k` (`[2, 8, 14, 20]`).
    pub kv_source_layers: Vec<usize>,
    /// Derived per-layer compressed KV producer (`None` for `ratio == 0`).
    pub kv_src_for_layer: Vec<Option<usize>>,
    /// Derived per-layer indexer top-K producer (`None` for `ratio == 0`).
    pub topk_src_for_layer: Vec<Option<usize>>,
    /// Derived per-layer Engram module slot index (`0..ple.layers.len()`).
    pub engram_slot_for_layer: Vec<Option<usize>>,
    /// Indexer configuration.
    pub indexer: DeepSeekV4IndexerConfig,
    /// 4-stream Sinkhorn-20 mHC configuration.
    pub mhc: DeepSeekV4MhcConfig,
    /// Routed + shared MoE configuration.
    pub moe: DeepSeekV4MoeConfig,
    /// RoPE / YaRN configuration.
    pub rope: DeepSeekV4RopeConfig,
    /// Optional external NVMe Engram / PLE configuration.
    pub engram: Option<DeepSeekV4EngramConfig>,
}

impl DeepSeekV4FlashConfig {
    /// Parse and validate `DeepSeekV4FlashConfig` from a [`GgufShardSet`].
    pub fn from_shard_set(shards: &GgufShardSet) -> Result<Self, DeepSeekV4ConfigError> {
        let vocab_from_tensor = shards
            .tensor("token_embd.weight")
            .and_then(|t| t.info.dims.get(1).copied())
            .and_then(|v| usize::try_from(v).ok());
        Self::from_gguf_with_vocab(shards.primary(), vocab_from_tensor)
    }

    /// Parse and validate `DeepSeekV4FlashConfig` from a primary [`GgufFile`].
    pub fn from_gguf(file: &GgufFile) -> Result<Self, DeepSeekV4ConfigError> {
        let vocab_from_tensor = file
            .tensor("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .and_then(|v| usize::try_from(v).ok());
        Self::from_gguf_with_vocab(file, vocab_from_tensor)
    }

    fn from_gguf_with_vocab(
        file: &GgufFile,
        vocab_from_tensor: Option<usize>,
    ) -> Result<Self, DeepSeekV4ConfigError> {
        let arch = req_str(file, "general.architecture")?;
        if arch != ARCHITECTURE {
            return Err(DeepSeekV4ConfigError::UnsupportedArchitecture(
                arch.to_owned(),
            ));
        }

        if let Some(hash_layers) = opt_usize(file, "deepseek41.hash_layer_count")? {
            if hash_layers != 0 {
                return Err(DeepSeekV4ConfigError::InvalidKey {
                    key: "deepseek41.hash_layer_count",
                    reason: format!("expected 0 for deepseek41, got {hash_layers}"),
                });
            }
        }

        let max_context_length = req_usize(file, "deepseek41.context_length")?;
        let hidden_size = req_usize(file, "deepseek41.embedding_length")?;
        let num_layers = req_usize(file, "deepseek41.block_count")?;
        let dense_intermediate_size =
            opt_usize(file, "deepseek41.feed_forward_length")?.unwrap_or(0);
        let num_q_heads = req_usize(file, "deepseek41.attention.head_count")?;
        let num_kv_heads = parse_head_count_kv(file, num_layers)?;
        let head_dim = req_usize(file, "deepseek41.attention.key_length")?;
        let value_length =
            opt_usize(file, "deepseek41.attention.value_length")?.unwrap_or(head_dim);
        if value_length != head_dim {
            return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                "deepseek41 requires key_length ({head_dim}) == value_length ({value_length}) for K == V"
            )));
        }
        let rms_eps = opt_f32(file, "deepseek41.attention.layer_norm_rms_epsilon")?
            .unwrap_or(DEFAULT_RMS_EPS);
        let q_lora_rank = req_usize(file, "deepseek41.attention.q_lora_rank")?;
        let sliding_window = req_usize(file, "deepseek41.attention.sliding_window")?;
        let output_group_count = req_usize(file, "deepseek41.attention.output_group_count")?;
        let output_lora_rank = req_usize(file, "deepseek41.attention.output_lora_rank")?;

        let mut compress_ratios = req_usize_array(file, "deepseek41.attention.compress_ratios")?;
        if compress_ratios.len() < num_layers {
            return Err(DeepSeekV4ConfigError::InvalidKey {
                key: "deepseek41.attention.compress_ratios",
                reason: format!(
                    "expected at least {num_layers} entries, got {}",
                    compress_ratios.len()
                ),
            });
        }
        // Upstream DeepSeek-V4.1 GGUFs may append trailing MTP/DSpark zero entries
        // (e.g. 43 entries for block_count = 40); keep the active backbone layers.
        compress_ratios.truncate(num_layers);

        let kv_source_layers = req_usize_array(file, "deepseek41.attention.kv_source_layers")?;
        let indexer_num_heads = req_usize(file, "deepseek41.attention.indexer.head_count")?;
        let indexer_key_length = req_usize(file, "deepseek41.attention.indexer.key_length")?;
        let indexer_top_k = req_usize(file, "deepseek41.attention.indexer.top_k")?;
        let indexer_source_layers =
            req_usize_array(file, "deepseek41.attention.indexer.source_layers")?;

        if indexer_top_k == 0 {
            return Err(DeepSeekV4ConfigError::InvalidKey {
                key: "deepseek41.attention.indexer.top_k",
                reason: "must be > 0".to_owned(),
            });
        }

        let candidate_source_layer =
            match opt_i32(file, "deepseek41.attention.indexer.candidate_source_layer")? {
                Some(v) if v >= 0 => Some(v as usize),
                _ => None,
            };
        let (candidate_top_k_blocks, candidate_block_size) = if candidate_source_layer.is_some() {
            (
                req_usize(file, "deepseek41.attention.indexer.candidate_top_k_blocks")?,
                req_usize(file, "deepseek41.attention.indexer.candidate_block_size")?,
            )
        } else {
            (
                opt_usize(file, "deepseek41.attention.indexer.candidate_top_k_blocks")?
                    .unwrap_or(0),
                opt_usize(file, "deepseek41.attention.indexer.candidate_block_size")?.unwrap_or(0),
            )
        };

        // Derive per-layer kv_src and topk_src matching deepseek41.cpp:36-80.
        for &l in kv_source_layers.iter().chain(indexer_source_layers.iter()) {
            if l >= num_layers {
                return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                    "kv/indexer source layer {l} >= block_count ({num_layers})"
                )));
            }
        }
        let mut kv_src_for_layer = vec![None; num_layers];
        let mut topk_src_for_layer = vec![None; num_layers];
        let mut last_kv: Option<usize> = None;
        let mut last_idx: Option<usize> = None;
        for (il, &ratio) in compress_ratios.iter().enumerate() {
            let is_kv = kv_source_layers.contains(&il);
            let is_idx = indexer_source_layers.contains(&il);
            if (is_kv || is_idx) && ratio == 0 {
                return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                    "kv/indexer source layer {il} has compress_ratio 0"
                )));
            }
            if is_kv {
                last_kv = Some(il);
            }
            if is_idx {
                last_idx = Some(il);
            }
            if ratio == 0 {
                continue;
            }
            if ratio > 2 {
                return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                    "layer {il} has unsupported compress_ratio {ratio} (expected 0, 1, or 2)"
                )));
            }
            let (Some(kv_l), Some(idx_l)) = (last_kv, last_idx) else {
                return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                    "layer {il} (ratio {ratio}) has no preceding kv/index source layer"
                )));
            };
            if idx_l < kv_l || compress_ratios[kv_l] != ratio || compress_ratios[idx_l] != ratio {
                return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                    "layer {il} (ratio {ratio}) mismatches kv_src={kv_l} or topk_src={idx_l}"
                )));
            }
            kv_src_for_layer[il] = Some(kv_l);
            topk_src_for_layer[il] = Some(idx_l);
        }

        if let Some(cs) = candidate_source_layer {
            if cs >= num_layers
                || topk_src_for_layer[cs] != Some(cs)
                || candidate_block_size == 0
                || candidate_top_k_blocks == 0
            {
                return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                    "invalid candidate_source_layer={cs} (must be an indexer source with block_size > 0 and top_k_blocks > 0)"
                )));
            }
            for il in (cs + 1)..num_layers {
                if topk_src_for_layer[il] == Some(il) && compress_ratios[il] != compress_ratios[cs]
                {
                    return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                        "candidate consumer layer {il} ratio {} != candidate_source_layer {cs} ratio {}",
                        compress_ratios[il], compress_ratios[cs]
                    )));
                }
            }
        }

        // mHC
        let hc_count =
            opt_usize(file, "deepseek41.hyper_connection.count")?.unwrap_or(DEFAULT_MHC_STREAMS);
        let hc_iters = opt_usize(file, "deepseek41.hyper_connection.sinkhorn_iterations")?
            .unwrap_or(DEFAULT_MHC_SINKHORN_ITERS);
        let hc_eps =
            opt_f32(file, "deepseek41.hyper_connection.epsilon")?.unwrap_or(DEFAULT_MHC_EPS);
        if hc_count != DEFAULT_MHC_STREAMS {
            return Err(DeepSeekV4ConfigError::InvalidKey {
                key: "deepseek41.hyper_connection.count",
                reason: format!("expected {DEFAULT_MHC_STREAMS}, got {hc_count}"),
            });
        }
        if hc_iters == 0 || !hc_eps.is_finite() || hc_eps < 0.0 {
            return Err(DeepSeekV4ConfigError::InvalidGeometry(
                "hyper_connection requires sinkhorn_iterations > 0 and finite non-negative epsilon"
                    .to_owned(),
            ));
        }

        // MoE
        let num_experts = req_usize(file, "deepseek41.expert_count")?;
        let num_experts_used = req_usize(file, "deepseek41.expert_used_count")?;
        let expert_intermediate_size = req_usize(file, "deepseek41.expert_feed_forward_length")?;
        let shared_expert_count = opt_usize(file, "deepseek41.expert_shared_count")?.unwrap_or(1);
        let gating_func =
            opt_u32(file, "deepseek41.expert_gating_func")?.unwrap_or(EXPERT_GATING_SQRTSOFTPLUS);
        let weights_norm = opt_bool(file, "deepseek41.expert_weights_norm")?.unwrap_or(true);
        let weights_scale = opt_f32(file, "deepseek41.expert_weights_scale")?.unwrap_or(1.0);
        let group_count = opt_usize(file, "deepseek41.expert_group_count")?.unwrap_or(0);
        let group_used_count = opt_usize(file, "deepseek41.expert_group_used_count")?.unwrap_or(0);
        let swiglu_clamp_exp = parse_per_layer_f32(
            file,
            "deepseek41.swiglu_clamp_exp",
            num_layers,
            DEFAULT_SWIGLU_CLAMP,
        )?;
        let swiglu_clamp_shexp = match file.metadata("deepseek41.swiglu_clamp_shexp") {
            Some(_) => parse_per_layer_f32(
                file,
                "deepseek41.swiglu_clamp_shexp",
                num_layers,
                DEFAULT_SWIGLU_CLAMP,
            )?,
            None => swiglu_clamp_exp.clone(),
        };

        // RoPE / YaRN
        let rotary_dim = req_usize(file, "deepseek41.rope.dimension_count")?;
        let rope_freq_base = req_f32(file, "deepseek41.rope.freq_base")?;
        let compress_freq_base = opt_f32(file, "deepseek41.attention.compress_rope_freq_base")?
            .unwrap_or(rope_freq_base);
        let scaling_type = opt_str(file, "deepseek41.rope.scaling.type")?
            .unwrap_or("none")
            .to_owned();
        let scaling_factor = opt_f32(file, "deepseek41.rope.scaling.factor")?.unwrap_or(1.0);
        let original_context_length =
            opt_usize(file, "deepseek41.rope.scaling.original_context_length")?
                .unwrap_or(max_context_length);
        let finetuned = opt_bool(file, "deepseek41.rope.scaling.finetuned")?.unwrap_or(false);
        let default_ext = if scaling_type == "yarn" && scaling_factor > 1.0 {
            1.0
        } else {
            0.0
        };
        let yarn_ext_factor =
            opt_f32(file, "deepseek41.rope.scaling.yarn_ext_factor")?.unwrap_or(default_ext);
        let yarn_attn_factor =
            opt_f32(file, "deepseek41.rope.scaling.yarn_attn_factor")?.unwrap_or(1.0);
        let yarn_beta_fast =
            opt_f32(file, "deepseek41.rope.scaling.yarn_beta_fast")?.unwrap_or(32.0);
        let yarn_beta_slow =
            opt_f32(file, "deepseek41.rope.scaling.yarn_beta_slow")?.unwrap_or(1.0);

        // Optional PLE / Engram
        let ple_layers = opt_usize_array(file, "deepseek41.ple.layers")?.unwrap_or_default();
        let mut engram_slot_for_layer = vec![None; num_layers];
        let engram = if ple_layers.is_empty() {
            None
        } else {
            let ngram_size = req_usize(file, "deepseek41.ple.ngram_size")?;
            let heads_per_ngram = req_usize(file, "deepseek41.ple.heads_per_ngram")?;
            let head_dim = req_usize(file, "deepseek41.embedding_length_per_layer_input")?;
            let layer_multipliers = req_u64_array(file, "deepseek41.ple.layer_multipliers")?;
            let head_offsets = req_u64_array(file, "deepseek41.ple.head_offsets")?;
            let head_vocab_sizes = req_u64_array(file, "deepseek41.ple.head_vocab_sizes")?;
            let pad_token_id = req_u32(file, "deepseek41.engram.pad_token_id")?;
            let token_map = req_i32_array(file, "deepseek41.engram.token_map")?;

            if !(2..=4).contains(&ngram_size) || heads_per_ngram == 0 || head_dim == 0 {
                return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                    "invalid Engram shape ngram_size={ngram_size} heads_per_ngram={heads_per_ngram} head_dim={head_dim}"
                )));
            }
            let n_e = ple_layers.len();
            let n_cols = (ngram_size - 1) * heads_per_ngram;
            if layer_multipliers.len() != n_e * ngram_size
                || head_offsets.len() != n_e * n_cols
                || head_vocab_sizes.len() != n_e * n_cols
            {
                return Err(DeepSeekV4ConfigError::InvalidGeometry(
                    "Engram multipliers/offsets/vocab_sizes array length mismatch".to_owned(),
                ));
            }
            if (pad_token_id as usize) >= token_map.len() || token_map[pad_token_id as usize] < 0 {
                return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                    "engram.pad_token_id ({pad_token_id}) is out of bounds or maps to dead id in token_map (len {})",
                    token_map.len()
                )));
            }
            for (slot, &layer_idx) in ple_layers.iter().enumerate() {
                if layer_idx >= num_layers || (slot > 0 && layer_idx <= ple_layers[slot - 1]) {
                    return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                        "ple.layers entry {layer_idx} is out of range or not strictly ascending"
                    )));
                }
                engram_slot_for_layer[layer_idx] = Some(slot);
            }
            for (c, (&off, &sz)) in head_offsets.iter().zip(head_vocab_sizes.iter()).enumerate() {
                if sz < 2 || off.checked_add(sz).is_none_or(|end| end > i32::MAX as u64) {
                    return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                        "engram head {c} has invalid bucket range offset={off} vocab_size={sz}"
                    )));
                }
            }
            Some(DeepSeekV4EngramConfig {
                layers: ple_layers,
                ngram_size,
                heads_per_ngram,
                head_dim,
                layer_multipliers,
                head_offsets,
                head_vocab_sizes,
                pad_token_id,
                token_map,
            })
        };

        let vocab_from_tokens = file
            .metadata("tokenizer.ggml.tokens")
            .and_then(GgufMetadataValue::as_string_array)
            .map(<[String]>::len);
        let vocab_size = vocab_from_tensor
            .or(vocab_from_tokens)
            .or_else(|| engram.as_ref().map(|e| e.token_map.len()))
            .ok_or(DeepSeekV4ConfigError::MissingKey("tokenizer.ggml.tokens"))?;

        let cfg = Self {
            vocab_size,
            max_context_length,
            hidden_size,
            num_layers,
            dense_intermediate_size,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rms_eps,
            q_lora_rank,
            sliding_window,
            output_group_count,
            output_lora_rank,
            compress_ratios,
            kv_source_layers,
            kv_src_for_layer,
            topk_src_for_layer,
            engram_slot_for_layer,
            indexer: DeepSeekV4IndexerConfig {
                num_heads: indexer_num_heads,
                key_length: indexer_key_length,
                top_k: indexer_top_k,
                source_layers: indexer_source_layers,
                candidate_source_layer,
                candidate_top_k_blocks,
                candidate_block_size,
            },
            mhc: DeepSeekV4MhcConfig {
                count: hc_count,
                sinkhorn_iterations: hc_iters,
                epsilon: hc_eps,
            },
            moe: DeepSeekV4MoeConfig {
                num_experts,
                num_experts_used,
                expert_intermediate_size,
                shared_expert_count,
                gating_func,
                weights_norm,
                weights_scale,
                group_count,
                group_used_count,
                swiglu_clamp_exp,
                swiglu_clamp_shexp,
            },
            rope: DeepSeekV4RopeConfig {
                rotary_dim,
                freq_base: rope_freq_base,
                compress_freq_base,
                scaling_type,
                scaling_factor,
                original_context_length,
                finetuned,
                yarn_ext_factor,
                yarn_attn_factor,
                yarn_beta_fast,
                yarn_beta_slow,
            },
            engram,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate all structural invariants (works for both 40L 5120D and tiny synthetic configs).
    pub fn validate(&self) -> Result<(), DeepSeekV4ConfigError> {
        if self.vocab_size == 0
            || self.max_context_length == 0
            || self.hidden_size == 0
            || self.num_layers == 0
            || self.num_q_heads == 0
            || self.head_dim == 0
            || self.q_lora_rank == 0
            || self.sliding_window == 0
            || self.output_group_count == 0
            || self.output_lora_rank == 0
        {
            return Err(DeepSeekV4ConfigError::InvalidGeometry(
                "core model dimensions must all be non-zero".to_owned(),
            ));
        }
        if self.num_kv_heads != 1 {
            return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                "deepseek41 requires head_count_kv == 1, got {}",
                self.num_kv_heads
            )));
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                "rms_eps must be positive and finite, got {}",
                self.rms_eps
            )));
        }
        if !self.head_dim.is_multiple_of(8) {
            return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                "head_dim ({}) must be a multiple of 8 for 16-byte F16/F32 buffer alignment",
                self.head_dim
            )));
        }
        if self.indexer.key_length == 0 || !self.indexer.key_length.is_multiple_of(8) {
            return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                "indexer.key_length ({}) must be non-zero and a multiple of 8 for 16-byte F16/F32 buffer alignment",
                self.indexer.key_length
            )));
        }
        if !(self.num_q_heads * self.head_dim).is_multiple_of(self.output_group_count) {
            return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                "num_q_heads * head_dim ({}) must be divisible by output_group_count ({})",
                self.num_q_heads * self.head_dim,
                self.output_group_count
            )));
        }
        if self.rope.rotary_dim == 0
            || !self.rope.rotary_dim.is_multiple_of(2)
            || self.rope.rotary_dim > self.head_dim
            || self.rope.rotary_dim > self.indexer.key_length
        {
            return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                "rotary_dim ({}) must be positive, even, and <= head_dim ({}) & indexer.key_length ({})",
                self.rope.rotary_dim, self.head_dim, self.indexer.key_length
            )));
        }
        if self.moe.num_experts == 0
            || self.moe.num_experts_used == 0
            || self.moe.num_experts_used > self.moe.num_experts
            || self.moe.expert_intermediate_size == 0
        {
            return Err(DeepSeekV4ConfigError::InvalidGeometry(
                "invalid MoE expert_count / expert_used_count / expert_feed_forward_length"
                    .to_owned(),
            ));
        }
        if self.moe.group_count > 1
            && (!self.moe.num_experts.is_multiple_of(self.moe.group_count)
                || self.moe.group_used_count == 0
                || self.moe.group_used_count > self.moe.group_count)
        {
            return Err(DeepSeekV4ConfigError::InvalidGeometry(format!(
                "invalid noaux_tc group_count={} group_used_count={} for num_experts={}",
                self.moe.group_count, self.moe.group_used_count, self.moe.num_experts
            )));
        }
        Ok(())
    }

    /// Resolve the per-layer [`YarnRopeConfig`] matching `deepseek41.cpp:598-604`.
    ///
    /// Layers with `compress_ratios[layer_idx] == 0` use plain RoPE (`rope.freq_base`);
    /// layers with `compress_ratios[layer_idx] != 0` use YaRN (`compress_freq_base`) with
    /// `attn_factor = yarn_cancel_mscale_attn_factor(freq_scale, ext_factor)`.
    pub fn yarn_rope_config_for_layer(&self, layer_idx: usize) -> YarnRopeConfig {
        let ratio = self.compress_ratios.get(layer_idx).copied().unwrap_or(0);
        if ratio == 0 {
            return YarnRopeConfig::plain(self.rope.freq_base);
        }
        let freq_scale = if self.rope.scaling_factor > 0.0 {
            1.0 / self.rope.scaling_factor
        } else {
            1.0
        };
        let ext_factor = self.rope.yarn_ext_factor;
        let attn_factor = yarn_cancel_mscale_attn_factor(freq_scale, ext_factor);
        YarnRopeConfig {
            freq_base: self.rope.compress_freq_base,
            freq_scale,
            ext_factor,
            attn_factor,
            beta_fast: self.rope.yarn_beta_fast,
            beta_slow: self.rope.yarn_beta_slow,
            orig_ctx: self.rope.original_context_length,
        }
    }

    /// Exact per-session GPU state byte geometry (SWA rings + compressed KV + indexer keys
    /// + odd-token carry + Engram history) for `genie plan` and `engine` budgeting.
    ///
    /// `swa_chunk_headroom` is the extra ring slots kept beyond `sliding_window` to prevent
    /// in-flight chunk overwrites (e.g. `128`).
    pub fn session_state_bytes(&self, max_context_tokens: usize, swa_chunk_headroom: usize) -> u64 {
        let swa_slots = self.sliding_window.saturating_add(swa_chunk_headroom) as u64;
        let swa_bytes = (self.num_layers as u64)
            .saturating_mul(swa_slots)
            .saturating_mul(self.head_dim as u64)
            .saturating_mul(2);

        let mut comp_bytes = 0u64;
        let mut carry_bytes = 0u64;
        for &src_layer in &self.kv_source_layers {
            let ratio = self.compress_ratios[src_layer].max(1);
            let max_comp = max_context_tokens.div_ceil(ratio) as u64;
            let row_elems = (self.head_dim + self.indexer.key_length) as u64;
            comp_bytes =
                comp_bytes.saturating_add(max_comp.saturating_mul(row_elems).saturating_mul(2));
            if ratio > 1 {
                // carry_kv + carry_score in FP32
                carry_bytes = carry_bytes.saturating_add((self.head_dim as u64).saturating_mul(8));
            }
        }
        swa_bytes
            .saturating_add(comp_bytes)
            .saturating_add(carry_bytes)
    }

    /// Exact backbone weight bytes mapped into GPU UMA, strictly excluding
    /// external NVMe `per_layer_token_embd.weight`.
    pub fn backbone_weight_bytes(shards: &GgufShardSet) -> u64 {
        let mut total = 0u64;
        for name in shards.tensor_names() {
            if name == PLE_TENSOR_NAME {
                continue;
            }
            if let Some(t) = shards.tensor(name) {
                total = total.saturating_add(t.info.byte_len);
            }
        }
        total
    }

    /// Exact external NVMe Engram byte footprint (`per_layer_token_embd.weight`),
    /// kept completely out of GPU UMA weight budgets.
    pub fn engram_nvme_bytes(shards: &GgufShardSet) -> u64 {
        shards
            .tensor(PLE_TENSOR_NAME)
            .map_or(0, |t| t.info.byte_len)
    }

    /// Returns `true` when `name` is one of the 3D routed MoE expert tensors
    /// (`blk.{i}.ffn_{gate,up,down}_exps.weight`) eligible for `MoeSlotPool` streaming.
    pub fn is_routed_expert_tensor_name(name: &str) -> bool {
        name.starts_with("blk.")
            && (name.ends_with(".ffn_gate_exps.weight")
                || name.ends_with(".ffn_up_exps.weight")
                || name.ends_with(".ffn_down_exps.weight"))
    }

    /// Exact byte footprint of all non-expert backbone tensors (excluding both
    /// external NVMe Engram and 3D routed MoE expert tensors).
    pub fn non_expert_backbone_bytes(shards: &GgufShardSet) -> u64 {
        let mut total = 0u64;
        for name in shards.tensor_names() {
            if name == PLE_TENSOR_NAME || Self::is_routed_expert_tensor_name(name) {
                continue;
            }
            if let Some(t) = shards.tensor(name) {
                total = total.saturating_add(t.info.byte_len);
            }
        }
        total
    }

    /// Exact byte footprint of all 3D routed MoE expert tensors across backbone layers.
    pub fn routed_expert_backbone_bytes(shards: &GgufShardSet) -> u64 {
        let mut total = 0u64;
        for name in shards.tensor_names() {
            if Self::is_routed_expert_tensor_name(name) {
                if let Some(t) = shards.tensor(name) {
                    total = total.saturating_add(t.info.byte_len);
                }
            }
        }
        total
    }

    /// Build per-layer [`LayerExpertSpec`] descriptors (using 16-byte-aligned split
    /// slot strides for `gate`, `up`, and `down`) for `blocks::moe_cache` residency
    /// planning and `MoeSlotPool` allocation.
    pub fn moe_layer_specs(
        &self,
        shards: &GgufShardSet,
    ) -> Result<Vec<LayerExpertSpec>, DeepSeekV4ConfigError> {
        let n_exp = self.moe.num_experts;
        let top_k = self.moe.num_experts_used;
        let h = self.hidden_size;
        let exp_ff = self.moe.expert_intermediate_size;
        if n_exp == 0 || top_k == 0 || exp_ff == 0 {
            return Ok(Vec::new());
        }
        let mut specs = Vec::with_capacity(self.num_layers);
        for i in 0..self.num_layers {
            let slot_stride =
                |suffix: &str, out_f: usize| -> Result<usize, DeepSeekV4ConfigError> {
                    let name = format!("blk.{i}.{suffix}");
                    let entry = shards.tensor(&name).ok_or_else(|| {
                        DeepSeekV4ConfigError::InvalidGeometry(format!(
                            "missing routed MoE tensor '{name}' for residency planning"
                        ))
                    })?;
                    let row_bytes = entry.info.row_bytes().map_err(|err| {
                        DeepSeekV4ConfigError::InvalidGeometry(format!(
                            "invalid row_bytes for '{name}': {err}"
                        ))
                    })?;
                    let raw_expert_bytes = row_bytes
                        .checked_mul(out_f as u64)
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(|| {
                            DeepSeekV4ConfigError::InvalidGeometry(format!(
                                "expert byte stride overflow for '{name}'"
                            ))
                        })?;
                    raw_expert_bytes
                        .checked_add(15)
                        .map(|v| v & !15usize)
                        .ok_or_else(|| {
                            DeepSeekV4ConfigError::InvalidGeometry(format!(
                                "aligned expert slot stride overflow for '{name}'"
                            ))
                        })
                };
            let gate_stride = slot_stride("ffn_gate_exps.weight", exp_ff)?;
            let up_stride = slot_stride("ffn_up_exps.weight", exp_ff)?;
            let down_stride = slot_stride("ffn_down_exps.weight", h)?;
            let bytes_per_expert = gate_stride
                .checked_add(up_stride)
                .and_then(|s| s.checked_add(down_stride))
                .ok_or_else(|| {
                    DeepSeekV4ConfigError::InvalidGeometry(format!(
                        "layer {i} bytes_per_expert overflow"
                    ))
                })?;
            specs.push(LayerExpertSpec {
                num_experts: n_exp,
                top_k,
                bytes_per_expert,
                visit_weight: 1,
            });
        }
        Ok(specs)
    }
}

// ---------------------------------------------------------------------------
// Metadata extraction helpers
// ---------------------------------------------------------------------------

fn req_str<'a>(file: &'a GgufFile, key: &'static str) -> Result<&'a str, DeepSeekV4ConfigError> {
    let val = file
        .metadata(key)
        .ok_or(DeepSeekV4ConfigError::MissingKey(key))?;
    val.as_str()
        .ok_or_else(|| DeepSeekV4ConfigError::InvalidKey {
            key,
            reason: format!("expected string, got {:?}", val.value_type()),
        })
}

fn opt_str<'a>(
    file: &'a GgufFile,
    key: &'static str,
) -> Result<Option<&'a str>, DeepSeekV4ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    val.as_str()
        .map(Some)
        .ok_or_else(|| DeepSeekV4ConfigError::InvalidKey {
            key,
            reason: format!("expected string, got {:?}", val.value_type()),
        })
}

fn req_usize(file: &GgufFile, key: &'static str) -> Result<usize, DeepSeekV4ConfigError> {
    let val = file
        .metadata(key)
        .ok_or(DeepSeekV4ConfigError::MissingKey(key))?;
    val.as_usize()
        .ok_or_else(|| DeepSeekV4ConfigError::InvalidKey {
            key,
            reason: format!("expected non-negative integer, got {:?}", val.value_type()),
        })
}

fn opt_usize(file: &GgufFile, key: &'static str) -> Result<Option<usize>, DeepSeekV4ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    val.as_usize()
        .map(Some)
        .ok_or_else(|| DeepSeekV4ConfigError::InvalidKey {
            key,
            reason: format!("expected non-negative integer, got {:?}", val.value_type()),
        })
}

fn req_u32(file: &GgufFile, key: &'static str) -> Result<u32, DeepSeekV4ConfigError> {
    let v = req_usize(file, key)?;
    u32::try_from(v).map_err(|_| DeepSeekV4ConfigError::InvalidKey {
        key,
        reason: format!("value {v} exceeds u32"),
    })
}

fn opt_u32(file: &GgufFile, key: &'static str) -> Result<Option<u32>, DeepSeekV4ConfigError> {
    match opt_usize(file, key)? {
        None => Ok(None),
        Some(v) => u32::try_from(v)
            .map(Some)
            .map_err(|_| DeepSeekV4ConfigError::InvalidKey {
                key,
                reason: format!("value {v} exceeds u32"),
            }),
    }
}

fn opt_i32(file: &GgufFile, key: &'static str) -> Result<Option<i32>, DeepSeekV4ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    let parsed = match *val {
        GgufMetadataValue::I32(v) => Some(v),
        GgufMetadataValue::I64(v) => i32::try_from(v).ok(),
        GgufMetadataValue::U32(v) => i32::try_from(v).ok(),
        GgufMetadataValue::U64(v) => i32::try_from(v).ok(),
        GgufMetadataValue::I16(v) => Some(i32::from(v)),
        GgufMetadataValue::U16(v) => Some(i32::from(v)),
        GgufMetadataValue::I8(v) => Some(i32::from(v)),
        GgufMetadataValue::U8(v) => Some(i32::from(v)),
        _ => None,
    };
    parsed
        .map(Some)
        .ok_or_else(|| DeepSeekV4ConfigError::InvalidKey {
            key,
            reason: format!(
                "expected i32-compatible integer, got {:?}",
                val.value_type()
            ),
        })
}

fn req_f32(file: &GgufFile, key: &'static str) -> Result<f32, DeepSeekV4ConfigError> {
    opt_f32(file, key)?.ok_or(DeepSeekV4ConfigError::MissingKey(key))
}

fn opt_f32(file: &GgufFile, key: &'static str) -> Result<Option<f32>, DeepSeekV4ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    let v = match *val {
        GgufMetadataValue::F32(f) => f,
        GgufMetadataValue::F64(f) => f as f32,
        GgufMetadataValue::U32(u) => u as f32,
        GgufMetadataValue::I32(i) => i as f32,
        _ => {
            return Err(DeepSeekV4ConfigError::InvalidKey {
                key,
                reason: format!("expected float, got {:?}", val.value_type()),
            })
        }
    };
    if !v.is_finite() {
        return Err(DeepSeekV4ConfigError::InvalidKey {
            key,
            reason: format!("expected finite float, got {v}"),
        });
    }
    Ok(Some(v))
}

fn opt_bool(file: &GgufFile, key: &'static str) -> Result<Option<bool>, DeepSeekV4ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    val.as_bool()
        .map(Some)
        .ok_or_else(|| DeepSeekV4ConfigError::InvalidKey {
            key,
            reason: format!("expected bool, got {:?}", val.value_type()),
        })
}

fn parse_head_count_kv(file: &GgufFile, num_layers: usize) -> Result<usize, DeepSeekV4ConfigError> {
    const KEY: &str = "deepseek41.attention.head_count_kv";
    let val = file
        .metadata(KEY)
        .ok_or(DeepSeekV4ConfigError::MissingKey(KEY))?;
    if let Some(n) = val.as_usize() {
        return Ok(n);
    }
    if let Some(arr) = val.as_u32_array() {
        if arr.len() != num_layers || arr.is_empty() {
            return Err(DeepSeekV4ConfigError::InvalidKey {
                key: KEY,
                reason: format!("expected length {num_layers}, got {}", arr.len()),
            });
        }
        let first = arr[0] as usize;
        if arr.iter().any(|&v| v as usize != first) {
            return Err(DeepSeekV4ConfigError::InvalidKey {
                key: KEY,
                reason: "head_count_kv array must be uniform".to_owned(),
            });
        }
        return Ok(first);
    }
    Err(DeepSeekV4ConfigError::InvalidKey {
        key: KEY,
        reason: format!("expected u32 or u32 array, got {:?}", val.value_type()),
    })
}

fn parse_per_layer_f32(
    file: &GgufFile,
    key: &'static str,
    num_layers: usize,
    default: f32,
) -> Result<Vec<f32>, DeepSeekV4ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(vec![default; num_layers]);
    };
    if let Some(arr) = val.as_f32_array() {
        if arr.len() < num_layers {
            return Err(DeepSeekV4ConfigError::InvalidKey {
                key,
                reason: format!("expected at least {num_layers} floats, got {}", arr.len()),
            });
        }
        let active = &arr[..num_layers];
        if active.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(DeepSeekV4ConfigError::InvalidKey {
                key,
                reason: "entries must be finite and positive".to_owned(),
            });
        }
        return Ok(active.to_vec());
    }
    let scalar = opt_f32(file, key)?.unwrap_or(default);
    if scalar <= 0.0 {
        return Err(DeepSeekV4ConfigError::InvalidKey {
            key,
            reason: format!("expected positive float, got {scalar}"),
        });
    }
    Ok(vec![scalar; num_layers])
}

fn req_usize_array(
    file: &GgufFile,
    key: &'static str,
) -> Result<Vec<usize>, DeepSeekV4ConfigError> {
    opt_usize_array(file, key)?.ok_or(DeepSeekV4ConfigError::MissingKey(key))
}

fn opt_usize_array(
    file: &GgufFile,
    key: &'static str,
) -> Result<Option<Vec<usize>>, DeepSeekV4ConfigError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    let arr = val
        .as_array()
        .ok_or_else(|| DeepSeekV4ConfigError::InvalidKey {
            key,
            reason: format!("expected array, got {:?}", val.value_type()),
        })?;
    let mut out = Vec::with_capacity(arr.len());
    match arr {
        GgufMetadataArray::U32(v) => out.extend(v.iter().map(|&x| x as usize)),
        GgufMetadataArray::U64(v) => {
            for &x in v {
                out.push(
                    usize::try_from(x).map_err(|_| DeepSeekV4ConfigError::InvalidKey {
                        key,
                        reason: format!("element {x} overflows usize"),
                    })?,
                );
            }
        }
        GgufMetadataArray::I32(v) => {
            for &x in v {
                out.push(
                    usize::try_from(x).map_err(|_| DeepSeekV4ConfigError::InvalidKey {
                        key,
                        reason: format!("negative element {x}"),
                    })?,
                );
            }
        }
        GgufMetadataArray::I64(v) => {
            for &x in v {
                out.push(
                    usize::try_from(x).map_err(|_| DeepSeekV4ConfigError::InvalidKey {
                        key,
                        reason: format!("invalid element {x}"),
                    })?,
                );
            }
        }
        other => {
            return Err(DeepSeekV4ConfigError::InvalidKey {
                key,
                reason: format!("expected integer array, got {:?}", other.element_type()),
            })
        }
    }
    Ok(Some(out))
}

fn req_u64_array(file: &GgufFile, key: &'static str) -> Result<Vec<u64>, DeepSeekV4ConfigError> {
    let val = file
        .metadata(key)
        .ok_or(DeepSeekV4ConfigError::MissingKey(key))?;
    let arr = val
        .as_array()
        .ok_or_else(|| DeepSeekV4ConfigError::InvalidKey {
            key,
            reason: format!("expected array, got {:?}", val.value_type()),
        })?;
    match arr {
        GgufMetadataArray::U64(v) => Ok(v.clone()),
        GgufMetadataArray::U32(v) => Ok(v.iter().map(|&x| u64::from(x)).collect()),
        GgufMetadataArray::I64(v) => v
            .iter()
            .map(|&x| {
                u64::try_from(x).map_err(|_| DeepSeekV4ConfigError::InvalidKey {
                    key,
                    reason: format!("negative element {x}"),
                })
            })
            .collect(),
        other => Err(DeepSeekV4ConfigError::InvalidKey {
            key,
            reason: format!("expected u64 array, got {:?}", other.element_type()),
        }),
    }
}

fn req_i32_array(file: &GgufFile, key: &'static str) -> Result<Vec<i32>, DeepSeekV4ConfigError> {
    let val = file
        .metadata(key)
        .ok_or(DeepSeekV4ConfigError::MissingKey(key))?;
    val.as_i32_array()
        .map(<[i32]>::to_vec)
        .ok_or_else(|| DeepSeekV4ConfigError::InvalidKey {
            key,
            reason: format!("expected i32 array, got {:?}", val.value_type()),
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canonical_40l_config() -> DeepSeekV4FlashConfig {
        let mut compress_ratios = vec![0usize; 40];
        for r in compress_ratios.iter_mut().take(20).skip(2) {
            *r = 2;
        }
        for r in compress_ratios.iter_mut().skip(20) {
            *r = 1;
        }
        let kv_source_layers = vec![2, 8, 14, 20];
        let mut kv_src_for_layer = vec![None; 40];
        for (il, slot) in kv_src_for_layer.iter_mut().enumerate().skip(2) {
            *slot = kv_source_layers.iter().copied().rfind(|&s| s <= il);
        }
        let idx_sources = vec![2, 8, 14, 20, 24, 28, 32, 36];
        let mut topk_src_for_layer = vec![None; 40];
        for (il, slot) in topk_src_for_layer.iter_mut().enumerate().skip(2) {
            *slot = idx_sources.iter().copied().rfind(|&s| s <= il);
        }
        let mut engram_slot_for_layer = vec![None; 40];
        engram_slot_for_layer[1] = Some(0);
        engram_slot_for_layer[14] = Some(1);

        DeepSeekV4FlashConfig {
            vocab_size: 129_280,
            max_context_length: 131_072,
            hidden_size: 5120,
            num_layers: 40,
            dense_intermediate_size: 0,
            num_q_heads: 64,
            num_kv_heads: 1,
            head_dim: 512,
            rms_eps: 1e-20,
            q_lora_rank: 1280,
            sliding_window: 128,
            output_group_count: 8,
            output_lora_rank: 1024,
            compress_ratios,
            kv_source_layers,
            kv_src_for_layer,
            topk_src_for_layer,
            engram_slot_for_layer,
            indexer: DeepSeekV4IndexerConfig {
                num_heads: 32,
                key_length: 128,
                top_k: 512,
                source_layers: idx_sources,
                candidate_source_layer: Some(20),
                candidate_top_k_blocks: 2048,
                candidate_block_size: 8,
            },
            mhc: DeepSeekV4MhcConfig {
                count: 4,
                sinkhorn_iterations: 20,
                epsilon: 1e-6,
            },
            moe: DeepSeekV4MoeConfig {
                num_experts: 384,
                num_experts_used: 6,
                expert_intermediate_size: 2304,
                shared_expert_count: 1,
                gating_func: EXPERT_GATING_SQRTSOFTPLUS,
                weights_norm: true,
                weights_scale: 1.0,
                group_count: 0,
                group_used_count: 0,
                swiglu_clamp_exp: vec![10.0; 40],
                swiglu_clamp_shexp: vec![10.0; 40],
            },
            rope: DeepSeekV4RopeConfig {
                rotary_dim: 64,
                freq_base: 10_000.0,
                compress_freq_base: 10_000.0,
                scaling_type: "yarn".to_owned(),
                scaling_factor: 32.0,
                original_context_length: 4096,
                finetuned: true,
                yarn_ext_factor: 1.0,
                yarn_attn_factor: 1.0,
                yarn_beta_fast: 32.0,
                yarn_beta_slow: 1.0,
            },
            engram: None,
        }
    }

    #[test]
    fn canonical_40l_budget_and_yarn_layer_schedule() {
        let cfg = canonical_40l_config();
        cfg.validate().unwrap();

        // L0-1 use plain RoPE; L2-39 use YaRN with canceled mscale.
        let r0 = cfg.yarn_rope_config_for_layer(0);
        assert_eq!(r0.ext_factor, 0.0);
        assert_eq!(r0.attn_factor, 1.0);
        let r2 = cfg.yarn_rope_config_for_layer(2);
        assert_eq!(r2.ext_factor, 1.0);
        assert!((r2.freq_scale - 1.0 / 32.0).abs() < 1e-7);
        assert!((r2.attn_factor - yarn_cancel_mscale_attn_factor(1.0 / 32.0, 1.0)).abs() < 1e-7);

        // 131K session state fits well under 1 GiB (4 shared KV sources + 40 SWA rings).
        let bytes_131k = cfg.session_state_bytes(131_072, 128);
        assert!(
            bytes_131k > 350 * 1024 * 1024 && bytes_131k < 600 * 1024 * 1024,
            "unexpected 131K session bytes: {bytes_131k}"
        );

        // Reject invalid head_count_kv != 1
        let mut bad = cfg.clone();
        bad.num_kv_heads = 2;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn rejects_unaligned_head_dim_and_indexer_key_length() {
        let cfg = canonical_40l_config();

        // head_dim not divisible by 8 (even when num_q_heads * head_dim is divisible by output_group_count)
        let mut bad_hd = cfg.clone();
        bad_hd.head_dim = 68;
        bad_hd.rope.rotary_dim = 64;
        let err_hd = bad_hd
            .validate()
            .expect_err("unaligned head_dim must fail validation");
        assert!(
            matches!(err_hd, DeepSeekV4ConfigError::InvalidGeometry(ref msg) if msg.contains("head_dim")),
            "unexpected error: {err_hd:?}"
        );

        // indexer.key_length not divisible by 8
        let mut bad_ik = cfg.clone();
        bad_ik.indexer.key_length = 68;
        bad_ik.rope.rotary_dim = 64;
        let err_ik = bad_ik
            .validate()
            .expect_err("unaligned indexer.key_length must fail validation");
        assert!(
            matches!(err_ik, DeepSeekV4ConfigError::InvalidGeometry(ref msg) if msg.contains("indexer.key_length")),
            "unexpected error: {err_ik:?}"
        );

        // indexer.key_length == 0
        let mut zero_ik = cfg;
        zero_ik.indexer.key_length = 0;
        let err_zero = zero_ik
            .validate()
            .expect_err("zero indexer.key_length must fail validation");
        assert!(
            matches!(err_zero, DeepSeekV4ConfigError::InvalidGeometry(ref msg) if msg.contains("indexer.key_length")),
            "unexpected error: {err_zero:?}"
        );
    }

    #[test]
    fn vision_config_validates_deepseek41v_metadata_and_maps_preprocess_config() {
        let meta = MmprojHeaderMetadata {
            general_architecture: "clip".to_owned(),
            general_type: "mmproj".to_owned(),
            projector_type: VISION_PROJECTOR_TYPE.to_owned(),
            has_vision_encoder: true,
            embedding_length: 1024,
            block_count: 32,
            head_count: 16,
            feed_forward_length: 2816,
            patch_size: 14,
            image_size: 672,
            image_min_pixels: Some(295_936),
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            layer_norm_epsilon: 1e-6,
            projector_scale_factor: 3,
            spatial_merge_size: None,
            projection_dim: 5120,
            use_silu: true,
            precision: MmprojPrecision::Bf16,
            file_size_bytes: 972_000_000,
            tensor_count: 298,
        };

        let vc = DeepSeekV4VisionConfig::from_mmproj_metadata(&meta, 5120).expect("valid config");
        assert_eq!(vc.head_dim, 64);
        assert_eq!(vc.patch_in_features(), 588);
        assert_eq!(vc.aligner_in_features(), 9216);
        assert_eq!(vc.rope_theta, DEFAULT_VISION_ROPE_THETA);
        let pre = vc.preprocess_config();
        assert_eq!(pre.patch_size, 14);
        assert_eq!(pre.merge_size, 3);
        assert_eq!(pre.image_min_pixels, 295_936);
        assert_eq!(pre.max_image_tokens, DEFAULT_VISION_MAX_IMAGE_TOKENS);

        // Wrong projector_type fails.
        let mut wrong_proj = meta.clone();
        wrong_proj.projector_type = "deepseek4v".to_owned();
        assert!(DeepSeekV4VisionConfig::from_mmproj_metadata(&wrong_proj, 5120).is_err());

        // Mismatched backbone projection_dim fails.
        assert!(DeepSeekV4VisionConfig::from_mmproj_metadata(&meta, 4096).is_err());

        // head_dim not divisible by 4 fails.
        let mut odd_head = meta;
        odd_head.embedding_length = 96;
        odd_head.head_count = 16; // head_dim = 6
        assert!(DeepSeekV4VisionConfig::from_mmproj_metadata(&odd_head, 5120).is_err());
    }
}
