#![forbid(unsafe_code)]

//! DeepSeek-V4.1-Flash DSpark (`general.architecture = "dflash"`) 3-layer
//! speculative drafter with zero-copy `MAP_PRIVATE` GGUF `MXFP4` (`17 B` / `32`
//! elements) MoE weights, single-pass lagged 4-stream Sinkhorn-20 mHC,
//! non-causal block-uniform `SWA-128` + `DeRoPE`, chained GPU `markov_w1/w2`,
//! and pre-norm `conf_proj` confidence early stopping.
//!
//! Shares the target [`DeepSeekV4FlashModel`]'s `token_embd.weight` and
//! `output.weight` (`lm_head`) without duplicating vocabulary tables in UMA.

use std::collections::BTreeMap;
use std::fmt;
use std::mem::size_of;
use std::path::Path;
use std::sync::{Arc, Mutex};

use blocks::engram::f16_to_f32;
use blocks::gguf::{
    GgmlType, GgufError, GgufFile, GgufMetadataArray, GgufMetadataValue, GgufTensorInfo,
};
use metal::metallib::{GGML_LINEAR_KERNELS, GGML_MOE_KERNELS};
use metal::nn::ggml_linear::{
    encode_ggml_f32_to_f16, encode_ggml_linear, GgmlLinearScratch, GgmlLinearShape, GgmlWeight,
    GgmlWeightFormat,
};
use metal::nn::ihc_engram::{
    encode_ihc_expand_4stream, encode_mhc_post_combine, encode_mhc_pre_collapse,
    encode_mhc_sinkhorn_mixes, required_ihc_engram_kernels, MhcSinkhornShape, IHC_NUM_STREAMS,
};
use metal::nn::loop_ops::{
    encode_add_f32, encode_bf16_matmul_f32, encode_copy_f32, encode_f32_matmul_row,
    required_loop_ops_kernels, MoeActivationKind, MoeGroupedWorkspace, MoeRouterConfig,
    MoeRoutingFunc,
};
use metal::nn::mla::{
    encode_grouped_linear, encode_hybrid_kv_attn, encode_rope_trailing_yarn_f32,
    encode_transpose_gtd_to_tgd_f32, encode_transpose_tgd_to_gtd_f32, required_mla_kernels,
    GroupedLinearShape, GroupedLinearWeightDtype, HybridKvAttnMode, HybridKvAttnShape,
    HybridKvDtype, TrailingYarnRopeShape, YarnRopeConfig, MAX_HYBRID_KV_HEAD_DIM,
};
use metal::nn::moe::{
    encode_ggml_moe, encode_pre_clamped_swiglu, required_ggml_moe_kernels, GgmlMoeFormat,
    GgmlMoeRouterLaunch, GgmlMoeWeightSlice, MoeCombineEpilogue,
};
use metal::nn::response_verify::{
    encode_sample_verify_entropy, required_response_verify_kernels,
    verify_entropy_partial_scratch_bytes, ResponsePenaltyConfig, VerifyAcceptMode,
    VerifyEntropyLaunch, MAX_RESPONSE_STOP_TOKENS, MAX_VERIFY_ENTROPY_ROWS,
};
use metal::nn::{
    encode_embed_gather_bf16, encode_embed_gather_f32, encode_rmsnorm, Buffer, Device, Encoder,
    GpuError, EMBED_GATHER_BF16_KERNEL, EMBED_GATHER_F32_KERNEL, F16_MATMUL_MMA_TILED_KERNEL,
    MMA_F32_TO_F16_KERNEL, RMSNORM_KERNEL,
};
use sha2::{Digest, Sha256};

use crate::cache::DsparkSwaSnapshot;
use crate::config::{
    DeepSeekV4FlashConfig, DEFAULT_MHC_EPS, DEFAULT_MHC_SINKHORN_ITERS, DEFAULT_RMS_EPS,
    DEFAULT_SWIGLU_CLAMP, EXPERT_GATING_SQRTSOFTPLUS,
};
use crate::mmap::{MappedShard, MmapError};
use crate::model::{DeepSeekV4FlashModel, DeepSeekV4ModelError};
use crate::weights::{DeepSeekV4WeightsError, DenseLinearWeight};

/// Canonical GGUF `general.architecture` identifier for DSpark / DFlash drafters.
pub const DSPARK_ARCHITECTURE: &str = "dflash";

/// Default maximum batched block tokens reserved in [`DsparkScratch`] (`8 lanes * 5`).
pub const DEFAULT_DSPARK_MAX_BLOCK_TOKENS: usize = 40;

/// Default maximum lanes supported in a single batched Markov chain launch.
pub const DEFAULT_DSPARK_MAX_LANES: usize = 8;

/// Finite logit penalty used when masking per-row banned tokens (`mask_eos_on_ignore_eos`)
/// inside `encode_sample_verify_entropy` on heterogeneous batches.
const ROW_BANNED_LOGIT_BIAS: f32 = -1.0e30;

/// Errors returned while loading, validating, or running a DSpark drafter.
#[derive(Debug)]
pub enum DsparkError {
    Gguf(GgufError),
    Mmap(MmapError),
    Weights(DeepSeekV4WeightsError),
    Model(DeepSeekV4ModelError),
    Gpu(GpuError),
    InvalidConfig(String),
    IncompatibleTarget(String),
    InvalidInput(String),
}

impl From<GgufError> for DsparkError {
    fn from(err: GgufError) -> Self {
        Self::Gguf(err)
    }
}

impl From<MmapError> for DsparkError {
    fn from(err: MmapError) -> Self {
        Self::Mmap(err)
    }
}

impl From<DeepSeekV4WeightsError> for DsparkError {
    fn from(err: DeepSeekV4WeightsError) -> Self {
        Self::Weights(err)
    }
}

impl From<DeepSeekV4ModelError> for DsparkError {
    fn from(err: DeepSeekV4ModelError) -> Self {
        Self::Model(err)
    }
}

impl From<GpuError> for DsparkError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

impl fmt::Display for DsparkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(err) => fmt::Display::fmt(err, f),
            Self::Mmap(err) => fmt::Display::fmt(err, f),
            Self::Weights(err) => fmt::Display::fmt(err, f),
            Self::Model(err) => fmt::Display::fmt(err, f),
            Self::Gpu(err) => fmt::Display::fmt(err, f),
            Self::InvalidConfig(msg) => write!(f, "invalid DSpark config: {msg}"),
            Self::IncompatibleTarget(msg) => write!(f, "incompatible DSpark target: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid DSpark input: {msg}"),
        }
    }
}

impl std::error::Error for DsparkError {}

/// Open and parse a DSpark GGUF file's [`DsparkConfig`] without mapping weights to GPU.
pub fn open_dspark_config(path: impl AsRef<Path>) -> Result<DsparkConfig, DsparkError> {
    let file = GgufFile::open(path)?;
    DsparkConfig::from_gguf(&file)
}

/// Return `true` when `path` is a `dflash` speculative drafter GGUF file (or an
/// unreadable/truncated file whose filename carries a `dspark`/`dflash` hint),
/// so ColdTier `weights_key` derivation ignores sibling drafter sidecars.
pub fn is_dspark_sidecar_gguf(path: &Path) -> bool {
    match GgufFile::open(path) {
        Ok(file) => file.is_speculator_draft(),
        Err(_) => path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(blocks::gguf::is_dspark_filename_hint),
    }
}

/// Kernel-list collector for callers opening a [`Device`] that will run [`DsparkDrafter`].
pub fn required_dspark_kernels() -> Vec<&'static str> {
    let mut out = Vec::new();
    let mut push = |name: &'static str| {
        if !out.contains(&name) {
            out.push(name);
        }
    };
    for k in [
        RMSNORM_KERNEL,
        EMBED_GATHER_BF16_KERNEL,
        EMBED_GATHER_F32_KERNEL,
        MMA_F32_TO_F16_KERNEL,
        F16_MATMUL_MMA_TILED_KERNEL,
        "moe_f32_to_f16_sat",
    ] {
        push(k);
    }
    for &k in GGML_LINEAR_KERNELS {
        push(k);
    }
    for &k in GGML_MOE_KERNELS {
        push(k);
    }
    for k in required_ggml_moe_kernels() {
        push(k);
    }
    for k in required_loop_ops_kernels() {
        push(k);
    }
    for k in required_mla_kernels() {
        push(k);
    }
    for k in required_ihc_engram_kernels() {
        push(k);
    }
    for k in required_response_verify_kernels() {
        push(k);
    }
    out
}

/// Validated configuration parsed from a DeepSeek-V4.1-Flash DSpark GGUF file.
#[derive(Debug, Clone, PartialEq)]
pub struct DsparkConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub markov_rank: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub q_lora_rank: usize,
    pub output_group_count: usize,
    pub output_lora_rank: usize,
    pub sliding_window: usize,
    pub num_experts: usize,
    pub num_experts_used: usize,
    pub expert_intermediate_size: usize,
    pub shared_expert_count: usize,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub expert_gating_func: u32,
    pub swiglu_clamp_exp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,
    pub mhc_count: usize,
    pub mhc_sinkhorn_iterations: usize,
    pub mhc_epsilon: f32,
    pub mhc_single_pass: bool,
    pub block_size: usize,
    pub target_layers: Vec<usize>,
    pub sample_from_anchor: bool,
    pub has_confidence_head: bool,
    pub mask_token_id: u32,
    /// Deterministic SHA-256 fingerprint over metadata and tensor descriptors.
    pub drafter_fingerprint: [u8; 32],
    /// Sum of tensor payload bytes inside the drafter GGUF.
    pub tensor_bytes: u64,
    /// Full file size mapped into UMA via `MAP_PRIVATE` zero-copy.
    pub mapped_file_bytes: u64,
}

impl DsparkConfig {
    /// Parse and validate a DeepSeek-V4.1-Flash DSpark configuration from `file`.
    pub fn from_gguf(file: &GgufFile) -> Result<Self, DsparkError> {
        let arch = file
            .metadata("general.architecture")
            .and_then(GgufMetadataValue::as_str)
            .ok_or_else(|| {
                DsparkError::InvalidConfig("missing 'general.architecture' key".to_owned())
            })?;
        if arch != DSPARK_ARCHITECTURE {
            return Err(DsparkError::InvalidConfig(format!(
                "expected general.architecture='{DSPARK_ARCHITECTURE}', got '{arch}'"
            )));
        }

        let num_layers = req_usize(file, "dflash.block_count")?;
        let hidden_size = req_usize(file, "dflash.embedding_length")?;
        let num_q_heads = req_usize(file, "dflash.attention.head_count")?;
        let num_kv_heads = opt_usize(file, "dflash.attention.head_count_kv")?.unwrap_or(1);
        let head_dim = req_usize(file, "dflash.attention.key_length")?;
        if let Some(v_dim) = opt_usize(file, "dflash.attention.value_length")? {
            if v_dim != head_dim {
                return Err(DsparkError::InvalidConfig(format!(
                    "dflash.attention.value_length ({v_dim}) != key_length ({head_dim})"
                )));
            }
        }
        let rotary_dim = req_usize(file, "dflash.rope.dimension_count")?;
        let rope_freq_base = opt_f32(file, "dflash.rope.freq_base")?.unwrap_or(10_000.0);
        let rms_eps =
            opt_f32(file, "dflash.attention.layer_norm_rms_epsilon")?.unwrap_or(DEFAULT_RMS_EPS);
        let q_lora_rank = req_usize(file, "dflash.attention.q_lora_rank")?;
        let output_group_count = req_usize(file, "dflash.attention.output_group_count")?;
        let output_lora_rank = req_usize(file, "dflash.attention.output_lora_rank")?;
        let sliding_window = req_usize(file, "dflash.attention.sliding_window")?;

        if let Some(ratios) = opt_usize_array(file, "dflash.attention.compress_ratios")? {
            if ratios.len() != num_layers {
                return Err(DsparkError::InvalidConfig(format!(
                    "dflash.attention.compress_ratios len {} != block_count {num_layers}",
                    ratios.len()
                )));
            }
            if ratios.iter().any(|&r| r != 0) {
                return Err(DsparkError::InvalidConfig(format!(
                    "DSpark requires uncompressed attention (compress_ratios all 0), got {ratios:?}"
                )));
            }
        }

        let num_experts = req_usize(file, "dflash.expert_count")?;
        let num_experts_used = req_usize(file, "dflash.expert_used_count")?;
        let expert_intermediate_size = match opt_usize_or_uniform_array(
            file,
            "dflash.expert_feed_forward_length",
            num_layers,
        )? {
            Some(v) => v,
            None => req_usize(file, "dflash.feed_forward_length")?,
        };
        let shared_expert_count = opt_usize(file, "dflash.expert_shared_count")?.unwrap_or(1);
        let expert_weights_scale = opt_f32(file, "dflash.expert_weights_scale")?.unwrap_or(1.0);
        let expert_weights_norm = opt_bool(file, "dflash.expert_weights_norm")?.unwrap_or(true);
        let expert_gating_func =
            opt_u32(file, "dflash.expert_gating_func")?.unwrap_or(EXPERT_GATING_SQRTSOFTPLUS);

        let swiglu_clamp_exp = opt_f32_scalar_or_array(
            file,
            "dflash.swiglu_clamp_exp",
            num_layers,
            DEFAULT_SWIGLU_CLAMP,
        )?;
        let swiglu_clamp_shexp = match file.metadata("dflash.swiglu_clamp_shexp") {
            Some(_) => opt_f32_scalar_or_array(
                file,
                "dflash.swiglu_clamp_shexp",
                num_layers,
                DEFAULT_SWIGLU_CLAMP,
            )?,
            None => swiglu_clamp_exp.clone(),
        };

        let mhc_count = req_usize(file, "dflash.hyper_connection.count")?;
        let mhc_sinkhorn_iterations =
            opt_usize(file, "dflash.hyper_connection.sinkhorn_iterations")?
                .unwrap_or(DEFAULT_MHC_SINKHORN_ITERS);
        let mhc_epsilon =
            opt_f32(file, "dflash.hyper_connection.epsilon")?.unwrap_or(DEFAULT_MHC_EPS);
        let mhc_single_pass =
            opt_bool(file, "dflash.hyper_connection.single_pass")?.unwrap_or(false);

        let block_size = req_usize(file, "dflash.block_size")?;
        let target_layers = opt_usize_array(file, "dflash.target_layers")?.ok_or_else(|| {
            DsparkError::InvalidConfig("missing required key 'dflash.target_layers'".to_owned())
        })?;
        let sample_from_anchor = opt_bool(file, "dflash.sample_from_anchor")?.unwrap_or(true);
        let has_conf_tensor = file.tensor("conf_proj.weight").is_some();
        let has_confidence_head =
            opt_bool(file, "dflash.has_confidence_head")?.unwrap_or(has_conf_tensor);
        if has_confidence_head && !has_conf_tensor {
            return Err(DsparkError::InvalidConfig(
                "dflash.has_confidence_head=true but 'conf_proj.weight' is absent".to_owned(),
            ));
        }

        let mask_token_id = match opt_u32(file, "tokenizer.ggml.mask_token_id")? {
            Some(id) => id,
            None => opt_u32(file, "dflash.mask_token_id")?.ok_or_else(|| {
                DsparkError::InvalidConfig(
                    "missing 'tokenizer.ggml.mask_token_id' (or 'dflash.mask_token_id')".to_owned(),
                )
            })?,
        };

        let markov_w1 = file.tensor("markov_w1.weight").ok_or_else(|| {
            DsparkError::InvalidConfig("missing required tensor 'markov_w1.weight'".to_owned())
        })?;
        if markov_w1.dims.len() != 2 {
            return Err(DsparkError::InvalidConfig(format!(
                "'markov_w1.weight' must be 2D [markov_rank, vocab_size], got {:?}",
                markov_w1.dims
            )));
        }
        let markov_rank = usize::try_from(markov_w1.dims[0])
            .map_err(|_| DsparkError::InvalidConfig("markov_w1 rank overflows usize".to_owned()))?;
        let vocab_size = usize::try_from(markov_w1.dims[1]).map_err(|_| {
            DsparkError::InvalidConfig("markov_w1 vocab_size overflows usize".to_owned())
        })?;

        let tensor_bytes: u64 = file.tensors.iter().map(|t| t.byte_len).sum();
        let mapped_file_bytes = file.file_len;
        let drafter_fingerprint = compute_drafter_fingerprint(file, &target_layers, block_size);

        let cfg = Self {
            num_layers,
            hidden_size,
            vocab_size,
            markov_rank,
            num_q_heads,
            num_kv_heads,
            head_dim,
            rotary_dim,
            rope_freq_base,
            rms_eps,
            q_lora_rank,
            output_group_count,
            output_lora_rank,
            sliding_window,
            num_experts,
            num_experts_used,
            expert_intermediate_size,
            shared_expert_count,
            expert_weights_scale,
            expert_weights_norm,
            expert_gating_func,
            swiglu_clamp_exp,
            swiglu_clamp_shexp,
            mhc_count,
            mhc_sinkhorn_iterations,
            mhc_epsilon,
            mhc_single_pass,
            block_size,
            target_layers,
            sample_from_anchor,
            has_confidence_head,
            mask_token_id,
            drafter_fingerprint,
            tensor_bytes,
            mapped_file_bytes,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate self-consistency invariants of the DSpark drafter configuration.
    pub fn validate(&self) -> Result<(), DsparkError> {
        if self.num_layers == 0 {
            return Err(DsparkError::InvalidConfig(
                "num_layers must be >= 1".to_owned(),
            ));
        }
        if self.hidden_size == 0 || !self.hidden_size.is_multiple_of(32) {
            return Err(DsparkError::InvalidConfig(format!(
                "hidden_size ({}) must be a positive multiple of 32",
                self.hidden_size
            )));
        }
        if self.vocab_size == 0 || (self.mask_token_id as usize) >= self.vocab_size {
            return Err(DsparkError::InvalidConfig(format!(
                "mask_token_id ({}) out of range for vocab_size ({})",
                self.mask_token_id, self.vocab_size
            )));
        }
        if self.markov_rank == 0 {
            return Err(DsparkError::InvalidConfig(
                "markov_rank must be >= 1".to_owned(),
            ));
        }
        if self.num_q_heads == 0 || self.num_kv_heads != 1 {
            return Err(DsparkError::InvalidConfig(format!(
                "DSpark requires num_q_heads >= 1 and num_kv_heads == 1, got q={}, kv={}",
                self.num_q_heads, self.num_kv_heads
            )));
        }
        if self.head_dim == 0
            || self.head_dim > MAX_HYBRID_KV_HEAD_DIM
            || !self.head_dim.is_multiple_of(2)
        {
            return Err(DsparkError::InvalidConfig(format!(
                "invalid head_dim {} (must be even and in 2..={MAX_HYBRID_KV_HEAD_DIM})",
                self.head_dim
            )));
        }
        if self.rotary_dim == 0
            || self.rotary_dim > self.head_dim
            || !self.rotary_dim.is_multiple_of(2)
        {
            return Err(DsparkError::InvalidConfig(format!(
                "invalid rotary_dim {} for head_dim {}",
                self.rotary_dim, self.head_dim
            )));
        }
        if !self.rope_freq_base.is_finite() || self.rope_freq_base <= 0.0 {
            return Err(DsparkError::InvalidConfig(format!(
                "invalid rope_freq_base {}",
                self.rope_freq_base
            )));
        }
        if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
            return Err(DsparkError::InvalidConfig(format!(
                "invalid rms_eps {}",
                self.rms_eps
            )));
        }
        if self.q_lora_rank == 0 {
            return Err(DsparkError::InvalidConfig(
                "q_lora_rank must be >= 1".to_owned(),
            ));
        }
        if self.output_group_count == 0
            || !self.num_q_heads.is_multiple_of(self.output_group_count)
            || self.output_lora_rank == 0
        {
            return Err(DsparkError::InvalidConfig(format!(
                "invalid output LoRA geometry: groups={}, rank={}, num_q_heads={}",
                self.output_group_count, self.output_lora_rank, self.num_q_heads
            )));
        }
        if self.sliding_window == 0 {
            return Err(DsparkError::InvalidConfig(
                "sliding_window must be >= 1".to_owned(),
            ));
        }
        if self.num_experts == 0
            || self.num_experts_used == 0
            || self.num_experts_used > self.num_experts
        {
            return Err(DsparkError::InvalidConfig(format!(
                "invalid MoE expert counts: num_experts={}, used={}",
                self.num_experts, self.num_experts_used
            )));
        }
        if self.expert_intermediate_size == 0 || !self.expert_intermediate_size.is_multiple_of(32) {
            return Err(DsparkError::InvalidConfig(format!(
                "expert_intermediate_size ({}) must be a positive multiple of 32",
                self.expert_intermediate_size
            )));
        }
        if self.expert_gating_func != EXPERT_GATING_SQRTSOFTPLUS {
            return Err(DsparkError::InvalidConfig(format!(
                "DSpark requires expert_gating_func={EXPERT_GATING_SQRTSOFTPLUS} (SqrtSoftplus), got {}",
                self.expert_gating_func
            )));
        }
        if self.mhc_count != IHC_NUM_STREAMS {
            return Err(DsparkError::InvalidConfig(format!(
                "DSpark requires hyper_connection.count={IHC_NUM_STREAMS}, got {}",
                self.mhc_count
            )));
        }
        if !self.mhc_single_pass {
            return Err(DsparkError::InvalidConfig(
                "DeepSeek-V4.1 DSpark requires dflash.hyper_connection.single_pass=true".to_owned(),
            ));
        }
        if self.block_size == 0 {
            return Err(DsparkError::InvalidConfig(
                "block_size must be >= 1".to_owned(),
            ));
        }
        if self.target_layers.is_empty() {
            return Err(DsparkError::InvalidConfig(
                "dflash.target_layers must be non-empty".to_owned(),
            ));
        }
        if !self.sample_from_anchor {
            return Err(DsparkError::InvalidConfig(
                "DeepSeek-V4.1 DSpark v1.1 requires dflash.sample_from_anchor=true".to_owned(),
            ));
        }
        Ok(())
    }

    /// Validate that this drafter is compatible with `target`.
    pub fn validate_against_target(
        &self,
        target: &DeepSeekV4FlashConfig,
    ) -> Result<(), DsparkError> {
        if self.hidden_size != target.hidden_size {
            return Err(DsparkError::IncompatibleTarget(format!(
                "drafter hidden_size ({}) != target hidden_size ({})",
                self.hidden_size, target.hidden_size
            )));
        }
        if self.vocab_size != target.vocab_size {
            return Err(DsparkError::IncompatibleTarget(format!(
                "drafter vocab_size ({}) != target vocab_size ({})",
                self.vocab_size, target.vocab_size
            )));
        }
        for &layer_idx in &self.target_layers {
            if layer_idx >= target.num_layers {
                return Err(DsparkError::IncompatibleTarget(format!(
                    "drafter target_layer {layer_idx} out of range for target num_layers ({})",
                    target.num_layers
                )));
            }
        }
        Ok(())
    }

    /// Plain (non-YaRN) RoPE configuration used across all DSpark layers.
    pub const fn rope_config(&self) -> YarnRopeConfig {
        YarnRopeConfig::plain(self.rope_freq_base)
    }

    /// Concatenated target hidden feature width (`target_layers.len() * hidden_size`).
    pub const fn target_feature_width(&self) -> usize {
        self.target_layers.len() * self.hidden_size
    }
}

/// Bound routed MoE expert tensor (`MXFP4` or `IQ1`/`IQ2`) inside the drafter's
/// zero-copy shard buffer.
struct DsparkRoutedWeight {
    format: GgmlMoeFormat,
    byte_offset: u64,
    expert_stride_bytes: u64,
    row_stride_bytes: usize,
}

impl DsparkRoutedWeight {
    fn as_slice<'a>(&self, shard_buf: &'a Buffer) -> GgmlMoeWeightSlice<'a> {
        GgmlMoeWeightSlice {
            buffer: shard_buf,
            format: self.format,
            base_byte_offset: self.byte_offset,
            expert_stride_bytes: self.expert_stride_bytes,
            row_stride_bytes: self.row_stride_bytes,
        }
    }
}

/// Bound embedding table for `markov_w1.weight` (`[vocab_size, markov_rank]`).
enum MarkovW1Weight {
    Bf16 { buffer: Buffer },
    F32 { buffer: Buffer },
}

/// Bound per-layer weights for one DSpark decoder block (`blk.{0..2}`).
struct DsparkLayerWeights {
    hc_attn_fn: DenseLinearWeight,
    hc_attn_base: Buffer,
    hc_attn_scale: Buffer,
    hc_ffn_fn: DenseLinearWeight,
    hc_ffn_base: Buffer,
    hc_ffn_scale: Buffer,

    attn_norm: Buffer,
    attn_sinks: Buffer,
    attn_q_a: DenseLinearWeight,
    attn_q_a_norm: Buffer,
    attn_q_b: DenseLinearWeight,
    attn_kv: DenseLinearWeight,
    attn_kv_a_norm: Buffer,
    attn_output_a: DenseLinearWeight,
    attn_output_b: DenseLinearWeight,

    ffn_norm: Buffer,
    ffn_gate_inp: DenseLinearWeight,
    exp_probs_b: Buffer,
    ffn_gate_exps: DsparkRoutedWeight,
    ffn_up_exps: DsparkRoutedWeight,
    ffn_down_exps: DsparkRoutedWeight,
    ffn_gate_shexp: Option<DenseLinearWeight>,
    ffn_up_shexp: Option<DenseLinearWeight>,
    ffn_down_shexp: Option<DenseLinearWeight>,
}

/// Zero-copy `MAP_PRIVATE` Metal-bound weights for a DeepSeek-V4.1 DSpark drafter.
struct DsparkWeights {
    /// Whole-shard zero-copy Metal buffer (owns the `Arc<MmapMut>` keep-alive).
    shard_buffer: Buffer,
    fc: DenseLinearWeight,
    fc_norm: Option<Buffer>,
    enc_output_norm: Buffer,
    output_norm: Buffer,
    markov_w1: MarkovW1Weight,
    markov_w2: DenseLinearWeight,
    markov_w2_bias: Option<Buffer>,
    /// Split FP32 confidence head weights: `[1, hidden_size]` and `[1, markov_rank]`.
    conf_proj_h: Option<Buffer>,
    conf_proj_m: Option<Buffer>,
    conf_proj_bias: f32,
    layers: Vec<DsparkLayerWeights>,
}

impl DsparkWeights {
    fn load(
        device: &Device,
        path: &Path,
        file: &GgufFile,
        config: &DsparkConfig,
    ) -> Result<Self, DsparkError> {
        let mapped = MappedShard::open(path)?;
        let shard_buffer = mapped.bind_zero_copy_readonly(device)?;
        let raw_bytes = mapped.as_slice();

        let h = config.hidden_size;
        let v = config.vocab_size;
        let r = config.markov_rank;
        let n_head = config.num_q_heads;
        let hd = config.head_dim;
        let q_rank = config.q_lora_rank;
        let o_groups = config.output_group_count;
        let o_rank = config.output_lora_rank;
        let hc_dim = config.mhc_count * h;
        let hc_mix_dim = (2 + config.mhc_count) * config.mhc_count;
        let n_exp = config.num_experts;
        let exp_ff = config.expert_intermediate_size;
        let sh_ff = exp_ff * config.shared_expert_count;

        let fc = bind_dense_2d(
            &shard_buffer,
            file,
            "fc.weight",
            h,
            config.target_feature_width(),
        )?;
        let fc_norm = if file.tensor("fc_norm.weight").is_some() {
            Some(bind_f32_1d(
                device,
                &shard_buffer,
                raw_bytes,
                file,
                "fc_norm.weight",
                h,
            )?)
        } else {
            None
        };
        let enc_output_norm = bind_f32_1d(
            device,
            &shard_buffer,
            raw_bytes,
            file,
            "enc.output_norm.weight",
            h,
        )?;
        let output_norm = bind_f32_1d(
            device,
            &shard_buffer,
            raw_bytes,
            file,
            "output_norm.weight",
            h,
        )?;

        let markov_w1 = bind_markov_w1(
            device,
            &shard_buffer,
            raw_bytes,
            file,
            "markov_w1.weight",
            v,
            r,
        )?;
        let markov_w2 = bind_dense_2d(&shard_buffer, file, "markov_w2.weight", v, r)?;
        let markov_w2_bias = if file.tensor("markov_w2.bias").is_some() {
            Some(bind_f32_1d(
                device,
                &shard_buffer,
                raw_bytes,
                file,
                "markov_w2.bias",
                v,
            )?)
        } else {
            None
        };

        let (conf_proj_h, conf_proj_m, conf_proj_bias) = if config.has_confidence_head {
            let full = bind_f32_2d(
                device,
                &shard_buffer,
                raw_bytes,
                file,
                "conf_proj.weight",
                1,
                h + r,
            )?;
            let h_bytes = h * size_of::<f32>();
            let r_bytes = r * size_of::<f32>();
            let proj_h = full.byte_slice(0, h_bytes)?;
            let proj_m = full.byte_slice(h_bytes, r_bytes)?;
            let bias = if let Some(b_info) = file.tensor("conf_proj.bias") {
                if b_info.dims != [1] {
                    return Err(DeepSeekV4WeightsError::ShapeMismatch {
                        tensor: "conf_proj.bias".to_owned(),
                        expected: vec![1],
                        actual: b_info.dims.clone(),
                    }
                    .into());
                }
                let b_buf =
                    bind_f32_1d(device, &shard_buffer, raw_bytes, file, "conf_proj.bias", 1)?;
                b_buf.read_range_f32(0, 1)?[0]
            } else {
                0.0f32
            };
            (Some(proj_h), Some(proj_m), bias)
        } else {
            (None, None, 0.0f32)
        };

        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let hc_attn_fn = bind_dense_2d(
                &shard_buffer,
                file,
                &format!("blk.{i}.hc_attn_fn.weight"),
                hc_mix_dim,
                hc_dim,
            )?;
            let hc_attn_base = bind_f32_1d(
                device,
                &shard_buffer,
                raw_bytes,
                file,
                &format!("blk.{i}.hc_attn_base.weight"),
                hc_mix_dim,
            )?;
            let hc_attn_scale = bind_f32_1d(
                device,
                &shard_buffer,
                raw_bytes,
                file,
                &format!("blk.{i}.hc_attn_scale.weight"),
                3,
            )?;
            let hc_ffn_fn = bind_dense_2d(
                &shard_buffer,
                file,
                &format!("blk.{i}.hc_ffn_fn.weight"),
                hc_mix_dim,
                hc_dim,
            )?;
            let hc_ffn_base = bind_f32_1d(
                device,
                &shard_buffer,
                raw_bytes,
                file,
                &format!("blk.{i}.hc_ffn_base.weight"),
                hc_mix_dim,
            )?;
            let hc_ffn_scale = bind_f32_1d(
                device,
                &shard_buffer,
                raw_bytes,
                file,
                &format!("blk.{i}.hc_ffn_scale.weight"),
                3,
            )?;

            let attn_norm = bind_f32_1d(
                device,
                &shard_buffer,
                raw_bytes,
                file,
                &format!("blk.{i}.attn_norm.weight"),
                h,
            )?;
            let attn_sinks = bind_f32_1d(
                device,
                &shard_buffer,
                raw_bytes,
                file,
                &format!("blk.{i}.attn_sinks.weight"),
                n_head,
            )?;
            let attn_q_a = bind_dense_2d(
                &shard_buffer,
                file,
                &format!("blk.{i}.attn_q_a.weight"),
                q_rank,
                h,
            )?;
            let attn_q_a_norm = bind_f32_1d(
                device,
                &shard_buffer,
                raw_bytes,
                file,
                &format!("blk.{i}.attn_q_a_norm.weight"),
                q_rank,
            )?;
            let attn_q_b = bind_dense_2d(
                &shard_buffer,
                file,
                &format!("blk.{i}.attn_q_b.weight"),
                n_head * hd,
                q_rank,
            )?;
            let attn_kv = bind_dense_2d(
                &shard_buffer,
                file,
                &format!("blk.{i}.attn_kv.weight"),
                hd,
                h,
            )?;
            let kv_norm_name = if file
                .tensor(&format!("blk.{i}.attn_kv_a_norm.weight"))
                .is_some()
            {
                format!("blk.{i}.attn_kv_a_norm.weight")
            } else {
                format!("blk.{i}.attn_kv_norm.weight")
            };
            let attn_kv_a_norm =
                bind_f32_1d(device, &shard_buffer, raw_bytes, file, &kv_norm_name, hd)?;

            let attn_output_a = bind_output_a(
                &shard_buffer,
                file,
                &format!("blk.{i}.attn_output_a.weight"),
                (n_head * hd) / o_groups,
                o_rank,
                o_groups,
            )?;
            let attn_output_b = bind_dense_2d(
                &shard_buffer,
                file,
                &format!("blk.{i}.attn_output_b.weight"),
                h,
                o_groups * o_rank,
            )?;

            let ffn_norm = bind_f32_1d(
                device,
                &shard_buffer,
                raw_bytes,
                file,
                &format!("blk.{i}.ffn_norm.weight"),
                h,
            )?;
            let ffn_gate_inp = bind_dense_2d(
                &shard_buffer,
                file,
                &format!("blk.{i}.ffn_gate_inp.weight"),
                n_exp,
                h,
            )?;
            let exp_bias_name = if file.tensor(&format!("blk.{i}.exp_probs_b.bias")).is_some() {
                format!("blk.{i}.exp_probs_b.bias")
            } else {
                format!("blk.{i}.ffn_exp_probs_b.bias")
            };
            let exp_probs_b = bind_f32_1d(
                device,
                &shard_buffer,
                raw_bytes,
                file,
                &exp_bias_name,
                n_exp,
            )?;

            let ffn_gate_exps = bind_routed_3d(
                file,
                &format!("blk.{i}.ffn_gate_exps.weight"),
                n_exp,
                exp_ff,
                h,
            )?;
            let ffn_up_exps = bind_routed_3d(
                file,
                &format!("blk.{i}.ffn_up_exps.weight"),
                n_exp,
                exp_ff,
                h,
            )?;
            let ffn_down_exps = bind_routed_3d(
                file,
                &format!("blk.{i}.ffn_down_exps.weight"),
                n_exp,
                h,
                exp_ff,
            )?;

            let (ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp) = if config.shared_expert_count > 0 {
                (
                    Some(bind_dense_2d(
                        &shard_buffer,
                        file,
                        &format!("blk.{i}.ffn_gate_shexp.weight"),
                        sh_ff,
                        h,
                    )?),
                    Some(bind_dense_2d(
                        &shard_buffer,
                        file,
                        &format!("blk.{i}.ffn_up_shexp.weight"),
                        sh_ff,
                        h,
                    )?),
                    Some(bind_dense_2d(
                        &shard_buffer,
                        file,
                        &format!("blk.{i}.ffn_down_shexp.weight"),
                        h,
                        sh_ff,
                    )?),
                )
            } else {
                (None, None, None)
            };

            layers.push(DsparkLayerWeights {
                hc_attn_fn,
                hc_attn_base,
                hc_attn_scale,
                hc_ffn_fn,
                hc_ffn_base,
                hc_ffn_scale,
                attn_norm,
                attn_sinks,
                attn_q_a,
                attn_q_a_norm,
                attn_q_b,
                attn_kv,
                attn_kv_a_norm,
                attn_output_a,
                attn_output_b,
                ffn_norm,
                ffn_gate_inp,
                exp_probs_b,
                ffn_gate_exps,
                ffn_up_exps,
                ffn_down_exps,
                ffn_gate_shexp,
                ffn_up_shexp,
                ffn_down_shexp,
            });
        }

        Ok(Self {
            shard_buffer,
            fc,
            fc_norm,
            enc_output_norm,
            output_norm,
            markov_w1,
            markov_w2,
            markov_w2_bias,
            conf_proj_h,
            conf_proj_m,
            conf_proj_bias,
            layers,
        })
    }
}

/// Per-sequence mutable 3-layer FP16 `SWA-128` ring state for [`DsparkDrafter`].
pub struct DsparkDraftState {
    num_layers: usize,
    sliding_window: usize,
    head_dim: usize,
    /// Next sequence position expected to be injected (matches target `seq_len`).
    next_pos: usize,
    /// Number of valid populated ring positions ending at `next_pos` (`<= sliding_window`).
    valid_tokens: usize,
    /// Per-layer FP16 `[sliding_window, head_dim]` SWA ring (`K == V`).
    pub(crate) swa_kv: Vec<Buffer>,
}

impl DsparkDraftState {
    /// Allocate an empty 3-layer FP16 SWA ring (`384 KiB` on canonical `3 × 128 × 512`).
    pub fn allocate(device: &Device, config: &DsparkConfig) -> Result<Self, DsparkError> {
        let layer_bytes = config.sliding_window * config.head_dim * size_of::<u16>();
        let mut swa_kv = Vec::with_capacity(config.num_layers);
        for _ in 0..config.num_layers {
            let mut buf = device.buffer(layer_bytes)?;
            buf.zero();
            swa_kv.push(buf);
        }
        Ok(Self {
            num_layers: config.num_layers,
            sliding_window: config.sliding_window,
            head_dim: config.head_dim,
            next_pos: 0,
            valid_tokens: 0,
            swa_kv,
        })
    }

    /// Next target sequence position expected by this drafter ring.
    pub const fn next_pos(&self) -> usize {
        self.next_pos
    }

    /// Number of valid populated context positions ending at `next_pos` (`<= sliding_window`).
    pub const fn valid_tokens(&self) -> usize {
        self.valid_tokens
    }

    /// Reset to an empty ring at position `0`.
    pub fn reset(&mut self) {
        self.next_pos = 0;
        self.valid_tokens = 0;
    }

    /// Reset to an empty ring positioned at `seq_pos` (used on `DSV4SNAP` v1
    /// hits or v2 fingerprint mismatches so the ring warms cleanly without
    /// reading stale/zeroed slots).
    pub fn reset_at_pos(&mut self, seq_pos: usize) {
        self.next_pos = seq_pos;
        self.valid_tokens = 0;
    }

    /// Capture an immutable [`DsparkSwaSnapshot`] tagged with `drafter_fingerprint`.
    pub fn capture_swa_snapshot(
        &self,
        drafter_fingerprint: [u8; 32],
    ) -> Result<DsparkSwaSnapshot, DsparkError> {
        let layer_bytes = self.sliding_window * self.head_dim * size_of::<u16>();
        let mut swa_kv_bytes = Vec::with_capacity(self.num_layers);
        for buf in &self.swa_kv {
            swa_kv_bytes.push(buf.read_range(0, layer_bytes)?);
        }
        Ok(DsparkSwaSnapshot {
            drafter_fingerprint,
            num_layers: self.num_layers,
            sliding_window: self.sliding_window,
            head_dim: self.head_dim,
            valid_tokens: self.valid_tokens,
            swa_kv_bytes,
        })
    }

    /// Attempt to restore `snapshot` at sequence position `seq_len`.
    ///
    /// Fails open (resets to an empty ring at `seq_len` and returns `Ok(false)`)
    /// whenever the drafter fingerprint or ring geometry disagrees.
    pub fn restore_swa_snapshot(
        &mut self,
        seq_len: usize,
        snapshot: &DsparkSwaSnapshot,
        expected_fingerprint: &[u8; 32],
    ) -> Result<bool, DsparkError> {
        let layer_bytes = self.sliding_window * self.head_dim * size_of::<u16>();
        if snapshot.drafter_fingerprint != *expected_fingerprint
            || snapshot.num_layers != self.num_layers
            || snapshot.sliding_window != self.sliding_window
            || snapshot.head_dim != self.head_dim
            || snapshot.swa_kv_bytes.len() != self.num_layers
            || snapshot.swa_kv_bytes.iter().any(|b| b.len() != layer_bytes)
        {
            self.reset_at_pos(seq_len);
            return Ok(false);
        }
        for (dst, src) in self.swa_kv.iter_mut().zip(snapshot.swa_kv_bytes.iter()) {
            dst.write_range(0, src)?;
        }
        self.next_pos = seq_len;
        self.valid_tokens = snapshot.valid_tokens.min(self.sliding_window).min(seq_len);
        Ok(true)
    }

    fn record_injected(&mut self, start_pos: usize, token_count: usize) {
        if token_count == 0 {
            return;
        }
        let end_pos = start_pos + token_count;
        if start_pos == self.next_pos {
            self.valid_tokens = (self.valid_tokens + token_count).min(self.sliding_window);
        } else {
            self.valid_tokens = token_count.min(self.sliding_window);
        }
        self.next_pos = end_pos;
    }
}

/// One lane's GPU target-feature injection descriptor.
pub struct DsparkInjectLane<'a> {
    pub draft_state: &'a mut DsparkDraftState,
    /// Starting row offset inside target `tap_buffers`.
    pub tok_offset: usize,
    /// Number of committed tokens to inject from `[tok_offset .. tok_offset + token_count)`.
    pub token_count: usize,
    /// Starting 1D sequence position of `tok_offset` in the target sequence.
    pub start_pos: usize,
}

/// One lane's draft request inside a batched [`DsparkDrafter`] block pass.
pub struct DsparkDraftRequest<'a> {
    pub draft_state: &'a DsparkDraftState,
    /// Anchor (last committed/sampled) token ID at `seq_pos`.
    pub anchor_token_id: u32,
    /// Number of draft tokens to predict (`1..=config.block_size`).
    pub draft_len: usize,
    /// Target sequence position of the anchor token (`target_state.seq_len()`).
    pub seq_pos: usize,
    /// Confidence early-stop threshold (`0.0` disables early stopping).
    pub conf_threshold: f32,
    /// Optional banned token IDs (`mask_eos_on_ignore_eos`) masked during Markov argmax.
    pub banned_token_ids: &'a [u32],
}

/// Draft tokens and per-position confidence scores returned for one lane.
#[derive(Debug, Clone)]
pub struct DsparkDraftOutput {
    /// Drafted tokens (truncated before the first position with `conf < conf_threshold`).
    pub tokens: Vec<u32>,
    /// Per-position confidence score (`sigmoid(conf_proj @ [cur; w1_prev] + bias)`)
    /// for every drafted position (before truncation when diagnostics are enabled).
    pub confidences: Vec<f32>,
}

/// Diagnostic output from [`DsparkDrafter::draft_block_with_diagnostics`] for
/// FP64 CPU oracle numerical parity verification.
#[derive(Debug, Clone)]
pub struct DsparkDraftDiagnostics {
    pub tokens: Vec<u32>,
    pub confidences: Vec<f32>,
    /// Final Markov-biased logits `[draft_len * vocab_size]` FP32.
    pub logits: Vec<f32>,
}

/// Token span metadata produced by [`DsparkDrafter::encode_draft_block_batched`]
/// and consumed by [`DsparkDrafter::read_draft_block_outputs`] after `enc.finish()`.
pub struct DsparkEncodedDraftPlan {
    lane_count: usize,
    max_block_len: usize,
    total_tokens: usize,
    lane_offsets: Vec<usize>,
    lane_draft_lens: Vec<usize>,
    lane_conf_thresholds: Vec<f32>,
    capture_logits: bool,
}

struct DsparkScratch {
    max_tokens: usize,
    max_inject_tokens: usize,
    max_lanes: usize,

    // Context injection workspace (SWA-bounded <= sliding_window per lane).
    concat_taps: Buffer,
    main_x_raw: Buffer,
    main_x: Buffer,
    inj_kv_raw: Buffer,
    inj_kv_norm: Buffer,
    inj_kv_roped: Buffer,
    inj_kv_f16: Buffer,

    // Noise-block transformer workspace (`total_tokens <= max_tokens`).
    token_ids: Buffer,
    inp_embd: Buffer,
    inp_4s: Buffer,
    flat_normed: Buffer,
    ones_4h: Buffer,

    hc_mixes: Buffer,
    attn_pre: Buffer,
    attn_post: Buffer,
    attn_comb: Buffer,
    ffn_pre: Buffer,
    ffn_post: Buffer,
    ffn_comb: Buffer,
    prev_ffn_pre: Buffer,

    cur_h: Buffer,
    normed_h: Buffer,
    qr_raw: Buffer,
    qr_normed: Buffer,
    q_buf: Buffer,
    kv_raw: Buffer,
    kv_normed: Buffer,
    kv_roped: Buffer,
    kv_f16: Buffer,

    attn_raw_out: Buffer,
    o_a_in_gtd: Buffer,
    o_a_out_gtd: Buffer,
    o_a_out: Buffer,
    attn_out: Buffer,

    router_logits: Buffer,
    moe_out: Buffer,
    moe_ws: MoeGroupedWorkspace,
    sh_gate: Buffer,
    sh_up: Buffer,
    sh_inter: Buffer,
    sh_out: Buffer,
    ffn_out: Buffer,

    x_half_shared: Buffer,
    w_tiled: Option<Buffer>,

    final_h: Buffer,
    final_normed: Buffer,
    base_logits: Buffer,

    // Chained Markov + Confidence head workspace (`max_lanes <= 16`, `max_block_len <= block_size`).
    conf_h: Buffer,
    conf_m: Buffer,
    markov_init_prev: Buffer,
    markov_draft_ids: Buffer,
    markov_w1_prev: Buffer,
    markov_bias: Buffer,
    markov_step_logits: Buffer,
    markov_diag_logits: Option<Buffer>,
    verify_partial: Buffer,
    verify_summary: Buffer,
    verify_row_stats: Buffer,
}

impl DsparkScratch {
    fn allocate(
        device: &Device,
        config: &DsparkConfig,
        max_tokens: usize,
        max_inject_tokens: usize,
        max_lanes: usize,
        panel_scratch_bytes: usize,
    ) -> Result<Self, GpuError> {
        let t = max_tokens.max(1);
        let inj_t = max_inject_tokens.max(1);
        let lanes = max_lanes.clamp(1, MAX_VERIFY_ENTROPY_ROWS);
        let blk = config.block_size.max(1);
        let h = config.hidden_size;
        let v = config.vocab_size;
        let r = config.markov_rank;
        let n_head = config.num_q_heads;
        let hd = config.head_dim;
        let q_rank = config.q_lora_rank;
        let o_groups = config.output_group_count;
        let o_rank = config.output_lora_rank;
        let n_exp = config.num_experts;
        let exp_ff = config.expert_intermediate_size;
        let sh_ff = (exp_ff * config.shared_expert_count).max(1);
        let tap_w = config.target_feature_width();

        let ones_bytes: Vec<u8> = std::iter::repeat_n(1.0f32.to_le_bytes(), IHC_NUM_STREAMS * h)
            .flatten()
            .collect();
        let ones_4h = device.buffer_from_bytes(&ones_bytes)?;

        let max_in_features = [
            IHC_NUM_STREAMS * h,
            h,
            tap_w,
            q_rank,
            n_head * hd,
            o_groups * o_rank,
            exp_ff,
            sh_ff,
            r,
        ]
        .into_iter()
        .max()
        .unwrap_or(h);
        let x_half_rows = t.max(inj_t).max(lanes);

        let w_tiled = if panel_scratch_bytes > 0 {
            Some(device.buffer(panel_scratch_bytes)?)
        } else {
            None
        };

        let moe_ws =
            MoeGroupedWorkspace::allocate(device, t, n_exp, config.num_experts_used, h, exp_ff)?;

        let verify_partial_bytes = verify_entropy_partial_scratch_bytes(lanes, v);

        Ok(Self {
            max_tokens: t,
            max_inject_tokens: inj_t,
            max_lanes: lanes,

            concat_taps: device.buffer(inj_t * tap_w * size_of::<f32>())?,
            main_x_raw: device.buffer(inj_t * h * size_of::<f32>())?,
            main_x: device.buffer(inj_t * h * size_of::<f32>())?,
            inj_kv_raw: device.buffer(inj_t * hd * size_of::<f32>())?,
            inj_kv_norm: device.buffer(inj_t * hd * size_of::<f32>())?,
            inj_kv_roped: device.buffer(inj_t * hd * size_of::<f32>())?,
            inj_kv_f16: device.buffer((inj_t * hd * size_of::<u16>()).max(64))?,

            token_ids: device.buffer(t * size_of::<u32>())?,
            inp_embd: device.buffer(t * h * size_of::<f32>())?,
            inp_4s: device.buffer(t * IHC_NUM_STREAMS * h * size_of::<f32>())?,
            flat_normed: device.buffer(t * IHC_NUM_STREAMS * h * size_of::<f32>())?,
            ones_4h,

            hc_mixes: device
                .buffer(t * (2 + IHC_NUM_STREAMS) * IHC_NUM_STREAMS * size_of::<f32>())?,
            attn_pre: device.buffer(t * IHC_NUM_STREAMS * size_of::<f32>())?,
            attn_post: device.buffer(t * IHC_NUM_STREAMS * size_of::<f32>())?,
            attn_comb: device.buffer(t * IHC_NUM_STREAMS * IHC_NUM_STREAMS * size_of::<f32>())?,
            ffn_pre: device.buffer(t * IHC_NUM_STREAMS * size_of::<f32>())?,
            ffn_post: device.buffer(t * IHC_NUM_STREAMS * size_of::<f32>())?,
            ffn_comb: device.buffer(t * IHC_NUM_STREAMS * IHC_NUM_STREAMS * size_of::<f32>())?,
            prev_ffn_pre: device.buffer(t * IHC_NUM_STREAMS * size_of::<f32>())?,

            cur_h: device.buffer(t * h * size_of::<f32>())?,
            normed_h: device.buffer(t * h * size_of::<f32>())?,
            qr_raw: device.buffer(t * q_rank * size_of::<f32>())?,
            qr_normed: device.buffer(t * q_rank * size_of::<f32>())?,
            q_buf: device.buffer(t * n_head * hd * size_of::<f32>())?,
            kv_raw: device.buffer(t * hd * size_of::<f32>())?,
            kv_normed: device.buffer(t * hd * size_of::<f32>())?,
            kv_roped: device.buffer(t * hd * size_of::<f32>())?,
            kv_f16: device.buffer((t * hd * size_of::<u16>()).max(64))?,

            attn_raw_out: device.buffer(t * n_head * hd * size_of::<f32>())?,
            o_a_in_gtd: device.buffer(t * n_head * hd * size_of::<f32>())?,
            o_a_out_gtd: device.buffer(t * o_groups * o_rank * size_of::<f32>())?,
            o_a_out: device.buffer(t * o_groups * o_rank * size_of::<f32>())?,
            attn_out: device.buffer(t * h * size_of::<f32>())?,

            router_logits: device.buffer(t * n_exp * size_of::<f32>())?,
            moe_out: device.buffer(t * h * size_of::<f32>())?,
            moe_ws,
            sh_gate: device.buffer(t * sh_ff * size_of::<f32>())?,
            sh_up: device.buffer(t * sh_ff * size_of::<f32>())?,
            sh_inter: device.buffer(t * sh_ff * size_of::<f32>())?,
            sh_out: device.buffer(t * h * size_of::<f32>())?,
            ffn_out: device.buffer(t * h * size_of::<f32>())?,

            x_half_shared: device
                .buffer((x_half_rows * max_in_features * size_of::<u16>()).max(64))?,
            w_tiled,

            final_h: device.buffer(t * h * size_of::<f32>())?,
            final_normed: device.buffer(t * h * size_of::<f32>())?,
            base_logits: device.buffer(t * v * size_of::<f32>())?,

            conf_h: device.buffer(t * size_of::<f32>())?,
            conf_m: device.buffer(blk * lanes * size_of::<f32>())?,
            markov_init_prev: device.buffer(lanes * size_of::<u32>())?,
            markov_draft_ids: device.buffer(blk * lanes * size_of::<u32>())?,
            markov_w1_prev: device.buffer(lanes * r * size_of::<f32>())?,
            markov_bias: device.buffer(lanes * v * size_of::<f32>())?,
            markov_step_logits: device.buffer(lanes * v * size_of::<f32>())?,
            markov_diag_logits: None,
            verify_partial: device.buffer(verify_partial_bytes.max(64))?,
            verify_summary: device.buffer(4 * size_of::<u32>())?,
            verify_row_stats: device.buffer(lanes * size_of::<[f32; 4]>())?,
        })
    }
}

/// DeepSeek-V4.1-Flash DSpark speculative drafter sharing the target model's
/// `token_embd` and `output.weight` on Apple Silicon Metal.
pub struct DsparkDrafter {
    device: Arc<Device>,
    config: DsparkConfig,
    weights: DsparkWeights,
    panel_scratch_bytes: usize,
    scratch: Mutex<DsparkScratch>,
}

impl DsparkDrafter {
    /// Open and bind a DeepSeek-V4.1-Flash DSpark GGUF drafter against `target`.
    pub fn open(
        path: impl AsRef<Path>,
        target: &DeepSeekV4FlashModel,
    ) -> Result<Self, DsparkError> {
        let path = path.as_ref();
        let file = GgufFile::open(path)?;
        let config = DsparkConfig::from_gguf(&file)?;
        config.validate_against_target(target.config())?;

        let device = Arc::clone(target.device());
        let weights = DsparkWeights::load(&device, path, &file, &config)?;
        let panel_scratch_bytes = target.output_panel_scratch_bytes();
        let max_tokens = DEFAULT_DSPARK_MAX_BLOCK_TOKENS.max(config.block_size);
        let max_inject_tokens = config.sliding_window.min(128).max(config.block_size + 1);
        let scratch = DsparkScratch::allocate(
            &device,
            &config,
            max_tokens,
            max_inject_tokens,
            DEFAULT_DSPARK_MAX_LANES,
            panel_scratch_bytes,
        )?;

        Ok(Self {
            device,
            config,
            weights,
            panel_scratch_bytes,
            scratch: Mutex::new(scratch),
        })
    }

    /// Validated DSpark drafter configuration.
    pub fn config(&self) -> &DsparkConfig {
        &self.config
    }

    /// Deterministic SHA-256 drafter fingerprint embedded in `DSV4SNAP` v2.
    pub const fn fingerprint(&self) -> [u8; 32] {
        self.config.drafter_fingerprint
    }

    /// Allocate a fresh 3-layer FP16 `SWA-128` draft ring state for one sequence.
    pub fn new_state(&self) -> Result<DsparkDraftState, DsparkError> {
        DsparkDraftState::allocate(&self.device, &self.config)
    }

    /// Encode GPU-only target hidden-state tap injection directly from the target
    /// model's `tap_buffers` into each lane's [`DsparkDraftState`] SWA ring
    /// (zero CPU readback, with SWA Bounded Replay skipping tokens older than
    /// `sliding_window`).
    pub fn encode_inject_target_features_gpu(
        &self,
        enc: &Encoder<'_>,
        tap_buffers: &BTreeMap<usize, Buffer>,
        lanes: &mut [DsparkInjectLane<'_>],
    ) -> Result<(), DsparkError> {
        if lanes.is_empty() {
            return Ok(());
        }
        let h = self.config.hidden_size;
        let hd = self.config.head_dim;
        let swa = self.config.sliding_window;
        let n_taps = self.config.target_layers.len();
        let tap_w = self.config.target_feature_width();
        let rms_eps = self.config.rms_eps;
        let rope_cfg = self.config.rope_config();
        let rotary_dim = self.config.rotary_dim;

        // Verify all required tap layers are present in the target tap map.
        for &layer_id in &self.config.target_layers {
            if !tap_buffers.contains_key(&layer_id) {
                return Err(DsparkError::InvalidInput(format!(
                    "target tap_buffers missing required DSpark tap layer {layer_id}"
                )));
            }
        }

        // Compute total SWA-bounded injection rows across all lanes.
        struct InjPlan {
            dst_offset: usize,
            src_tok_start: usize,
            inject_count: usize,
            dst_pos_start: usize,
        }
        let mut plans = Vec::with_capacity(lanes.len());
        let mut total_inject = 0usize;
        for lane in lanes.iter() {
            if lane.token_count == 0 {
                plans.push(InjPlan {
                    dst_offset: total_inject,
                    src_tok_start: lane.tok_offset,
                    inject_count: 0,
                    dst_pos_start: lane.start_pos,
                });
                continue;
            }
            let inject_count = lane.token_count.min(swa);
            let skip = lane.token_count - inject_count;
            plans.push(InjPlan {
                dst_offset: total_inject,
                src_tok_start: lane.tok_offset + skip,
                inject_count,
                dst_pos_start: lane.start_pos + skip,
            });
            total_inject += inject_count;
        }
        if total_inject == 0 {
            return Ok(());
        }

        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if total_inject > scratch.max_inject_tokens {
            *scratch = DsparkScratch::allocate(
                &self.device,
                &self.config,
                scratch.max_tokens,
                total_inject.next_power_of_two(),
                scratch.max_lanes,
                self.panel_scratch_bytes,
            )?;
        }

        // Concatenate target taps `[total_inject, n_taps * h]` in `target_layers` order.
        let h_bytes = h * size_of::<f32>();
        let tap_row_bytes = tap_w * size_of::<f32>();
        for plan in &plans {
            for t in 0..plan.inject_count {
                let src_row = plan.src_tok_start + t;
                let dst_row = plan.dst_offset + t;
                for (ti, &layer_id) in self.config.target_layers.iter().enumerate() {
                    let src_buf = &tap_buffers[&layer_id];
                    let src_slice = src_buf.byte_slice(src_row * h_bytes, h_bytes)?;
                    let dst_slice = scratch
                        .concat_taps
                        .byte_slice(dst_row * tap_row_bytes + ti * h_bytes, h_bytes)?;
                    encode_copy_f32(enc, &src_slice, &dst_slice, h)?;
                }
            }
        }

        // Optional per-tap `fc_norm`, then `fc.weight` + `enc.output_norm.weight`.
        if let Some(fc_norm) = &self.weights.fc_norm {
            encode_rmsnorm(
                enc,
                &scratch.concat_taps,
                fc_norm,
                &scratch.concat_taps,
                h,
                total_inject * n_taps,
                rms_eps,
            )?;
        }
        self.encode_dense_linear(
            enc,
            total_inject,
            &scratch.concat_taps,
            &self.weights.fc,
            &scratch.main_x_raw,
            &scratch.x_half_shared,
            scratch.w_tiled.as_ref(),
        )?;
        encode_rmsnorm(
            enc,
            &scratch.main_x_raw,
            &self.weights.enc_output_norm,
            &scratch.main_x,
            h,
            total_inject,
            rms_eps,
        )?;

        // Project `wkv` + `attn_kv_a_norm` + plain trailing RoPE + FP16 ring write per layer.
        let row_bytes_f16 = hd * size_of::<u16>();
        let row_bytes_f32 = hd * size_of::<f32>();
        for il in 0..self.config.num_layers {
            let layer = &self.weights.layers[il];
            self.encode_dense_linear(
                enc,
                total_inject,
                &scratch.main_x,
                &layer.attn_kv,
                &scratch.inj_kv_raw,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;
            encode_rmsnorm(
                enc,
                &scratch.inj_kv_raw,
                &layer.attn_kv_a_norm,
                &scratch.inj_kv_norm,
                hd,
                total_inject,
                rms_eps,
            )?;

            for (lane_idx, plan) in plans.iter().enumerate() {
                if plan.inject_count == 0 {
                    continue;
                }
                let lt = plan.inject_count;
                let off = plan.dst_offset;
                let kv_norm_lane = scratch
                    .inj_kv_norm
                    .byte_slice(off * row_bytes_f32, lt * row_bytes_f32)?;
                let kv_roped_lane = scratch
                    .inj_kv_roped
                    .byte_slice(off * row_bytes_f32, lt * row_bytes_f32)?;
                let kv_f16_lane = scratch
                    .inj_kv_f16
                    .byte_slice(off * row_bytes_f16, lt * row_bytes_f16)?;

                let kv_rope = TrailingYarnRopeShape::contiguous(
                    lt,
                    1,
                    hd,
                    rotary_dim,
                    plan.dst_pos_start,
                    false,
                    rope_cfg,
                )?;
                encode_rope_trailing_yarn_f32(enc, kv_rope, &kv_norm_lane, None, &kv_roped_lane)?;
                encode_ggml_f32_to_f16(enc, lt, hd, &kv_roped_lane, &kv_f16_lane)?;

                let start_slot = plan.dst_pos_start % swa;
                let first_rows = lt.min(swa - start_slot);
                let second_rows = lt - first_rows;
                let dst_ring = &lanes[lane_idx].draft_state.swa_kv[il];
                {
                    let src1 = kv_f16_lane.byte_slice(0, first_rows * row_bytes_f16)?;
                    let dst1 = dst_ring
                        .byte_slice(start_slot * row_bytes_f16, first_rows * row_bytes_f16)?;
                    encode_copy_f32(enc, &src1, &dst1, (first_rows * hd) / 2)?;
                }
                if second_rows > 0 {
                    let src2 = kv_f16_lane
                        .byte_slice(first_rows * row_bytes_f16, second_rows * row_bytes_f16)?;
                    let dst2 = dst_ring.byte_slice(0, second_rows * row_bytes_f16)?;
                    encode_copy_f32(enc, &src2, &dst2, (second_rows * hd) / 2)?;
                }
            }
        }

        // Advance host ring position metadata after encoding completes cleanly.
        for lane in lanes.iter_mut() {
            lane.draft_state
                .record_injected(lane.start_pos, lane.token_count);
        }
        Ok(())
    }

    /// Standalone host-buffer convenience wrapper injecting target hidden taps
    /// `[token_count, hidden_size]` per tap layer into `draft_state`.
    pub fn inject_target_features_host(
        &self,
        draft_state: &mut DsparkDraftState,
        hidden_taps: &BTreeMap<usize, Vec<f32>>,
        token_count: usize,
        start_pos: usize,
    ) -> Result<(), DsparkError> {
        if token_count == 0 {
            return Ok(());
        }
        let h = self.config.hidden_size;
        let expected_elems = token_count * h;
        let mut gpu_taps = BTreeMap::new();
        for &layer_id in &self.config.target_layers {
            let host = hidden_taps.get(&layer_id).ok_or_else(|| {
                DsparkError::InvalidInput(format!(
                    "host hidden_taps missing required DSpark tap layer {layer_id}"
                ))
            })?;
            if host.len() != expected_elems {
                return Err(DsparkError::InvalidInput(format!(
                    "tap layer {layer_id} len {} != expected {expected_elems}",
                    host.len()
                )));
            }
            let bytes = f32_slice_to_le_bytes(host);
            gpu_taps.insert(layer_id, self.device.buffer_from_bytes(&bytes)?);
        }
        let enc = self.device.encode()?;
        let mut lanes = [DsparkInjectLane {
            draft_state,
            tok_offset: 0,
            token_count,
            start_pos,
        }];
        self.encode_inject_target_features_gpu(&enc, &gpu_taps, &mut lanes)?;
        enc.finish()?;
        Ok(())
    }

    /// Encode a batched 3-layer DSpark noise-block forward + chained GPU Markov
    /// argmax + confidence head inside the caller's command buffer (`Submit 2`).
    ///
    /// Call [`Self::read_draft_block_outputs`] immediately after `enc.finish()`.
    pub fn encode_draft_block_batched(
        &self,
        enc: &Encoder<'_>,
        target: &DeepSeekV4FlashModel,
        requests: &[DsparkDraftRequest<'_>],
        capture_logits: bool,
    ) -> Result<DsparkEncodedDraftPlan, DsparkError> {
        if requests.is_empty() {
            return Err(DsparkError::InvalidInput(
                "encode_draft_block_batched requires >= 1 request".to_owned(),
            ));
        }
        if requests.len() > MAX_VERIFY_ENTROPY_ROWS {
            return Err(DsparkError::InvalidInput(format!(
                "DSpark batch lane count {} exceeds max {MAX_VERIFY_ENTROPY_ROWS}",
                requests.len()
            )));
        }

        let h = self.config.hidden_size;
        let v = self.config.vocab_size;
        let r = self.config.markov_rank;
        let n_head = self.config.num_q_heads;
        let hd = self.config.head_dim;
        let q_rank = self.config.q_lora_rank;
        let o_groups = self.config.output_group_count;
        let o_rank = self.config.output_lora_rank;
        let group_in = (n_head * hd) / o_groups;
        let swa = self.config.sliding_window;
        let rms_eps = self.config.rms_eps;
        let rotary_dim = self.config.rotary_dim;
        let rope_cfg = self.config.rope_config();
        let n_exp = self.config.num_experts;
        let exp_top_k = self.config.num_experts_used;
        let exp_ff = self.config.expert_intermediate_size;
        let sh_ff = exp_ff * self.config.shared_expert_count;

        let mut total_tokens = 0usize;
        let mut max_block_len = 0usize;
        let mut lane_offsets = Vec::with_capacity(requests.len());
        let mut lane_draft_lens = Vec::with_capacity(requests.len());
        let mut lane_conf_thresholds = Vec::with_capacity(requests.len());
        let mut host_block_tokens = Vec::new();
        let mut host_init_prev = Vec::with_capacity(requests.len());

        for req in requests {
            if req.draft_len == 0 || req.draft_len > self.config.block_size {
                return Err(DsparkError::InvalidInput(format!(
                    "draft_len {} must be in 1..={}",
                    req.draft_len, self.config.block_size
                )));
            }
            if (req.anchor_token_id as usize) >= v {
                return Err(DsparkError::InvalidInput(format!(
                    "anchor_token_id {} >= vocab_size {v}",
                    req.anchor_token_id
                )));
            }
            lane_offsets.push(total_tokens);
            lane_draft_lens.push(req.draft_len);
            lane_conf_thresholds.push(req.conf_threshold);
            host_init_prev.push(req.anchor_token_id);

            // Anchor-first noise block: `[id_last, mask_token_id * (draft_len - 1)]`.
            host_block_tokens.push(req.anchor_token_id);
            for _ in 1..req.draft_len {
                host_block_tokens.push(self.config.mask_token_id);
            }
            total_tokens += req.draft_len;
            max_block_len = max_block_len.max(req.draft_len);
        }

        let lane_count = requests.len();
        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if total_tokens > scratch.max_tokens || lane_count > scratch.max_lanes {
            *scratch = DsparkScratch::allocate(
                &self.device,
                &self.config,
                total_tokens.max(scratch.max_tokens).next_power_of_two(),
                scratch.max_inject_tokens,
                lane_count
                    .max(scratch.max_lanes)
                    .min(MAX_VERIFY_ENTROPY_ROWS),
                self.panel_scratch_bytes,
            )?;
        }
        if capture_logits {
            let needed = total_tokens * v * size_of::<f32>();
            let realloc = scratch
                .markov_diag_logits
                .as_ref()
                .is_none_or(|b| b.len() < needed);
            if realloc {
                scratch.markov_diag_logits = Some(self.device.buffer(needed)?);
            }
        }

        // Upload block token IDs and initial Markov anchor IDs.
        let tok_bytes: Vec<u8> = host_block_tokens
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect();
        scratch.token_ids.write_range(0, &tok_bytes)?;

        let init_prev_bytes: Vec<u8> = host_init_prev
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect();
        scratch.markov_init_prev.write_range(0, &init_prev_bytes)?;

        // Step 0: Shared target `token_embd` gather + 4-stream expansion.
        let tok_ids_slice = scratch
            .token_ids
            .byte_slice(0, total_tokens * size_of::<u32>())?;
        let mut inp_embd_slice = scratch
            .inp_embd
            .byte_slice(0, total_tokens * h * size_of::<f32>())?;
        target.encode_embed_tokens_f32(
            enc,
            &tok_ids_slice,
            &host_block_tokens,
            &mut inp_embd_slice,
        )?;
        encode_ihc_expand_4stream(enc, total_tokens, h, &scratch.inp_embd, &scratch.inp_4s)?;

        let router_cfg = MoeRouterConfig {
            routing: MoeRoutingFunc::SqrtSoftplus,
            route_scale: self.config.expert_weights_scale,
            norm_topk_prob: self.config.expert_weights_norm && exp_top_k > 1,
            noaux_tc: None,
        };
        let mhc_shape = MhcSinkhornShape::new(
            total_tokens,
            self.config.mhc_sinkhorn_iterations,
            self.config.mhc_epsilon,
            2.0,
        )?;

        // Step 1: 3-layer `single_pass` lagged mHC + BlockUniformSwa + DeRoPE + MXFP4 MoE.
        for il in 0..self.config.num_layers {
            let layer = &self.weights.layers[il];

            // Attention mHC mixes + lagged collapse (L0 uses identity stream 0; L1.. use prev_ffn_pre).
            encode_rmsnorm(
                enc,
                &scratch.inp_4s,
                &scratch.ones_4h,
                &scratch.flat_normed,
                IHC_NUM_STREAMS * h,
                total_tokens,
                rms_eps,
            )?;
            self.encode_dense_linear(
                enc,
                total_tokens,
                &scratch.flat_normed,
                &layer.hc_attn_fn,
                &scratch.hc_mixes,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;
            encode_mhc_sinkhorn_mixes(
                enc,
                mhc_shape,
                &scratch.hc_mixes,
                &layer.hc_attn_scale,
                &layer.hc_attn_base,
                &scratch.attn_pre,
                &scratch.attn_post,
                &scratch.attn_comb,
            )?;
            let attn_pre_in = if il == 0 {
                None
            } else {
                Some(&scratch.prev_ffn_pre)
            };
            encode_mhc_pre_collapse(
                enc,
                total_tokens,
                h,
                &scratch.inp_4s,
                attn_pre_in,
                &scratch.cur_h,
            )?;
            encode_rmsnorm(
                enc,
                &scratch.cur_h,
                &layer.attn_norm,
                &scratch.normed_h,
                h,
                total_tokens,
                rms_eps,
            )?;

            // Batched Q / KV projections.
            self.encode_dense_linear(
                enc,
                total_tokens,
                &scratch.normed_h,
                &layer.attn_q_a,
                &scratch.qr_raw,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;
            encode_rmsnorm(
                enc,
                &scratch.qr_raw,
                &layer.attn_q_a_norm,
                &scratch.qr_normed,
                q_rank,
                total_tokens,
                rms_eps,
            )?;
            self.encode_dense_linear(
                enc,
                total_tokens,
                &scratch.qr_normed,
                &layer.attn_q_b,
                &scratch.q_buf,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;
            self.encode_dense_linear(
                enc,
                total_tokens,
                &scratch.normed_h,
                &layer.attn_kv,
                &scratch.kv_raw,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;
            encode_rmsnorm(
                enc,
                &scratch.kv_raw,
                &layer.attn_kv_a_norm,
                &scratch.kv_normed,
                hd,
                total_tokens,
                rms_eps,
            )?;

            // Per-lane plain RoPE -> mode == 3 non-causal BlockUniformSwa -> inverse plain RoPE (DeRoPE).
            for (lane_idx, req) in requests.iter().enumerate() {
                let toff = lane_offsets[lane_idx];
                let lt = req.draft_len;
                let rope_p0 = req.seq_pos;

                let q_lane = scratch.q_buf.byte_slice(
                    toff * n_head * hd * size_of::<f32>(),
                    lt * n_head * hd * size_of::<f32>(),
                )?;
                let kv_norm_lane = scratch
                    .kv_normed
                    .byte_slice(toff * hd * size_of::<f32>(), lt * hd * size_of::<f32>())?;
                let kv_roped_lane = scratch
                    .kv_roped
                    .byte_slice(toff * hd * size_of::<f32>(), lt * hd * size_of::<f32>())?;
                let kv_f16_lane = scratch
                    .kv_f16
                    .byte_slice(toff * hd * size_of::<u16>(), lt * hd * size_of::<u16>())?;
                let attn_out_lane = scratch.attn_raw_out.byte_slice(
                    toff * n_head * hd * size_of::<f32>(),
                    lt * n_head * hd * size_of::<f32>(),
                )?;

                let q_rope = TrailingYarnRopeShape::contiguous(
                    lt, n_head, hd, rotary_dim, rope_p0, false, rope_cfg,
                )?;
                encode_rope_trailing_yarn_f32(enc, q_rope, &q_lane, None, &q_lane)?;

                let kv_rope = TrailingYarnRopeShape::contiguous(
                    lt, 1, hd, rotary_dim, rope_p0, false, rope_cfg,
                )?;
                encode_rope_trailing_yarn_f32(enc, kv_rope, &kv_norm_lane, None, &kv_roped_lane)?;
                encode_ggml_f32_to_f16(enc, lt, hd, &kv_roped_lane, &kv_f16_lane)?;

                // Restrict main-track SWA ring visibility to ONLY valid populated context slots
                // (crucial after a DSV4SNAP v1 hit or v2 fingerprint mismatch when valid_tokens < swa).
                let valid = req.draft_state.valid_tokens.min(swa);
                let (attn_p0, attn_swa) = if valid == 0 {
                    (0usize, swa)
                } else {
                    (req.draft_state.next_pos, valid)
                };
                let attn_shape = HybridKvAttnShape::new(
                    lt,
                    n_head,
                    hd,
                    attn_p0,
                    attn_swa,
                    swa,
                    hd,
                    1.0 / (hd as f32).sqrt(),
                )?;
                encode_hybrid_kv_attn(
                    enc,
                    attn_shape,
                    HybridKvDtype::F16,
                    HybridKvAttnMode::BlockUniformSwa {
                        block_kv: &kv_f16_lane,
                        block_len: lt,
                        block_row_stride: hd,
                    },
                    &q_lane,
                    &req.draft_state.swa_kv[il],
                    &layer.attn_sinks,
                    None,
                    &attn_out_lane,
                )?;

                // Mandatory inverse trailing plain RoPE (`ggml_rope_ext_back`).
                let inv_rope = TrailingYarnRopeShape::contiguous(
                    lt, n_head, hd, rotary_dim, rope_p0, true, rope_cfg,
                )?;
                encode_rope_trailing_yarn_f32(enc, inv_rope, &attn_out_lane, None, &attn_out_lane)?;
            }

            // Grouped `o_lora`: `attn_output_a` -> `attn_output_b`.
            self.encode_grouped_o_a(
                enc,
                total_tokens,
                o_groups,
                group_in,
                o_rank,
                &scratch.attn_raw_out,
                &layer.attn_output_a,
                &scratch.o_a_in_gtd,
                &scratch.o_a_out_gtd,
                &scratch.o_a_out,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;
            self.encode_dense_linear(
                enc,
                total_tokens,
                &scratch.o_a_out,
                &layer.attn_output_b,
                &scratch.attn_out,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;

            // Attention mHC post-combine.
            encode_mhc_post_combine(
                enc,
                total_tokens,
                h,
                &scratch.inp_4s,
                &scratch.attn_out,
                &scratch.attn_post,
                &scratch.attn_comb,
                &scratch.inp_4s,
            )?;

            // FFN mHC mixes + lagged collapse (using `attn_pre`) + `ffn_norm`.
            encode_rmsnorm(
                enc,
                &scratch.inp_4s,
                &scratch.ones_4h,
                &scratch.flat_normed,
                IHC_NUM_STREAMS * h,
                total_tokens,
                rms_eps,
            )?;
            self.encode_dense_linear(
                enc,
                total_tokens,
                &scratch.flat_normed,
                &layer.hc_ffn_fn,
                &scratch.hc_mixes,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;
            encode_mhc_sinkhorn_mixes(
                enc,
                mhc_shape,
                &scratch.hc_mixes,
                &layer.hc_ffn_scale,
                &layer.hc_ffn_base,
                &scratch.ffn_pre,
                &scratch.ffn_post,
                &scratch.ffn_comb,
            )?;
            encode_mhc_pre_collapse(
                enc,
                total_tokens,
                h,
                &scratch.inp_4s,
                Some(&scratch.attn_pre),
                &scratch.cur_h,
            )?;
            encode_rmsnorm(
                enc,
                &scratch.cur_h,
                &layer.ffn_norm,
                &scratch.normed_h,
                h,
                total_tokens,
                rms_eps,
            )?;

            // Router logits + MXFP4 routed MoE (`SqrtSoftplus`, top-3, `PreClampedSwiGlu`).
            self.encode_dense_linear(
                enc,
                total_tokens,
                &scratch.normed_h,
                &layer.ffn_gate_inp,
                &scratch.router_logits,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;
            let exp_clamp = self.config.swiglu_clamp_exp[il];
            let shexp_clamp = self.config.swiglu_clamp_shexp[il];
            encode_ggml_moe(
                enc,
                Some(GgmlMoeRouterLaunch {
                    logits: &scratch.router_logits,
                    bias: Some(&layer.exp_probs_b),
                    config: router_cfg,
                }),
                &scratch.normed_h,
                layer.ffn_gate_exps.as_slice(&self.weights.shard_buffer),
                layer.ffn_up_exps.as_slice(&self.weights.shard_buffer),
                layer.ffn_down_exps.as_slice(&self.weights.shard_buffer),
                &scratch.moe_ws,
                total_tokens,
                n_exp,
                exp_top_k,
                h,
                exp_ff,
                MoeActivationKind::PreClampedSwiGlu { limit: exp_clamp },
                MoeCombineEpilogue::PlainOut(&scratch.moe_out),
            )?;

            // BF16 shared expert + sum with routed MoE.
            if let (Some(sh_g), Some(sh_u), Some(sh_d)) = (
                &layer.ffn_gate_shexp,
                &layer.ffn_up_shexp,
                &layer.ffn_down_shexp,
            ) {
                self.encode_dense_linear(
                    enc,
                    total_tokens,
                    &scratch.normed_h,
                    sh_g,
                    &scratch.sh_gate,
                    &scratch.x_half_shared,
                    scratch.w_tiled.as_ref(),
                )?;
                self.encode_dense_linear(
                    enc,
                    total_tokens,
                    &scratch.normed_h,
                    sh_u,
                    &scratch.sh_up,
                    &scratch.x_half_shared,
                    scratch.w_tiled.as_ref(),
                )?;
                encode_pre_clamped_swiglu(
                    enc,
                    &scratch.sh_gate,
                    &scratch.sh_up,
                    &scratch.sh_inter,
                    total_tokens * sh_ff,
                    shexp_clamp,
                )?;
                self.encode_dense_linear(
                    enc,
                    total_tokens,
                    &scratch.sh_inter,
                    sh_d,
                    &scratch.sh_out,
                    &scratch.x_half_shared,
                    scratch.w_tiled.as_ref(),
                )?;
                encode_add_f32(
                    enc,
                    &scratch.moe_out,
                    &scratch.sh_out,
                    &scratch.ffn_out,
                    total_tokens * h,
                )?;
            } else {
                encode_copy_f32(enc, &scratch.moe_out, &scratch.ffn_out, total_tokens * h)?;
            }

            encode_mhc_post_combine(
                enc,
                total_tokens,
                h,
                &scratch.inp_4s,
                &scratch.ffn_out,
                &scratch.ffn_post,
                &scratch.ffn_comb,
                &scratch.inp_4s,
            )?;
            encode_copy_f32(
                enc,
                &scratch.ffn_pre,
                &scratch.prev_ffn_pre,
                total_tokens * IHC_NUM_STREAMS,
            )?;
        }

        // Step 2: Final single-pass collapse (`prev_ffn_pre` -> un-normed `final_h`).
        encode_mhc_pre_collapse(
            enc,
            total_tokens,
            h,
            &scratch.inp_4s,
            Some(&scratch.prev_ffn_pre),
            &scratch.final_h,
        )?;

        // Pre-norm confidence head hidden projection: `conf_h[t] = conf_proj[0..H] · final_h[t]`.
        if let Some(conf_proj_h) = &self.weights.conf_proj_h {
            encode_f32_matmul_row(
                enc,
                total_tokens,
                1,
                h,
                &scratch.final_h,
                conf_proj_h,
                &scratch.conf_h,
            )?;
        }

        // `output_norm(final_h)` -> shared target `lm_head` -> `base_logits [total_tokens, vocab]`.
        encode_rmsnorm(
            enc,
            &scratch.final_h,
            &self.weights.output_norm,
            &scratch.final_normed,
            h,
            total_tokens,
            rms_eps,
        )?;
        target.encode_lm_head_f32(
            enc,
            total_tokens,
            &scratch.final_normed,
            &scratch.base_logits,
            &scratch.x_half_shared,
            scratch.w_tiled.as_ref(),
        )?;

        // Step 3: Chained GPU Markov head + confidence projection + GPU argmax (`i = 0..max_block_len`).
        let lane_ids_bytes = lane_count * size_of::<u32>();
        let vocab_row_bytes = v * size_of::<f32>();

        // Determine banned-token masking strategy for `encode_sample_verify_entropy`.
        let ban_plan = plan_banned_token_masking(requests, v)?;

        for step in 0..max_block_len {
            let prev_ids_buf = if step == 0 {
                scratch.markov_init_prev.byte_slice(0, lane_ids_bytes)?
            } else {
                scratch
                    .markov_draft_ids
                    .byte_slice((step - 1) * lane_ids_bytes, lane_ids_bytes)?
            };
            let w1_prev_slice = scratch
                .markov_w1_prev
                .byte_slice(0, lane_count * r * size_of::<f32>())?;
            match &self.weights.markov_w1 {
                MarkovW1Weight::Bf16 { buffer } => encode_embed_gather_bf16(
                    enc,
                    lane_count,
                    v,
                    r,
                    buffer,
                    &prev_ids_buf,
                    &w1_prev_slice,
                )?,
                MarkovW1Weight::F32 { buffer } => encode_embed_gather_f32(
                    enc,
                    lane_count,
                    v,
                    r,
                    buffer,
                    &prev_ids_buf,
                    &w1_prev_slice,
                )?,
            }

            if let Some(conf_proj_m) = &self.weights.conf_proj_m {
                let conf_m_step = scratch.conf_m.byte_slice(
                    step * lane_count * size_of::<f32>(),
                    lane_count * size_of::<f32>(),
                )?;
                encode_f32_matmul_row(
                    enc,
                    lane_count,
                    1,
                    r,
                    &w1_prev_slice,
                    conf_proj_m,
                    &conf_m_step,
                )?;
            }

            let bias_slice = scratch
                .markov_bias
                .byte_slice(0, lane_count * vocab_row_bytes)?;
            self.encode_dense_linear(
                enc,
                lane_count,
                &w1_prev_slice,
                &self.weights.markov_w2,
                &bias_slice,
                &scratch.x_half_shared,
                scratch.w_tiled.as_ref(),
            )?;

            for lane_idx in 0..lane_count {
                let row_in_lane = step.min(lane_draft_lens[lane_idx] - 1);
                let base_row = lane_offsets[lane_idx] + row_in_lane;
                let base_slice = scratch
                    .base_logits
                    .byte_slice(base_row * vocab_row_bytes, vocab_row_bytes)?;
                let lane_bias =
                    bias_slice.byte_slice(lane_idx * vocab_row_bytes, vocab_row_bytes)?;
                let lane_out = scratch
                    .markov_step_logits
                    .byte_slice(lane_idx * vocab_row_bytes, vocab_row_bytes)?;
                encode_add_f32(enc, &base_slice, &lane_bias, &lane_out, v)?;
                if let Some(w2_bias) = &self.weights.markov_w2_bias {
                    encode_add_f32(enc, &lane_out, w2_bias, &lane_out, v)?;
                }
                if capture_logits && step < lane_draft_lens[lane_idx] {
                    if let Some(diag_buf) = &scratch.markov_diag_logits {
                        let diag_dst =
                            diag_buf.byte_slice(base_row * vocab_row_bytes, vocab_row_bytes)?;
                        encode_copy_f32(enc, &lane_out, &diag_dst, v)?;
                    }
                }
            }

            let step_logits_slice = scratch
                .markov_step_logits
                .byte_slice(0, lane_count * vocab_row_bytes)?;
            let best_out_step = scratch
                .markov_draft_ids
                .byte_slice(step * lane_ids_bytes, lane_ids_bytes)?;

            if !ban_plan.per_lane_fallback {
                let zero_think = vec![0.0f32; lane_count];
                encode_sample_verify_entropy(
                    enc,
                    &VerifyEntropyLaunch {
                        config: ResponsePenaltyConfig {
                            vocab_size: v,
                            rows: lane_count,
                            frequency_penalty: 0.0,
                            presence_penalty: 0.0,
                            repetition_penalty: 1.0,
                            stop_token_ids: &ban_plan.shared_stop_ids,
                            row_stop_bias: &ban_plan.shared_stop_biases,
                            think_end_token_id: None,
                            row_think_bias: &zero_think,
                            banned_token_id: ban_plan.uniform_single_ban,
                        },
                        mode: VerifyAcceptMode::Exact,
                        entropy_ratio: 0.0,
                        entropy_delta: 0.0,
                        draft_tokens: &[],
                        logits: &step_logits_slice,
                        counts: None,
                        partial_scratch: &scratch.verify_partial,
                        best_tokens_out: &best_out_step,
                        summary_out: &scratch.verify_summary,
                        row_stats_out: &scratch.verify_row_stats,
                    },
                )?;
            } else {
                // Rare heterogeneous multi-ban fallback: dispatch 1 row per lane inside same CB.
                let zero_think = [0.0f32; 1];
                for (lane_idx, req) in requests.iter().enumerate() {
                    let row_logits = scratch
                        .markov_step_logits
                        .byte_slice(lane_idx * vocab_row_bytes, vocab_row_bytes)?;
                    let row_best =
                        best_out_step.byte_slice(lane_idx * size_of::<u32>(), size_of::<u32>())?;
                    let (ban_one, stop_slice, stop_bias) = match req.banned_token_ids {
                        [] => (None, &[][..], [0.0f32; 1]),
                        [single] => (Some(*single), &[][..], [0.0f32; 1]),
                        many => (None, many, [ROW_BANNED_LOGIT_BIAS; 1]),
                    };
                    encode_sample_verify_entropy(
                        enc,
                        &VerifyEntropyLaunch {
                            config: ResponsePenaltyConfig {
                                vocab_size: v,
                                rows: 1,
                                frequency_penalty: 0.0,
                                presence_penalty: 0.0,
                                repetition_penalty: 1.0,
                                stop_token_ids: stop_slice,
                                row_stop_bias: &stop_bias,
                                think_end_token_id: None,
                                row_think_bias: &zero_think,
                                banned_token_id: ban_one,
                            },
                            mode: VerifyAcceptMode::Exact,
                            entropy_ratio: 0.0,
                            entropy_delta: 0.0,
                            draft_tokens: &[],
                            logits: &row_logits,
                            counts: None,
                            partial_scratch: &scratch.verify_partial,
                            best_tokens_out: &row_best,
                            summary_out: &scratch.verify_summary,
                            row_stats_out: &scratch.verify_row_stats,
                        },
                    )?;
                }
            }
        }

        Ok(DsparkEncodedDraftPlan {
            lane_count,
            max_block_len,
            total_tokens,
            lane_offsets,
            lane_draft_lens,
            lane_conf_thresholds,
            capture_logits,
        })
    }

    /// Read back drafted token IDs and confidence scores after the command buffer
    /// encoded by [`Self::encode_draft_block_batched`] has completed.
    pub fn read_draft_block_outputs(
        &self,
        plan: &DsparkEncodedDraftPlan,
    ) -> Result<Vec<DsparkDraftOutput>, DsparkError> {
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let id_count = plan.max_block_len * plan.lane_count;
        let id_bytes = scratch
            .markov_draft_ids
            .read_range(0, id_count * size_of::<u32>())?;
        let draft_ids: Vec<u32> = id_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();

        let has_conf = self.config.has_confidence_head;
        let (conf_h, conf_m) = if has_conf {
            (
                scratch.conf_h.read_range_f32(0, plan.total_tokens)?,
                scratch.conf_m.read_range_f32(0, id_count)?,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        let mut outputs = Vec::with_capacity(plan.lane_count);
        for lane_idx in 0..plan.lane_count {
            let offset = plan.lane_offsets[lane_idx];
            let draft_len = plan.lane_draft_lens[lane_idx];
            let thresh = plan.lane_conf_thresholds[lane_idx];
            let mut tokens = Vec::with_capacity(draft_len);
            let mut confidences = Vec::with_capacity(draft_len);
            for step in 0..draft_len {
                let conf = if has_conf {
                    let raw = conf_h[offset + step]
                        + conf_m[step * plan.lane_count + lane_idx]
                        + self.weights.conf_proj_bias;
                    sigmoid_f32(raw)
                } else {
                    1.0f32
                };
                if thresh > 0.0 && conf < thresh {
                    break;
                }
                tokens.push(draft_ids[step * plan.lane_count + lane_idx]);
                confidences.push(conf);
            }
            outputs.push(DsparkDraftOutput {
                tokens,
                confidences,
            });
        }
        Ok(outputs)
    }

    /// Standalone synchronous batched draft pass (`encode` + `finish` + readback).
    pub fn draft_block_batched(
        &self,
        target: &DeepSeekV4FlashModel,
        requests: &[DsparkDraftRequest<'_>],
    ) -> Result<Vec<DsparkDraftOutput>, DsparkError> {
        let enc = self.device.encode()?;
        let plan = self.encode_draft_block_batched(&enc, target, requests, false)?;
        enc.finish()?;
        self.read_draft_block_outputs(&plan)
    }

    /// Diagnostic single-lane draft pass returning full Markov-biased logits and
    /// pre-truncation confidence scores for FP64 CPU parity tests.
    pub fn draft_block_with_diagnostics(
        &self,
        target: &DeepSeekV4FlashModel,
        request: &DsparkDraftRequest<'_>,
    ) -> Result<DsparkDraftDiagnostics, DsparkError> {
        let enc = self.device.encode()?;
        let plan =
            self.encode_draft_block_batched(&enc, target, std::slice::from_ref(request), true)?;
        enc.finish()?;
        let out = self.read_draft_block_outputs(&plan)?.pop().unwrap();

        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let logits = if plan.capture_logits {
            if let Some(diag) = &scratch.markov_diag_logits {
                diag.read_range_f32(0, plan.total_tokens * self.config.vocab_size)?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        Ok(DsparkDraftDiagnostics {
            tokens: out.tokens,
            confidences: out.confidences,
            logits,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dense_linear(
        &self,
        enc: &Encoder<'_>,
        rows: usize,
        x_f32: &Buffer,
        weight: &DenseLinearWeight,
        out_f32: &Buffer,
        x_half_scratch: &Buffer,
        w_tiled_scratch: Option<&Buffer>,
    ) -> Result<(), GpuError> {
        match weight {
            DenseLinearWeight::Ggml {
                format,
                byte_offset,
                out_features,
                in_features,
                ..
            } => {
                let shape = GgmlLinearShape::new(*format, rows, *out_features, *in_features)?;
                let w = GgmlWeight::new(*format, &self.weights.shard_buffer, *byte_offset);
                let _ = encode_ggml_linear(
                    enc,
                    shape,
                    x_f32,
                    w,
                    out_f32,
                    GgmlLinearScratch {
                        x_half: (rows >= 2).then_some(x_half_scratch),
                        w_tiled: w_tiled_scratch,
                    },
                )?;
                Ok(())
            }
            DenseLinearWeight::F32 {
                buffer,
                out_features,
                in_features,
            } => encode_f32_matmul_row(
                enc,
                rows,
                *out_features,
                *in_features,
                x_f32,
                buffer,
                out_f32,
            ),
            DenseLinearWeight::Bf16 {
                buffer,
                out_features,
                in_features,
            } => encode_bf16_matmul_f32(
                enc,
                rows,
                *out_features,
                *in_features,
                x_f32,
                buffer,
                out_f32,
            ),
            DenseLinearWeight::F16 {
                buffer,
                out_features,
                in_features,
            } => encode_grouped_linear(
                enc,
                GroupedLinearShape::new(rows, 1, *in_features, *out_features)?,
                GroupedLinearWeightDtype::F16,
                x_f32,
                buffer,
                out_f32,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_grouped_o_a(
        &self,
        enc: &Encoder<'_>,
        tokens: usize,
        num_groups: usize,
        group_in: usize,
        group_out: usize,
        x_tgd: &Buffer,
        weight: &DenseLinearWeight,
        in_gtd: &Buffer,
        out_gtd: &Buffer,
        out_tgd: &Buffer,
        x_half_scratch: &Buffer,
        w_tiled_scratch: Option<&Buffer>,
    ) -> Result<(), GpuError> {
        match weight {
            DenseLinearWeight::F32 { buffer, .. } => encode_grouped_linear(
                enc,
                GroupedLinearShape::new(tokens, num_groups, group_in, group_out)?,
                GroupedLinearWeightDtype::F32,
                x_tgd,
                buffer,
                out_tgd,
            ),
            DenseLinearWeight::Bf16 { buffer, .. } => encode_grouped_linear(
                enc,
                GroupedLinearShape::new(tokens, num_groups, group_in, group_out)?,
                GroupedLinearWeightDtype::Bf16,
                x_tgd,
                buffer,
                out_tgd,
            ),
            DenseLinearWeight::F16 { buffer, .. } => encode_grouped_linear(
                enc,
                GroupedLinearShape::new(tokens, num_groups, group_in, group_out)?,
                GroupedLinearWeightDtype::F16,
                x_tgd,
                buffer,
                out_tgd,
            ),
            DenseLinearWeight::Ggml {
                format,
                byte_offset,
                ..
            } => {
                let (src_grouped, dst_grouped) = if tokens == 1 {
                    (x_tgd, out_tgd)
                } else {
                    encode_transpose_tgd_to_gtd_f32(
                        enc, tokens, num_groups, group_in, x_tgd, in_gtd,
                    )?;
                    (in_gtd, out_gtd)
                };
                let row_bytes = format.row_bytes(group_in)?;
                let group_weight_bytes = (group_out * row_bytes) as u64;
                let in_slice_bytes = tokens * group_in * size_of::<f32>();
                let out_slice_bytes = tokens * group_out * size_of::<f32>();
                let shape = GgmlLinearShape::new(*format, tokens, group_out, group_in)?;
                for g in 0..num_groups {
                    let x_g = src_grouped.byte_slice(g * in_slice_bytes, in_slice_bytes)?;
                    let out_g = dst_grouped.byte_slice(g * out_slice_bytes, out_slice_bytes)?;
                    let w_g = GgmlWeight::new(
                        *format,
                        &self.weights.shard_buffer,
                        byte_offset + (g as u64) * group_weight_bytes,
                    );
                    let _ = encode_ggml_linear(
                        enc,
                        shape,
                        &x_g,
                        w_g,
                        &out_g,
                        GgmlLinearScratch {
                            x_half: (tokens >= 2).then_some(x_half_scratch),
                            w_tiled: w_tiled_scratch,
                        },
                    )?;
                }
                if tokens > 1 {
                    encode_transpose_gtd_to_tgd_f32(
                        enc, tokens, num_groups, group_out, out_gtd, out_tgd,
                    )?;
                }
                Ok(())
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Internal Helpers: Metadata, Fingerprinting, Weight Binding & Banned Masking
// ---------------------------------------------------------------------------

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn f32_slice_to_le_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(std::mem::size_of_val(values));
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

struct BannedMaskPlan {
    uniform_single_ban: Option<u32>,
    shared_stop_ids: Vec<u32>,
    shared_stop_biases: Vec<f32>,
    per_lane_fallback: bool,
}

fn plan_banned_token_masking(
    requests: &[DsparkDraftRequest<'_>],
    vocab_size: usize,
) -> Result<BannedMaskPlan, DsparkError> {
    let mut first_non_empty: Option<&[u32]> = None;
    let mut all_same = true;
    for req in requests {
        for &id in req.banned_token_ids {
            if (id as usize) >= vocab_size {
                return Err(DsparkError::InvalidInput(format!(
                    "banned token id {id} >= vocab_size {vocab_size}"
                )));
            }
        }
        if req.banned_token_ids.len() > MAX_RESPONSE_STOP_TOKENS {
            return Err(DsparkError::InvalidInput(format!(
                "banned_token_ids len {} exceeds max {MAX_RESPONSE_STOP_TOKENS}",
                req.banned_token_ids.len()
            )));
        }
        if !req.banned_token_ids.is_empty() {
            match first_non_empty {
                None => first_non_empty = Some(req.banned_token_ids),
                Some(prev) if prev != req.banned_token_ids => all_same = false,
                Some(_) => {}
            }
        }
    }

    let Some(shared) = first_non_empty else {
        return Ok(BannedMaskPlan {
            uniform_single_ban: None,
            shared_stop_ids: Vec::new(),
            shared_stop_biases: vec![0.0f32; requests.len()],
            per_lane_fallback: false,
        });
    };
    if !all_same {
        return Ok(BannedMaskPlan {
            uniform_single_ban: None,
            shared_stop_ids: Vec::new(),
            shared_stop_biases: Vec::new(),
            per_lane_fallback: true,
        });
    }

    let all_have_ban = requests.iter().all(|r| !r.banned_token_ids.is_empty());
    if all_have_ban && shared.len() == 1 {
        return Ok(BannedMaskPlan {
            uniform_single_ban: Some(shared[0]),
            shared_stop_ids: Vec::new(),
            shared_stop_biases: vec![0.0f32; requests.len()],
            per_lane_fallback: false,
        });
    }
    let biases = requests
        .iter()
        .map(|r| {
            if r.banned_token_ids.is_empty() {
                0.0f32
            } else {
                ROW_BANNED_LOGIT_BIAS
            }
        })
        .collect();
    Ok(BannedMaskPlan {
        uniform_single_ban: None,
        shared_stop_ids: shared.to_vec(),
        shared_stop_biases: biases,
        per_lane_fallback: false,
    })
}

fn compute_drafter_fingerprint(
    file: &GgufFile,
    target_layers: &[usize],
    block_size: usize,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"genie-dspark-fp-v1");
    h.update(file.file_len.to_le_bytes());
    h.update((block_size as u64).to_le_bytes());
    h.update((target_layers.len() as u64).to_le_bytes());
    for &l in target_layers {
        h.update((l as u64).to_le_bytes());
    }
    h.update((file.tensors.len() as u64).to_le_bytes());
    for t in &file.tensors {
        h.update((t.name.len() as u64).to_le_bytes());
        h.update(t.name.as_bytes());
        h.update(t.ggml_type.as_u32().to_le_bytes());
        h.update((t.dims.len() as u64).to_le_bytes());
        for &d in &t.dims {
            h.update(d.to_le_bytes());
        }
        h.update(t.data_offset.to_le_bytes());
        h.update(t.byte_len.to_le_bytes());
    }
    h.finalize().into()
}

fn req_tensor<'a>(file: &'a GgufFile, name: &str) -> Result<&'a GgufTensorInfo, DsparkError> {
    file.tensor(name)
        .ok_or_else(|| DeepSeekV4WeightsError::MissingTensor(name.to_owned()).into())
}

fn slice_shard(shard_buf: &Buffer, info: &GgufTensorInfo) -> Result<Buffer, DsparkError> {
    let offset = usize::try_from(info.data_offset).map_err(|_| {
        DsparkError::Gguf(GgufError::SizeOverflow {
            context: "dspark tensor buffer offset",
        })
    })?;
    let len = usize::try_from(info.byte_len).map_err(|_| {
        DsparkError::Gguf(GgufError::SizeOverflow {
            context: "dspark tensor buffer len",
        })
    })?;
    Ok(shard_buf.byte_slice(offset, len)?)
}

fn bind_as_f32(
    device: &Device,
    shard_buf: &Buffer,
    raw_file: &[u8],
    name: &str,
    info: &GgufTensorInfo,
    count: usize,
) -> Result<Buffer, DsparkError> {
    match info.ggml_type {
        GgmlType::F32 => slice_shard(shard_buf, info),
        GgmlType::F16 | GgmlType::Bf16 => {
            let start = usize::try_from(info.data_offset).map_err(|_| {
                DsparkError::Gguf(GgufError::SizeOverflow {
                    context: "dspark f16/bf16 tensor offset",
                })
            })?;
            let len = usize::try_from(info.byte_len).map_err(|_| {
                DsparkError::Gguf(GgufError::SizeOverflow {
                    context: "dspark f16/bf16 tensor len",
                })
            })?;
            let end = start
                .checked_add(len)
                .ok_or(DsparkError::Gguf(GgufError::SizeOverflow {
                    context: "dspark f16/bf16 tensor end",
                }))?;
            let slice = raw_file.get(start..end).ok_or_else(|| {
                DsparkError::Gguf(GgufError::TensorOutOfBounds {
                    name: name.to_owned(),
                    offset: info.data_offset,
                    byte_len: info.byte_len,
                    file_len: raw_file.len() as u64,
                })
            })?;
            let mut f32_bytes = Vec::with_capacity(count * size_of::<f32>());
            for &chunk in slice.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                let val = if info.ggml_type == GgmlType::F16 {
                    f16_to_f32(bits)
                } else {
                    f32::from_bits(u32::from(bits) << 16)
                };
                f32_bytes.extend_from_slice(&val.to_le_bytes());
            }
            Ok(device.buffer_from_bytes(&f32_bytes)?)
        }
        other => Err(DeepSeekV4WeightsError::UnsupportedType {
            tensor: name.to_owned(),
            ggml_type: other,
            role: "DSpark FP32 vector/norm/conf weight",
        }
        .into()),
    }
}

fn bind_f32_1d(
    device: &Device,
    shard_buf: &Buffer,
    raw_file: &[u8],
    file: &GgufFile,
    name: &str,
    expected_len: usize,
) -> Result<Buffer, DsparkError> {
    let info = req_tensor(file, name)?;
    if info.dims != [expected_len as u64] {
        return Err(DeepSeekV4WeightsError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: vec![expected_len as u64],
            actual: info.dims.clone(),
        }
        .into());
    }
    bind_as_f32(device, shard_buf, raw_file, name, info, expected_len)
}

fn bind_f32_2d(
    device: &Device,
    shard_buf: &Buffer,
    raw_file: &[u8],
    file: &GgufFile,
    name: &str,
    outer: usize,
    inner: usize,
) -> Result<Buffer, DsparkError> {
    let info = req_tensor(file, name)?;
    if info.dims != [inner as u64, outer as u64] {
        return Err(DeepSeekV4WeightsError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: vec![inner as u64, outer as u64],
            actual: info.dims.clone(),
        }
        .into());
    }
    bind_as_f32(device, shard_buf, raw_file, name, info, outer * inner)
}

fn bind_markov_w1(
    device: &Device,
    shard_buf: &Buffer,
    raw_file: &[u8],
    file: &GgufFile,
    name: &str,
    vocab: usize,
    rank: usize,
) -> Result<MarkovW1Weight, DsparkError> {
    let info = req_tensor(file, name)?;
    if info.dims != [rank as u64, vocab as u64] {
        return Err(DeepSeekV4WeightsError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: vec![rank as u64, vocab as u64],
            actual: info.dims.clone(),
        }
        .into());
    }
    match info.ggml_type {
        GgmlType::Bf16 => Ok(MarkovW1Weight::Bf16 {
            buffer: slice_shard(shard_buf, info)?,
        }),
        GgmlType::F32 => Ok(MarkovW1Weight::F32 {
            buffer: slice_shard(shard_buf, info)?,
        }),
        GgmlType::F16 => Ok(MarkovW1Weight::F32 {
            buffer: bind_as_f32(device, shard_buf, raw_file, name, info, vocab * rank)?,
        }),
        other => Err(DeepSeekV4WeightsError::UnsupportedType {
            tensor: name.to_owned(),
            ggml_type: other,
            role: "DSpark markov_w1 table (expected BF16/F32/F16)",
        }
        .into()),
    }
}

fn bind_dense_entry(
    shard_buf: &Buffer,
    name: &str,
    info: &GgufTensorInfo,
    out_features: usize,
    in_features: usize,
) -> Result<DenseLinearWeight, DsparkError> {
    match info.ggml_type {
        GgmlType::Q8_0 | GgmlType::Q5_K => {
            let format = if info.ggml_type == GgmlType::Q8_0 {
                GgmlWeightFormat::Q8_0
            } else {
                GgmlWeightFormat::Q5K
            };
            Ok(DenseLinearWeight::Ggml {
                format,
                shard_index: 0,
                byte_offset: info.data_offset,
                out_features,
                in_features,
            })
        }
        GgmlType::F32 => Ok(DenseLinearWeight::F32 {
            buffer: slice_shard(shard_buf, info)?,
            out_features,
            in_features,
        }),
        GgmlType::Bf16 => Ok(DenseLinearWeight::Bf16 {
            buffer: slice_shard(shard_buf, info)?,
            out_features,
            in_features,
        }),
        GgmlType::F16 => Ok(DenseLinearWeight::F16 {
            buffer: slice_shard(shard_buf, info)?,
            out_features,
            in_features,
        }),
        other => Err(DeepSeekV4WeightsError::UnsupportedType {
            tensor: name.to_owned(),
            ggml_type: other,
            role: "DSpark dense linear projection",
        }
        .into()),
    }
}

fn bind_dense_2d(
    shard_buf: &Buffer,
    file: &GgufFile,
    name: &str,
    out_features: usize,
    in_features: usize,
) -> Result<DenseLinearWeight, DsparkError> {
    let info = req_tensor(file, name)?;
    if info.dims != [in_features as u64, out_features as u64] {
        return Err(DeepSeekV4WeightsError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: vec![in_features as u64, out_features as u64],
            actual: info.dims.clone(),
        }
        .into());
    }
    bind_dense_entry(shard_buf, name, info, out_features, in_features)
}

fn bind_output_a(
    shard_buf: &Buffer,
    file: &GgufFile,
    name: &str,
    group_in: usize,
    group_out: usize,
    num_groups: usize,
) -> Result<DenseLinearWeight, DsparkError> {
    let info = req_tensor(file, name)?;
    let total_out = group_out * num_groups;
    let ok_2d = info.dims == [group_in as u64, total_out as u64];
    let ok_3d = info.dims == [group_in as u64, group_out as u64, num_groups as u64];
    if !ok_2d && !ok_3d {
        return Err(DeepSeekV4WeightsError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: vec![group_in as u64, total_out as u64],
            actual: info.dims.clone(),
        }
        .into());
    }
    bind_dense_entry(shard_buf, name, info, total_out, group_in)
}

fn bind_routed_3d(
    file: &GgufFile,
    name: &str,
    num_experts: usize,
    out_features: usize,
    in_features: usize,
) -> Result<DsparkRoutedWeight, DsparkError> {
    let info = req_tensor(file, name)?;
    if info.dims != [in_features as u64, out_features as u64, num_experts as u64] {
        return Err(DeepSeekV4WeightsError::ShapeMismatch {
            tensor: name.to_owned(),
            expected: vec![in_features as u64, out_features as u64, num_experts as u64],
            actual: info.dims.clone(),
        }
        .into());
    }
    let format = match info.ggml_type {
        GgmlType::Mxfp4 => GgmlMoeFormat::Mxfp4,
        GgmlType::Iq1S => GgmlMoeFormat::Iq1S,
        GgmlType::Iq1M => GgmlMoeFormat::Iq1M,
        GgmlType::Iq2Xxs => GgmlMoeFormat::Iq2Xxs,
        GgmlType::Iq2Xs => GgmlMoeFormat::Iq2Xs,
        GgmlType::Iq2S => GgmlMoeFormat::Iq2S,
        other => {
            return Err(DeepSeekV4WeightsError::UnsupportedType {
                tensor: name.to_owned(),
                ggml_type: other,
                role: "DSpark routed MoE expert tensor (expected MXFP4 or IQ1/IQ2)",
            }
            .into());
        }
    };
    let row_bytes = info.row_bytes()?;
    let expert_stride_bytes =
        row_bytes
            .checked_mul(out_features as u64)
            .ok_or(DsparkError::Gguf(GgufError::SizeOverflow {
                context: "dspark routed expert stride",
            }))?;
    let row_stride_bytes = usize::try_from(row_bytes).map_err(|_| {
        DsparkError::Gguf(GgufError::SizeOverflow {
            context: "dspark routed row stride",
        })
    })?;
    Ok(DsparkRoutedWeight {
        format,
        byte_offset: info.data_offset,
        expert_stride_bytes,
        row_stride_bytes,
    })
}

fn meta_as_usize(key: &str, val: &GgufMetadataValue) -> Result<usize, DsparkError> {
    let raw = match *val {
        GgufMetadataValue::U8(v) => u64::from(v),
        GgufMetadataValue::U16(v) => u64::from(v),
        GgufMetadataValue::U32(v) => u64::from(v),
        GgufMetadataValue::U64(v) => v,
        GgufMetadataValue::I8(v) if v >= 0 => v as u64,
        GgufMetadataValue::I16(v) if v >= 0 => v as u64,
        GgufMetadataValue::I32(v) if v >= 0 => v as u64,
        GgufMetadataValue::I64(v) if v >= 0 => v as u64,
        _ => {
            return Err(DsparkError::InvalidConfig(format!(
                "key '{key}' must be a non-negative integer"
            )));
        }
    };
    usize::try_from(raw)
        .map_err(|_| DsparkError::InvalidConfig(format!("key '{key}' value {raw} overflows usize")))
}

fn req_usize(file: &GgufFile, key: &str) -> Result<usize, DsparkError> {
    let val = file
        .metadata(key)
        .ok_or_else(|| DsparkError::InvalidConfig(format!("missing required key '{key}'")))?;
    meta_as_usize(key, val)
}

fn opt_usize(file: &GgufFile, key: &str) -> Result<Option<usize>, DsparkError> {
    match file.metadata(key) {
        Some(val) => Ok(Some(meta_as_usize(key, val)?)),
        None => Ok(None),
    }
}

fn opt_u32(file: &GgufFile, key: &str) -> Result<Option<u32>, DsparkError> {
    match opt_usize(file, key)? {
        Some(v) => u32::try_from(v)
            .map(Some)
            .map_err(|_| DsparkError::InvalidConfig(format!("key '{key}' overflows u32"))),
        None => Ok(None),
    }
}

fn opt_f32(file: &GgufFile, key: &str) -> Result<Option<f32>, DsparkError> {
    match file.metadata(key) {
        Some(GgufMetadataValue::F32(v)) => Ok(Some(*v)),
        Some(GgufMetadataValue::F64(v)) => Ok(Some(*v as f32)),
        Some(_) => Err(DsparkError::InvalidConfig(format!(
            "key '{key}' must be a float"
        ))),
        None => Ok(None),
    }
}

fn opt_bool(file: &GgufFile, key: &str) -> Result<Option<bool>, DsparkError> {
    match file.metadata(key) {
        Some(GgufMetadataValue::Bool(v)) => Ok(Some(*v)),
        Some(_) => Err(DsparkError::InvalidConfig(format!(
            "key '{key}' must be a bool"
        ))),
        None => Ok(None),
    }
}

fn opt_usize_array(file: &GgufFile, key: &str) -> Result<Option<Vec<usize>>, DsparkError> {
    let Some(val) = file.metadata(key) else {
        return Ok(None);
    };
    let GgufMetadataValue::Array(arr) = val else {
        return Err(DsparkError::InvalidConfig(format!(
            "key '{key}' must be an integer array"
        )));
    };
    let out: Result<Vec<usize>, DsparkError> = match arr {
        GgufMetadataArray::U8(v) => Ok(v.iter().map(|&x| usize::from(x)).collect()),
        GgufMetadataArray::U16(v) => Ok(v.iter().map(|&x| usize::from(x)).collect()),
        GgufMetadataArray::U32(v) => Ok(v.iter().map(|&x| x as usize).collect()),
        GgufMetadataArray::U64(v) => v
            .iter()
            .map(|&x| {
                usize::try_from(x)
                    .map_err(|_| DsparkError::InvalidConfig(format!("key '{key}' overflows usize")))
            })
            .collect(),
        GgufMetadataArray::I32(v) => v
            .iter()
            .map(|&x| {
                usize::try_from(x).map_err(|_| {
                    DsparkError::InvalidConfig(format!("key '{key}' contains negative entry {x}"))
                })
            })
            .collect(),
        GgufMetadataArray::I64(v) => v
            .iter()
            .map(|&x| {
                usize::try_from(x).map_err(|_| {
                    DsparkError::InvalidConfig(format!("key '{key}' contains negative entry {x}"))
                })
            })
            .collect(),
        _ => Err(DsparkError::InvalidConfig(format!(
            "key '{key}' must be an integer array"
        ))),
    };
    Ok(Some(out?))
}

fn opt_usize_or_uniform_array(
    file: &GgufFile,
    key: &str,
    num_layers: usize,
) -> Result<Option<usize>, DsparkError> {
    match file.metadata(key) {
        None => Ok(None),
        Some(GgufMetadataValue::Array(_)) => {
            let arr = opt_usize_array(file, key)?.unwrap_or_default();
            if arr.len() != num_layers || arr.is_empty() {
                return Err(DsparkError::InvalidConfig(format!(
                    "key '{key}' array len {} != block_count {num_layers}",
                    arr.len()
                )));
            }
            let first = arr[0];
            if arr.iter().any(|&x| x != first) {
                return Err(DsparkError::InvalidConfig(format!(
                    "key '{key}' must be uniform across DSpark layers, got {arr:?}"
                )));
            }
            Ok(Some(first))
        }
        Some(val) => Ok(Some(meta_as_usize(key, val)?)),
    }
}

fn opt_f32_scalar_or_array(
    file: &GgufFile,
    key: &str,
    num_layers: usize,
    default: f32,
) -> Result<Vec<f32>, DsparkError> {
    let Some(val) = file.metadata(key) else {
        return Ok(vec![default; num_layers]);
    };
    match val {
        GgufMetadataValue::F32(v) => Ok(vec![*v; num_layers]),
        GgufMetadataValue::F64(v) => Ok(vec![*v as f32; num_layers]),
        GgufMetadataValue::Array(GgufMetadataArray::F32(v)) => {
            if v.len() != num_layers {
                return Err(DsparkError::InvalidConfig(format!(
                    "key '{key}' array len {} != block_count {num_layers}",
                    v.len()
                )));
            }
            Ok(v.clone())
        }
        GgufMetadataValue::Array(GgufMetadataArray::F64(v)) => {
            if v.len() != num_layers {
                return Err(DsparkError::InvalidConfig(format!(
                    "key '{key}' array len {} != block_count {num_layers}",
                    v.len()
                )));
            }
            Ok(v.iter().map(|&x| x as f32).collect())
        }
        _ => Err(DsparkError::InvalidConfig(format!(
            "key '{key}' must be a float scalar or array"
        ))),
    }
}
