#![forbid(unsafe_code)]

//! Zero-copy safetensors weight loading, affine G64/BF16/F32 validation, and
//! unstacked-to-3D expert stacking for `minicpm5_moe`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::c_void;
use std::fmt;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Mutex;

use metal::io::ShardReadSpan;
use metal::nn::linear_dispatch::{EmbedWeight, LinearWeight, WeightFormat};
use metal::nn::loop_ops::MoeExpertWeights;
use metal::nn::moe::MoeW13Weights;
use metal::nn::moe_pool::MoeSlotPrecision;
use metal::nn::quant_tensor::{
    encode_q4_repack_w4a8_mxu_g64, mxu_q4_bytes, MxuGroupSize, MxuQ4Weight, MXU_OUT_BLOCK,
};
use metal::nn::{Buffer, Device, Encoder, GpuError};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::config::{MiniCpm5Config, MiniCpm5MlpKind, QUANT_GROUP, SUPPORTED_QUANT_GROUPS};
use crate::mmap::MappedShard;

/// Errors returned while loading, validating, or mapping MiniCPM5 weights.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MiniCpm5WeightsError {
    Io {
        path: String,
        reason: String,
    },
    Json {
        path: String,
        reason: String,
    },
    InvalidHeader {
        path: String,
        reason: String,
    },
    MissingTensor(String),
    ShapeMismatch {
        tensor: String,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    DtypeMismatch {
        tensor: String,
        expected: String,
        actual: String,
    },
    UnsupportedQuantization {
        tensor: String,
        detail: String,
    },
    Gpu(String),
}

impl fmt::Display for MiniCpm5WeightsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, reason } => write!(formatter, "cannot read {path}: {reason}"),
            Self::Json { path, reason } => write!(formatter, "invalid JSON in {path}: {reason}"),
            Self::InvalidHeader { path, reason } => {
                write!(formatter, "invalid safetensors header in {path}: {reason}")
            }
            Self::MissingTensor(name) => write!(formatter, "missing required tensor '{name}'"),
            Self::ShapeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                formatter,
                "tensor '{tensor}' shape mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::DtypeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                formatter,
                "tensor '{tensor}' dtype mismatch: expected {expected}, got {actual}"
            ),
            Self::UnsupportedQuantization { tensor, detail } => write!(
                formatter,
                "tensor '{tensor}' has unsupported quantization: {detail}"
            ),
            Self::Gpu(reason) => write!(formatter, "GPU weight upload failed: {reason}"),
        }
    }
}

impl std::error::Error for MiniCpm5WeightsError {}

impl From<GpuError> for MiniCpm5WeightsError {
    fn from(error: GpuError) -> Self {
        Self::Gpu(error.to_string())
    }
}

/// Supported safetensors scalar dtypes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    U32,
    Bf16,
    F32,
    F16,
    I32,
    U8,
}

impl Dtype {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw {
            "U32" => Some(Self::U32),
            "BF16" => Some(Self::Bf16),
            "F32" => Some(Self::F32),
            "F16" => Some(Self::F16),
            "I32" => Some(Self::I32),
            "U8" => Some(Self::U8),
            _ => None,
        }
    }

    pub const fn byte_size(self) -> usize {
        match self {
            Self::U32 | Self::F32 | Self::I32 => 4,
            Self::Bf16 | Self::F16 => 2,
            Self::U8 => 1,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::U32 => "U32",
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::I32 => "I32",
            Self::U8 => "U8",
        }
    }
}

/// Supported affine quantization bit widths (`group_size = 64`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantBits {
    Q4,
    Q5,
    Q6,
    Q8,
}

impl QuantBits {
    pub const fn bits(self) -> u32 {
        match self {
            Self::Q4 => 4,
            Self::Q5 => 5,
            Self::Q6 => 6,
            Self::Q8 => 8,
        }
    }

    pub const fn packed_u32_per_group(self) -> usize {
        match self {
            Self::Q4 => 8,
            Self::Q5 => 10,
            Self::Q6 => 12,
            Self::Q8 => 16,
        }
    }

    pub fn from_packed_u32_per_group(u32s: usize) -> Option<Self> {
        match u32s {
            8 => Some(Self::Q4),
            10 => Some(Self::Q5),
            12 => Some(Self::Q6),
            16 => Some(Self::Q8),
            _ => None,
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
}

/// Metadata for one tensor stored inside a safetensors shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    pub name: String,
    pub shard_index: usize,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub file_offset: u64,
    pub byte_len: usize,
}

/// Descriptor for one 2D linear projection in safetensors.
#[derive(Debug, Clone)]
pub enum Linear2d {
    Affine {
        bits: QuantBits,
        group_size: usize,
        out_features: usize,
        in_features: usize,
        packed: TensorMeta,
        scales: TensorMeta,
        biases: TensorMeta,
    },
    Bf16 {
        out_features: usize,
        in_features: usize,
        weight: TensorMeta,
    },
    F32 {
        out_features: usize,
        in_features: usize,
        weight: TensorMeta,
    },
}

impl Linear2d {
    pub const fn weight_format(&self) -> WeightFormat {
        match self {
            Self::Affine { bits, .. } => bits.weight_format(),
            Self::Bf16 { .. } => WeightFormat::Bf16,
            Self::F32 { .. } => WeightFormat::F32,
        }
    }

    pub fn total_bytes(&self) -> u64 {
        match self {
            Self::Affine {
                packed,
                scales,
                biases,
                ..
            } => (packed.byte_len + scales.byte_len + biases.byte_len) as u64,
            Self::Bf16 { weight, .. } | Self::F32 { weight, .. } => weight.byte_len as u64,
        }
    }

    /// Post-normalization GPU-resident byte size (matching `G64 BF16` affine metadata).
    pub fn gpu_bytes(&self) -> u64 {
        match self {
            Self::Affine {
                out_features,
                in_features,
                packed,
                ..
            } => {
                let g64_sb = (*out_features as u64)
                    .saturating_mul((*in_features / QUANT_GROUP) as u64)
                    .saturating_mul(2);
                (packed.byte_len as u64).saturating_add(g64_sb.saturating_mul(2))
            }
            Self::Bf16 { weight, .. } | Self::F32 { weight, .. } => weight.byte_len as u64,
        }
    }

    pub const fn shape(&self) -> (usize, usize) {
        match self {
            Self::Affine {
                out_features,
                in_features,
                ..
            }
            | Self::Bf16 {
                out_features,
                in_features,
                ..
            }
            | Self::F32 {
                out_features,
                in_features,
                ..
            } => (*out_features, *in_features),
        }
    }
}

/// Descriptor for one 3D expert projection (`[num_experts, out_features, in_features]`).
#[derive(Debug, Clone)]
pub enum ExpertLinear3d {
    StackedAffine {
        bits: QuantBits,
        group_size: usize,
        num_experts: usize,
        out_features: usize,
        in_features: usize,
        packed: TensorMeta,
        scales: TensorMeta,
        biases: TensorMeta,
    },
    StackedBf16 {
        num_experts: usize,
        out_features: usize,
        in_features: usize,
        weight: TensorMeta,
    },
    StackedF32 {
        num_experts: usize,
        out_features: usize,
        in_features: usize,
        weight: TensorMeta,
    },
    UnstackedBf16 {
        num_experts: usize,
        out_features: usize,
        in_features: usize,
        experts: Vec<TensorMeta>,
    },
    UnstackedF32 {
        num_experts: usize,
        out_features: usize,
        in_features: usize,
        experts: Vec<TensorMeta>,
    },
}

impl ExpertLinear3d {
    pub const fn weight_format(&self) -> WeightFormat {
        match self {
            Self::StackedAffine { bits, .. } => bits.weight_format(),
            Self::StackedBf16 { .. } | Self::UnstackedBf16 { .. } => WeightFormat::Bf16,
            Self::StackedF32 { .. } | Self::UnstackedF32 { .. } => WeightFormat::F32,
        }
    }

    pub fn total_bytes(&self) -> u64 {
        match self {
            Self::StackedAffine {
                packed,
                scales,
                biases,
                ..
            } => (packed.byte_len + scales.byte_len + biases.byte_len) as u64,
            Self::StackedBf16 { weight, .. } | Self::StackedF32 { weight, .. } => {
                weight.byte_len as u64
            }
            Self::UnstackedBf16 { experts, .. } | Self::UnstackedF32 { experts, .. } => {
                experts.iter().map(|m| m.byte_len as u64).sum()
            }
        }
    }

    /// Post-normalization GPU-resident byte size across all experts in this projection
    /// (matching [`MoeSlotPrecision::bytes_per_expert`], including `G128 -> G64` and
    /// `F32 -> BF16` affine metadata expansion/casting).
    pub fn gpu_bytes(&self) -> u64 {
        match self {
            Self::StackedAffine {
                num_experts,
                out_features,
                in_features,
                packed,
                ..
            } => {
                let g64_sb = (*num_experts as u64)
                    .saturating_mul(*out_features as u64)
                    .saturating_mul((*in_features / QUANT_GROUP) as u64)
                    .saturating_mul(2);
                (packed.byte_len as u64).saturating_add(g64_sb.saturating_mul(2))
            }
            Self::StackedBf16 { weight, .. } | Self::StackedF32 { weight, .. } => {
                weight.byte_len as u64
            }
            Self::UnstackedBf16 { experts, .. } | Self::UnstackedF32 { experts, .. } => {
                experts.iter().map(|m| m.byte_len as u64).sum()
            }
        }
    }
}

/// On-disk byte span for one routed expert tensor or slice inside a safetensors shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskSpan {
    pub shard_index: usize,
    pub file_offset: u64,
    pub byte_len: usize,
}

impl DiskSpan {
    /// Convert to a [`ShardReadSpan`] targeting `dst_offset` inside a destination GPU buffer.
    pub const fn to_read_span(self, dst_offset: usize) -> ShardReadSpan {
        ShardReadSpan {
            shard_index: self.shard_index,
            file_offset: self.file_offset,
            byte_len: self.byte_len,
            dst_offset,
        }
    }
}

/// Indexed per-expert on-disk spans for one 3D expert projection (`gate`, `up`, or `down`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExpertProjDiskIndex {
    /// Quantized affine projection (`Q4`/`Q5`/`Q6`/`Q8`, native `G64` or `G128` + `BF16`/`F32` meta).
    Affine {
        bits: QuantBits,
        group_size: usize,
        scales_dtype: Dtype,
        biases_dtype: Dtype,
        packed: Vec<DiskSpan>,
        scales: Vec<DiskSpan>,
        biases: Vec<DiskSpan>,
    },
    /// Dense `BF16` projection (stacked or unstacked).
    Bf16 { weight: Vec<DiskSpan> },
    /// Dense `F32` projection (stacked or unstacked).
    F32 { weight: Vec<DiskSpan> },
}

impl ExpertProjDiskIndex {
    /// Whether `scales`/`biases` require lazy CPU `G128 -> G64` / `F32 -> BF16` normalization
    /// on miss instead of direct DMA into GPU `G64 BF16` slot buffers.
    pub const fn needs_cpu_meta_norm(&self) -> bool {
        match self {
            Self::Affine {
                group_size,
                scales_dtype,
                biases_dtype,
                ..
            } => {
                *group_size != QUANT_GROUP
                    || !matches!(scales_dtype, Dtype::Bf16)
                    || !matches!(biases_dtype, Dtype::Bf16)
            }
            Self::Bf16 { .. } | Self::F32 { .. } => false,
        }
    }

    /// Number of routed experts indexed.
    pub fn num_experts(&self) -> usize {
        match self {
            Self::Affine { packed, .. } => packed.len(),
            Self::Bf16 { weight } | Self::F32 { weight } => weight.len(),
        }
    }
}

/// Complete validated on-disk span index for one sparse MoE layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MiniCpm5LayerExpertDiskIndex {
    /// Transformer layer index inside `MiniCpm5Weights::layers`.
    pub model_layer: usize,
    /// Zero-based index inside the streamed `MoeSlotPool` and `caches` vectors.
    pub pool_index: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub precision: MoeSlotPrecision,
    /// Post-normalization GPU slot size for one expert (`precision.bytes_per_expert()`).
    pub bytes_per_expert: usize,
    pub gate: ExpertProjDiskIndex,
    pub up: ExpertProjDiskIndex,
    pub down: ExpertProjDiskIndex,
}

impl MiniCpm5LayerExpertDiskIndex {
    /// Whether any projection in this layer requires CPU metadata normalization on miss.
    pub const fn needs_cpu_meta_norm(&self) -> bool {
        self.gate.needs_cpu_meta_norm()
            || self.up.needs_cpu_meta_norm()
            || self.down.needs_cpu_meta_norm()
    }

    /// Representative shard/file offset used to sort prewarm/load reads sequentially.
    pub fn sort_key(&self, expert_id: usize) -> (usize, u64) {
        let span = match &self.gate {
            ExpertProjDiskIndex::Affine { packed, .. } => packed[expert_id],
            ExpertProjDiskIndex::Bf16 { weight } | ExpertProjDiskIndex::F32 { weight } => {
                weight[expert_id]
            }
        };
        (span.shard_index, span.file_offset)
    }
}

/// Per-layer attention weight descriptors.
#[derive(Debug, Clone)]
pub struct MiniCpm5AttentionWeights {
    pub q_proj: Linear2d,
    pub k_proj: Linear2d,
    pub v_proj: Linear2d,
    pub o_proj: Linear2d,
}

/// Per-layer dense MLP weight descriptors.
#[derive(Debug, Clone)]
pub struct MiniCpm5DenseMlpWeights {
    pub gate_proj: Linear2d,
    pub up_proj: Linear2d,
    pub down_proj: Linear2d,
}

/// Per-layer sparse MoE weight descriptors.
#[derive(Debug, Clone)]
pub struct MiniCpm5MoeWeights {
    pub router_weight: Linear2d,
    pub e_score_correction_bias: TensorMeta,
    pub gate_proj: ExpertLinear3d,
    pub up_proj: ExpertLinear3d,
    pub down_proj: ExpertLinear3d,
    pub shared_experts: Option<MiniCpm5DenseMlpWeights>,
}

/// Per-layer MLP variant.
#[derive(Debug, Clone)]
pub enum MiniCpm5MlpWeights {
    Dense(Box<MiniCpm5DenseMlpWeights>),
    Moe(Box<MiniCpm5MoeWeights>),
}

/// Per-layer weight descriptors.
#[derive(Debug, Clone)]
pub struct MiniCpm5LayerWeights {
    pub input_layernorm: TensorMeta,
    pub post_attention_layernorm: TensorMeta,
    pub self_attn: MiniCpm5AttentionWeights,
    pub mlp: MiniCpm5MlpWeights,
}

/// Validated, memory-mapped MiniCPM5 checkpoint weights.
pub struct MiniCpm5Weights {
    pub config: MiniCpm5Config,
    pub embed_tokens: Linear2d,
    pub final_norm: TensorMeta,
    pub lm_head: Linear2d,
    pub layers: Vec<MiniCpm5LayerWeights>,
    pub non_expert_weight_bytes: u64,
    pub routed_expert_weight_bytes: u64,
    shard_paths: Vec<PathBuf>,
    shard_lens: Vec<u64>,
    shards: Vec<MappedShard>,
    digest: [u8; 32],
}

#[derive(Deserialize)]
struct SafetensorsIndexDoc {
    weight_map: BTreeMap<String, String>,
}

impl MiniCpm5Weights {
    /// Open and validate a `minicpm5_moe` checkpoint directory.
    pub fn open(dir: &Path, config: MiniCpm5Config) -> Result<Self, MiniCpm5WeightsError> {
        let discovered_paths = discover_shard_paths(dir)?;
        let mut shard_paths = Vec::with_capacity(discovered_paths.len());
        let mut shard_lens = Vec::with_capacity(discovered_paths.len());
        let mut shards = Vec::with_capacity(discovered_paths.len());
        let mut tensors: HashMap<String, TensorMeta> = HashMap::new();
        let mut hasher = Sha256::new();

        let cfg_path = dir.join("config.json");
        if let Ok(cfg_bytes) = std::fs::read(&cfg_path) {
            hasher.update(&cfg_bytes);
        }

        for (shard_index, shard_path) in discovered_paths.iter().enumerate() {
            let canonical =
                std::fs::canonicalize(shard_path).map_err(|error| MiniCpm5WeightsError::Io {
                    path: shard_path.display().to_string(),
                    reason: error.to_string(),
                })?;
            let mapped =
                MappedShard::open(&canonical).map_err(|error| MiniCpm5WeightsError::Io {
                    path: canonical.display().to_string(),
                    reason: error.to_string(),
                })?;
            let file_len = mapped.as_slice().len() as u64;
            parse_safetensors_header(
                &canonical,
                shard_index,
                mapped.as_slice(),
                &mut tensors,
                &mut hasher,
            )?;
            shard_paths.push(canonical);
            shard_lens.push(file_len);
            shards.push(mapped);
        }

        let digest_bytes = hasher.finalize();
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&digest_bytes);

        let prefix = if tensors.contains_key("model.embed_tokens.weight") {
            "model."
        } else if tensors.contains_key("language_model.model.embed_tokens.weight") {
            "language_model.model."
        } else {
            return Err(MiniCpm5WeightsError::MissingTensor(
                "model.embed_tokens.weight".into(),
            ));
        };
        let lm_head_prefix = if prefix.starts_with("language_model.") {
            "language_model."
        } else {
            ""
        };

        let embed_tokens = resolve_linear_2d(
            &tensors,
            &format!("{prefix}embed_tokens"),
            config.vocab_size,
            config.hidden_size,
        )?;
        let final_norm = require_1d_norm(
            &tensors,
            &format!("{prefix}norm.weight"),
            config.hidden_size,
        )?;
        let lm_head_base = format!("{lm_head_prefix}lm_head");
        let lm_head = if tensors.contains_key(&format!("{lm_head_base}.weight")) {
            resolve_linear_2d(
                &tensors,
                &lm_head_base,
                config.vocab_size,
                config.hidden_size,
            )?
        } else if config.tie_word_embeddings {
            embed_tokens.clone()
        } else {
            return Err(MiniCpm5WeightsError::MissingTensor(format!(
                "{lm_head_base}.weight"
            )));
        };

        let mut non_expert_weight_bytes = embed_tokens.gpu_bytes() + final_norm.byte_len as u64;
        if !config.tie_word_embeddings || tensors.contains_key(&format!("{lm_head_base}.weight")) {
            non_expert_weight_bytes += lm_head.gpu_bytes();
        }
        let mut routed_expert_weight_bytes = 0u64;

        let q_out = config.q_proj_out_features();
        let kv_out = config.kv_proj_out_features();
        let attn_in = config.num_attention_heads * config.head_dim;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer_idx in 0..config.num_hidden_layers {
            let lp = format!("{prefix}layers.{layer_idx}");
            let input_layernorm = require_1d_norm(
                &tensors,
                &format!("{lp}.input_layernorm.weight"),
                config.hidden_size,
            )?;
            let post_attention_layernorm = require_1d_norm(
                &tensors,
                &format!("{lp}.post_attention_layernorm.weight"),
                config.hidden_size,
            )?;

            let q_proj = resolve_linear_2d(
                &tensors,
                &format!("{lp}.self_attn.q_proj"),
                q_out,
                config.hidden_size,
            )?;
            let k_proj = resolve_linear_2d(
                &tensors,
                &format!("{lp}.self_attn.k_proj"),
                kv_out,
                config.hidden_size,
            )?;
            let v_proj = resolve_linear_2d(
                &tensors,
                &format!("{lp}.self_attn.v_proj"),
                kv_out,
                config.hidden_size,
            )?;
            let o_proj = resolve_linear_2d(
                &tensors,
                &format!("{lp}.self_attn.o_proj"),
                config.hidden_size,
                attn_in,
            )?;

            non_expert_weight_bytes += input_layernorm.byte_len as u64
                + post_attention_layernorm.byte_len as u64
                + q_proj.gpu_bytes()
                + k_proj.gpu_bytes()
                + v_proj.gpu_bytes()
                + o_proj.gpu_bytes();

            let mlp = match config.layer_mlp_kind(layer_idx) {
                MiniCpm5MlpKind::Dense => {
                    let gate_proj = resolve_linear_2d(
                        &tensors,
                        &format!("{lp}.mlp.gate_proj"),
                        config.intermediate_size,
                        config.hidden_size,
                    )?;
                    let up_proj = resolve_linear_2d(
                        &tensors,
                        &format!("{lp}.mlp.up_proj"),
                        config.intermediate_size,
                        config.hidden_size,
                    )?;
                    let down_proj = resolve_linear_2d(
                        &tensors,
                        &format!("{lp}.mlp.down_proj"),
                        config.hidden_size,
                        config.intermediate_size,
                    )?;
                    non_expert_weight_bytes +=
                        gate_proj.gpu_bytes() + up_proj.gpu_bytes() + down_proj.gpu_bytes();
                    MiniCpm5MlpWeights::Dense(Box::new(MiniCpm5DenseMlpWeights {
                        gate_proj,
                        up_proj,
                        down_proj,
                    }))
                }
                MiniCpm5MlpKind::Moe => {
                    let router_weight = resolve_linear_2d(
                        &tensors,
                        &format!("{lp}.mlp.gate"),
                        config.n_routed_experts,
                        config.hidden_size,
                    )?;
                    let e_score_correction_bias = require_1d_norm(
                        &tensors,
                        &format!("{lp}.mlp.gate.e_score_correction_bias"),
                        config.n_routed_experts,
                    )?;
                    let gate_proj = resolve_expert_3d(
                        &tensors,
                        &format!("{lp}.mlp"),
                        "gate_proj",
                        config.n_routed_experts,
                        config.moe_intermediate_size,
                        config.hidden_size,
                    )?;
                    let up_proj = resolve_expert_3d(
                        &tensors,
                        &format!("{lp}.mlp"),
                        "up_proj",
                        config.n_routed_experts,
                        config.moe_intermediate_size,
                        config.hidden_size,
                    )?;
                    let down_proj = resolve_expert_3d(
                        &tensors,
                        &format!("{lp}.mlp"),
                        "down_proj",
                        config.n_routed_experts,
                        config.hidden_size,
                        config.moe_intermediate_size,
                    )?;
                    let shared_experts = if config.n_shared_experts > 0 {
                        let si = config.shared_intermediate_size();
                        let sg = resolve_linear_2d(
                            &tensors,
                            &format!("{lp}.mlp.shared_experts.gate_proj"),
                            si,
                            config.hidden_size,
                        )?;
                        let su = resolve_linear_2d(
                            &tensors,
                            &format!("{lp}.mlp.shared_experts.up_proj"),
                            si,
                            config.hidden_size,
                        )?;
                        let sd = resolve_linear_2d(
                            &tensors,
                            &format!("{lp}.mlp.shared_experts.down_proj"),
                            config.hidden_size,
                            si,
                        )?;
                        non_expert_weight_bytes += sg.gpu_bytes() + su.gpu_bytes() + sd.gpu_bytes();
                        Some(MiniCpm5DenseMlpWeights {
                            gate_proj: sg,
                            up_proj: su,
                            down_proj: sd,
                        })
                    } else {
                        None
                    };

                    non_expert_weight_bytes +=
                        router_weight.gpu_bytes() + e_score_correction_bias.byte_len as u64;
                    routed_expert_weight_bytes +=
                        gate_proj.gpu_bytes() + up_proj.gpu_bytes() + down_proj.gpu_bytes();

                    MiniCpm5MlpWeights::Moe(Box::new(MiniCpm5MoeWeights {
                        router_weight,
                        e_score_correction_bias,
                        gate_proj,
                        up_proj,
                        down_proj,
                        shared_experts,
                    }))
                }
            };

            layers.push(MiniCpm5LayerWeights {
                input_layernorm,
                post_attention_layernorm,
                self_attn: MiniCpm5AttentionWeights {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                },
                mlp,
            });
        }

        Ok(Self {
            config,
            embed_tokens,
            final_norm,
            lm_head,
            layers,
            non_expert_weight_bytes,
            routed_expert_weight_bytes,
            shard_paths,
            shard_lens,
            shards,
            digest,
        })
    }

    /// Canonicalized safetensors shard file paths in shard-index order.
    pub fn shard_paths(&self) -> &[PathBuf] {
        &self.shard_paths
    }

    /// Canonicalized safetensors shard file lengths in bytes.
    pub fn shard_lens(&self) -> &[u64] {
        &self.shard_lens
    }

    /// Build a validated per-expert on-disk span index across all sparse MoE layers
    /// covering all five [`ExpertLinear3d`] variants (`StackedAffine`, `StackedBf16`,
    /// `StackedF32`, `UnstackedBf16`, `UnstackedF32`) without reading any expert
    /// payload bytes.
    ///
    /// Every span is validated with `checked_add` against canonicalized shard file
    /// lengths and checked against [`MoeSlotPrecision::bytes_per_expert()`].
    pub fn build_expert_disk_index(
        &self,
    ) -> Result<Vec<MiniCpm5LayerExpertDiskIndex>, MiniCpm5WeightsError> {
        self.build_expert_disk_index_with_lens(&self.shard_lens)
    }

    /// Like [`Self::build_expert_disk_index`], validating spans against explicit
    /// `shard_lens` (useful for deterministic truncation fault tests).
    pub(crate) fn build_expert_disk_index_with_lens(
        &self,
        shard_lens: &[u64],
    ) -> Result<Vec<MiniCpm5LayerExpertDiskIndex>, MiniCpm5WeightsError> {
        let mut out = Vec::new();
        for (model_layer, layer) in self.layers.iter().enumerate() {
            let MiniCpm5MlpWeights::Moe(ref moe) = layer.mlp else {
                continue;
            };
            let pool_index = out.len();
            let hidden_size = self.config.hidden_size;
            let intermediate_size = self.config.moe_intermediate_size;
            let num_experts = self.config.n_routed_experts;
            let top_k = self.config.num_experts_per_tok;

            let gate = build_proj_disk_index(
                &moe.gate_proj,
                num_experts,
                intermediate_size,
                hidden_size,
                shard_lens,
                &format!("layers.{model_layer}.mlp.gate_proj"),
            )?;
            let up = build_proj_disk_index(
                &moe.up_proj,
                num_experts,
                intermediate_size,
                hidden_size,
                shard_lens,
                &format!("layers.{model_layer}.mlp.up_proj"),
            )?;
            let down = build_proj_disk_index(
                &moe.down_proj,
                num_experts,
                hidden_size,
                intermediate_size,
                shard_lens,
                &format!("layers.{model_layer}.mlp.down_proj"),
            )?;

            let precision = match (&gate, &up, &down) {
                (
                    ExpertProjDiskIndex::Affine { bits: gb, .. },
                    ExpertProjDiskIndex::Affine { bits: ub, .. },
                    ExpertProjDiskIndex::Affine { bits: db, .. },
                ) if gb == ub && ub == db => MoeSlotPrecision::from_affine_geometry(
                    gb.bits(),
                    hidden_size,
                    intermediate_size,
                )?,
                (
                    ExpertProjDiskIndex::Bf16 { .. },
                    ExpertProjDiskIndex::Bf16 { .. },
                    ExpertProjDiskIndex::Bf16 { .. },
                ) => MoeSlotPrecision::from_bf16_geometry(hidden_size, intermediate_size)?,
                (
                    ExpertProjDiskIndex::F32 { .. },
                    ExpertProjDiskIndex::F32 { .. },
                    ExpertProjDiskIndex::F32 { .. },
                ) => MoeSlotPrecision::from_f32_geometry(hidden_size, intermediate_size)?,
                _ => {
                    return Err(MiniCpm5WeightsError::UnsupportedQuantization {
                        tensor: format!("layers.{model_layer}.mlp.{{gate_proj,up_proj,down_proj}}"),
                        detail:
                            "gate_proj, up_proj, and down_proj must share the same precision format for streaming"
                                .into(),
                    });
                }
            };
            let bytes_per_expert = precision.bytes_per_expert()?;
            let expected_layer_gpu_bytes = (num_experts as u64)
                .checked_mul(bytes_per_expert as u64)
                .ok_or_else(|| MiniCpm5WeightsError::InvalidHeader {
                    path: format!("layers.{model_layer}"),
                    reason: "layer GPU expert bytes overflow u64".into(),
                })?;
            let actual_layer_gpu_bytes =
                moe.gate_proj.gpu_bytes() + moe.up_proj.gpu_bytes() + moe.down_proj.gpu_bytes();
            if actual_layer_gpu_bytes != expected_layer_gpu_bytes {
                return Err(MiniCpm5WeightsError::InvalidHeader {
                    path: format!("layers.{model_layer}"),
                    reason: format!(
                        "post-normalization layer GPU bytes {actual_layer_gpu_bytes} disagree with MoeSlotPrecision total {expected_layer_gpu_bytes}"
                    ),
                });
            }

            out.push(MiniCpm5LayerExpertDiskIndex {
                model_layer,
                pool_index,
                num_experts,
                top_k,
                hidden_size,
                intermediate_size,
                precision,
                bytes_per_expert,
                gate,
                up,
                down,
            });
        }
        Ok(out)
    }

    /// Total GPU-resident weight bytes (non-expert trunk + routed experts).
    pub const fn total_weight_bytes(&self) -> u64 {
        self.non_expert_weight_bytes + self.routed_expert_weight_bytes
    }

    /// Fast deterministic SHA-256 digest over `config.json` and safetensors headers.
    pub const fn header_digest(&self) -> [u8; 32] {
        self.digest
    }

    /// Return the raw byte slice of a validated tensor inside its mapped shard.
    pub fn tensor_bytes(&self, meta: &TensorMeta) -> &[u8] {
        let start = meta.file_offset as usize;
        let end = start + meta.byte_len;
        &self.shards[meta.shard_index].as_slice()[start..end]
    }

    /// Read a `BF16` or `F32` tensor into `Vec<f32>`.
    pub fn read_f32(&self, meta: &TensorMeta) -> Result<Vec<f32>, MiniCpm5WeightsError> {
        let bytes = self.tensor_bytes(meta);
        match meta.dtype {
            Dtype::F32 => {
                let mut out = Vec::with_capacity(bytes.len() / 4);
                for &chunk in bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(chunk));
                }
                Ok(out)
            }
            Dtype::Bf16 => {
                let mut out = Vec::with_capacity(bytes.len() / 2);
                for &chunk in bytes.as_chunks::<2>().0 {
                    out.push(bf16_to_f32(u16::from_le_bytes(chunk)));
                }
                Ok(out)
            }
            other => Err(MiniCpm5WeightsError::DtypeMismatch {
                tensor: meta.name.clone(),
                expected: "BF16 or F32".into(),
                actual: other.as_str().into(),
            }),
        }
    }

    /// Dequantize any 2D linear weight descriptor into row-major `[out_features, in_features]` f32
    /// using its native checkpoint `group_size` and scale/bias dtype (`BF16` or exact `F32`).
    pub fn dequantize_linear_f32(
        &self,
        linear: &Linear2d,
    ) -> Result<Vec<f32>, MiniCpm5WeightsError> {
        match linear {
            Linear2d::Bf16 { weight, .. } | Linear2d::F32 { weight, .. } => self.read_f32(weight),
            Linear2d::Affine {
                bits,
                group_size,
                out_features,
                in_features,
                packed,
                scales,
                biases,
            } => {
                let packed_bytes = self.tensor_bytes(packed);
                let scales_bytes = self.tensor_bytes(scales);
                let biases_bytes = self.tensor_bytes(biases);
                Ok(dequantize_affine_matrix_with_meta(
                    *bits,
                    *group_size,
                    *out_features,
                    *in_features,
                    packed_bytes,
                    scales_bytes,
                    scales.dtype,
                    biases_bytes,
                    biases.dtype,
                ))
            }
        }
    }

    /// Dequantize any 3D expert projection into `[num_experts, out_features, in_features]` f32
    /// using its native checkpoint `group_size` and scale/bias dtype (`BF16` or exact `F32`).
    pub fn dequantize_expert_3d_f32(
        &self,
        expert: &ExpertLinear3d,
    ) -> Result<Vec<f32>, MiniCpm5WeightsError> {
        match expert {
            ExpertLinear3d::StackedBf16 { weight, .. }
            | ExpertLinear3d::StackedF32 { weight, .. } => self.read_f32(weight),
            ExpertLinear3d::StackedAffine {
                bits,
                group_size,
                num_experts,
                out_features,
                in_features,
                packed,
                scales,
                biases,
            } => {
                let packed_bytes = self.tensor_bytes(packed);
                let scales_bytes = self.tensor_bytes(scales);
                let biases_bytes = self.tensor_bytes(biases);
                Ok(dequantize_affine_matrix_with_meta(
                    *bits,
                    *group_size,
                    *num_experts * *out_features,
                    *in_features,
                    packed_bytes,
                    scales_bytes,
                    scales.dtype,
                    biases_bytes,
                    biases.dtype,
                ))
            }
            ExpertLinear3d::UnstackedBf16 {
                num_experts,
                out_features,
                in_features,
                experts,
            }
            | ExpertLinear3d::UnstackedF32 {
                num_experts,
                out_features,
                in_features,
                experts,
            } => {
                let mut out = Vec::with_capacity(*num_experts * *out_features * *in_features);
                for meta in experts {
                    out.extend(self.read_f32(meta)?);
                }
                Ok(out)
            }
        }
    }

    /// Collect all distinct linear weight formats used in this checkpoint.
    pub fn used_weight_formats(&self) -> Vec<WeightFormat> {
        let mut set = BTreeSet::new();
        let insert = |set: &mut BTreeSet<u8>, fmt: WeightFormat| {
            let tag = match fmt {
                WeightFormat::Q4G64 => 0,
                WeightFormat::Q5G64 => 1,
                WeightFormat::Q6G64 => 2,
                WeightFormat::Q8G64 => 3,
                WeightFormat::Bf16 => 4,
                WeightFormat::F32 => 5,
                WeightFormat::Fp8E4M3 => 6,
                WeightFormat::Fwht32Q4G64 => 7,
                WeightFormat::Mxfp4 => 8,
            };
            set.insert(tag);
        };
        insert(&mut set, self.embed_tokens.weight_format());
        insert(&mut set, self.lm_head.weight_format());
        for layer in &self.layers {
            insert(&mut set, layer.self_attn.q_proj.weight_format());
            insert(&mut set, layer.self_attn.k_proj.weight_format());
            insert(&mut set, layer.self_attn.v_proj.weight_format());
            insert(&mut set, layer.self_attn.o_proj.weight_format());
            match &layer.mlp {
                MiniCpm5MlpWeights::Dense(d) => {
                    insert(&mut set, d.gate_proj.weight_format());
                    insert(&mut set, d.up_proj.weight_format());
                    insert(&mut set, d.down_proj.weight_format());
                }
                MiniCpm5MlpWeights::Moe(m) => {
                    insert(&mut set, m.router_weight.weight_format());
                    insert(&mut set, m.gate_proj.weight_format());
                    insert(&mut set, m.up_proj.weight_format());
                    insert(&mut set, m.down_proj.weight_format());
                    if let Some(s) = &m.shared_experts {
                        insert(&mut set, s.gate_proj.weight_format());
                        insert(&mut set, s.up_proj.weight_format());
                        insert(&mut set, s.down_proj.weight_format());
                    }
                }
            }
        }
        set.into_iter()
            .map(|tag| match tag {
                0 => WeightFormat::Q4G64,
                1 => WeightFormat::Q5G64,
                2 => WeightFormat::Q6G64,
                3 => WeightFormat::Q8G64,
                4 => WeightFormat::Bf16,
                5 => WeightFormat::F32,
                6 => WeightFormat::Fp8E4M3,
                7 => WeightFormat::Fwht32Q4G64,
                8 => WeightFormat::Mxfp4,
                other => unreachable!("unexpected internal WeightFormat tag {other}"),
            })
            .collect()
    }

    /// Map all checkpoint weights onto `device` via zero-copy `mmap` views.
    ///
    /// Unstacked BF16/F32 expert weights (`experts.{0..E-1}.*`) are stacked
    /// into contiguous 3D buffers on GPU during upload.
    pub fn upload_to_gpu(
        &self,
        device: &Device,
    ) -> Result<MappedMiniCpm5Weights, MiniCpm5WeightsError> {
        self.upload_to_gpu_inner(device, true)
    }

    /// Map non-expert trunk weights onto `device` without creating GPU buffers
    /// or `mmap` views for routed MoE experts (`0` cold expert reads at open).
    pub(crate) fn upload_trunk_to_gpu(
        &self,
        device: &Device,
    ) -> Result<MappedMiniCpm5Weights, MiniCpm5WeightsError> {
        self.upload_to_gpu_inner(device, false)
    }

    fn upload_to_gpu_inner(
        &self,
        device: &Device,
        include_routed_experts: bool,
    ) -> Result<MappedMiniCpm5Weights, MiniCpm5WeightsError> {
        let shard_buffers: Vec<Option<Buffer>> = self
            .shards
            .iter()
            .map(|shard| {
                let aligned_len = shard.aligned_mapping_len();
                if aligned_len == 0 {
                    return None;
                }
                let mapping = shard.mapping_clone();
                let ptr = NonNull::new(mapping.as_ptr() as *mut c_void)?;
                let slot = Mutex::new(Some(mapping));
                device
                    .buffer_zero_copy_readonly(ptr, aligned_len, move |_, _| {
                        if let Ok(mut guard) = slot.lock() {
                            *guard = None;
                        }
                    })
                    .ok()
            })
            .collect();

        let ctx = UploadCtx {
            device,
            weights: self,
            shards: &shard_buffers,
        };

        let embed_tokens = ctx.upload_linear(&self.embed_tokens)?;
        let final_norm = ctx.upload_f32(&self.final_norm)?;
        let lm_head = ctx.upload_linear(&self.lm_head)?;

        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let input_layernorm = ctx.upload_f32(&layer.input_layernorm)?;
            let post_attention_layernorm = ctx.upload_f32(&layer.post_attention_layernorm)?;
            let self_attn = MappedAttentionWeights {
                q_proj: ctx.upload_linear(&layer.self_attn.q_proj)?,
                k_proj: ctx.upload_linear(&layer.self_attn.k_proj)?,
                v_proj: ctx.upload_linear(&layer.self_attn.v_proj)?,
                o_proj: ctx.upload_linear(&layer.self_attn.o_proj)?,
                qkv_mxu: None,
                o_proj_mxu: None,
            };
            let mlp = match &layer.mlp {
                MiniCpm5MlpWeights::Dense(d) => {
                    MappedMlpWeights::Dense(Box::new(MappedDenseMlpWeights {
                        gate_proj: ctx.upload_linear(&d.gate_proj)?,
                        up_proj: ctx.upload_linear(&d.up_proj)?,
                        down_proj: ctx.upload_linear(&d.down_proj)?,
                        gate_up_mxu: None,
                        down_mxu: None,
                    }))
                }
                MiniCpm5MlpWeights::Moe(m) => {
                    let shared_experts = match &m.shared_experts {
                        Some(s) => Some(MappedDenseMlpWeights {
                            gate_proj: ctx.upload_linear(&s.gate_proj)?,
                            up_proj: ctx.upload_linear(&s.up_proj)?,
                            down_proj: ctx.upload_linear(&s.down_proj)?,
                            gate_up_mxu: None,
                            down_mxu: None,
                        }),
                        None => None,
                    };
                    let (gate_proj, up_proj, down_proj) = if include_routed_experts {
                        (
                            ctx.upload_expert_3d(&m.gate_proj)?,
                            ctx.upload_expert_3d(&m.up_proj)?,
                            ctx.upload_expert_3d(&m.down_proj)?,
                        )
                    } else {
                        let placeholder = |e: &ExpertLinear3d| -> Result<GpuExpertLinear3d, MiniCpm5WeightsError> {
                            let buf = device.buffer_untracked(16)?;
                            match e {
                                ExpertLinear3d::StackedAffine { bits, .. } => Ok(GpuExpertLinear3d::Affine {
                                    bits: *bits,
                                    packed: buf.clone(),
                                    scales: buf.clone(),
                                    biases: buf,
                                }),
                                ExpertLinear3d::StackedBf16 { .. }
                                | ExpertLinear3d::UnstackedBf16 { .. } => {
                                    Ok(GpuExpertLinear3d::Bf16 { weight: buf })
                                }
                                ExpertLinear3d::StackedF32 { .. }
                                | ExpertLinear3d::UnstackedF32 { .. } => {
                                    Ok(GpuExpertLinear3d::F32 { weight: buf })
                                }
                            }
                        };
                        (
                            placeholder(&m.gate_proj)?,
                            placeholder(&m.up_proj)?,
                            placeholder(&m.down_proj)?,
                        )
                    };
                    MappedMlpWeights::Moe(Box::new(MappedMoeWeights {
                        router_weight: ctx.upload_linear(&m.router_weight)?,
                        e_score_correction_bias: ctx.upload_f32(&m.e_score_correction_bias)?,
                        gate_proj,
                        up_proj,
                        down_proj,
                        routed_experts_placeholder: !include_routed_experts,
                        shared_experts,
                    }))
                }
            };
            layers.push(MappedLayerWeights {
                input_layernorm,
                post_attention_layernorm,
                self_attn,
                mlp,
            });
        }

        let mut mapped = MappedMiniCpm5Weights {
            embed_tokens,
            final_norm,
            lm_head,
            layers,
        };
        if device.supports_w4a8_mxu() {
            repack_non_expert_q4_to_mxu(device, &mut mapped)?;
        }
        Ok(mapped)
    }
}

fn as_q4g64_slices(linear: &GpuLinear2d) -> Option<(usize, usize, &Buffer, &Buffer, &Buffer)> {
    match linear {
        GpuLinear2d::Affine {
            bits: QuantBits::Q4,
            out_features,
            in_features,
            packed,
            scales,
            biases,
        } if in_features.is_multiple_of(QUANT_GROUP) && *out_features > 0 => {
            Some((*out_features, *in_features, packed, scales, biases))
        }
        _ => None,
    }
}

fn encode_repack_slices(
    device: &Device,
    encoder: &Encoder<'_>,
    in_features: usize,
    slices: &[(usize, &Buffer, &Buffer, &Buffer)],
) -> Result<MxuQ4Weight, GpuError> {
    let mut total_out = 0usize;
    for &(out_f, _, _, _) in slices {
        total_out += out_f;
    }
    let (packed_bytes, meta_bytes) = mxu_q4_bytes(total_out, in_features, MxuGroupSize::G64)?;
    let dst_packed = device.buffer(packed_bytes)?;
    let dst_meta = device.buffer(meta_bytes)?;
    let mut blk_off = 0usize;
    for &(out_f, sp, ss, sb) in slices {
        encode_q4_repack_w4a8_mxu_g64(
            encoder,
            out_f,
            in_features,
            blk_off,
            sp,
            ss,
            sb,
            &dst_packed,
            &dst_meta,
        )?;
        blk_off += out_f / MXU_OUT_BLOCK;
    }
    Ok(MxuQ4Weight {
        packed: dst_packed,
        meta: dst_meta,
        out_features: total_out,
        in_features,
        group_size: MxuGroupSize::G64,
        zero_point: false,
    })
}

fn repack_dense_mlp_to_mxu(
    device: &Device,
    encoder: &Encoder<'_>,
    mlp: &mut MappedDenseMlpWeights,
) -> Result<(), GpuError> {
    if let (Some((go, gi, gp, gs, gb)), Some((uo, ui, up, us, ub))) = (
        as_q4g64_slices(&mlp.gate_proj),
        as_q4g64_slices(&mlp.up_proj),
    ) {
        if gi == ui && go == uo && go.is_multiple_of(MXU_OUT_BLOCK) {
            mlp.gate_up_mxu = Some(encode_repack_slices(
                device,
                encoder,
                gi,
                &[(go, gp, gs, gb), (uo, up, us, ub)],
            )?);
        }
    }
    if let Some((do_f, di, dp, ds, db)) = as_q4g64_slices(&mlp.down_proj) {
        mlp.down_mxu = Some(encode_repack_slices(
            device,
            encoder,
            di,
            &[(do_f, dp, ds, db)],
        )?);
    }
    Ok(())
}

/// Load-time GPU repacking of all non-routed Q4G64 projections into Apple10
/// 512-byte MXU tiles (including fused `QKV` and `gate_up`) in one command buffer.
fn repack_non_expert_q4_to_mxu(
    device: &Device,
    mapped: &mut MappedMiniCpm5Weights,
) -> Result<(), MiniCpm5WeightsError> {
    let encoder = device.encode()?;
    let encode_res: Result<(), GpuError> = (|| {
        for layer in &mut mapped.layers {
            let attn = &mut layer.self_attn;
            if let (
                Some((qo, qi, qp, qs, qb)),
                Some((ko, ki, kp, ks, kb)),
                Some((vo, vi, vp, vs, vb)),
            ) = (
                as_q4g64_slices(&attn.q_proj),
                as_q4g64_slices(&attn.k_proj),
                as_q4g64_slices(&attn.v_proj),
            ) {
                if qi == ki
                    && qi == vi
                    && qo.is_multiple_of(MXU_OUT_BLOCK)
                    && ko.is_multiple_of(MXU_OUT_BLOCK)
                {
                    attn.qkv_mxu = Some(encode_repack_slices(
                        device,
                        &encoder,
                        qi,
                        &[(qo, qp, qs, qb), (ko, kp, ks, kb), (vo, vp, vs, vb)],
                    )?);
                }
            }
            if let Some((oo, oi, op, os, ob)) = as_q4g64_slices(&attn.o_proj) {
                attn.o_proj_mxu = Some(encode_repack_slices(
                    device,
                    &encoder,
                    oi,
                    &[(oo, op, os, ob)],
                )?);
            }
            match &mut layer.mlp {
                MappedMlpWeights::Dense(d) => repack_dense_mlp_to_mxu(device, &encoder, d)?,
                MappedMlpWeights::Moe(m) => {
                    if let Some(ref mut shared) = m.shared_experts {
                        repack_dense_mlp_to_mxu(device, &encoder, shared)?;
                    }
                }
            }
        }
        Ok(())
    })();
    match encode_res {
        Ok(()) => encoder.finish()?,
        Err(err) => {
            let _ = encoder.finish();
            return Err(err.into());
        }
    }
    Ok(())
}

struct UploadCtx<'a> {
    device: &'a Device,
    weights: &'a MiniCpm5Weights,
    shards: &'a [Option<Buffer>],
}

impl UploadCtx<'_> {
    fn upload_raw(
        &self,
        meta: &TensorMeta,
        alignment: usize,
    ) -> Result<Buffer, MiniCpm5WeightsError> {
        if meta.byte_len > 0 {
            if let Ok(offset) = usize::try_from(meta.file_offset) {
                if alignment == 0 || offset.is_multiple_of(alignment) {
                    if let Some(Some(shard_buf)) = self.shards.get(meta.shard_index) {
                        if let Ok(view) = self.device.buffer_view(shard_buf, offset, meta.byte_len)
                        {
                            return Ok(view);
                        }
                    }
                }
            }
        }
        Ok(self
            .device
            .buffer_from_bytes(self.weights.tensor_bytes(meta))?)
    }

    fn upload_f32(&self, meta: &TensorMeta) -> Result<Buffer, MiniCpm5WeightsError> {
        if meta.dtype == Dtype::F32 {
            return self.upload_raw(meta, 16);
        }
        let vals = self.weights.read_f32(meta)?;
        Ok(self.device.buffer_from_bytes(&f32_slice_to_bytes(&vals))?)
    }

    /// Upload an affine `scales` or `biases` tensor in native `G64 BF16` layout.
    ///
    /// - `group_size == 64 && dtype == BF16`: zero-copy `mmap` view (0 bytes allocated).
    /// - `group_size == 128` or `dtype == F32`: broadcasts each group `group_size / 64`
    ///   times along the K-group axis and casts `F32 -> BF16` so Genie's existing
    ///   `Q4G64`/`Q5G64`/`Q6G64`/`Q8G64` + `W4A8` + Grouped MoE Metal kernels run
    ///   directly on the byte-identical zero-copy packed `U32` weights.
    fn upload_affine_meta(
        &self,
        meta: &TensorMeta,
        group_size: usize,
        alignment: usize,
    ) -> Result<Buffer, MiniCpm5WeightsError> {
        if group_size == QUANT_GROUP && meta.dtype == Dtype::Bf16 {
            return self.upload_raw(meta, alignment);
        }
        let expanded =
            expand_affine_meta_to_g64_bf16(self.weights.tensor_bytes(meta), meta.dtype, group_size);
        Ok(self.device.buffer_from_bytes(&expanded)?)
    }

    fn upload_linear(&self, linear: &Linear2d) -> Result<GpuLinear2d, MiniCpm5WeightsError> {
        match linear {
            Linear2d::Affine {
                bits,
                group_size,
                out_features,
                in_features,
                packed,
                scales,
                biases,
            } => Ok(GpuLinear2d::Affine {
                bits: *bits,
                out_features: *out_features,
                in_features: *in_features,
                packed: self.upload_raw(packed, 16)?,
                scales: self.upload_affine_meta(scales, *group_size, 4)?,
                biases: self.upload_affine_meta(biases, *group_size, 4)?,
            }),
            Linear2d::Bf16 {
                out_features,
                in_features,
                weight,
            } => Ok(GpuLinear2d::Bf16 {
                out_features: *out_features,
                in_features: *in_features,
                weight: self.upload_raw(weight, 16)?,
            }),
            Linear2d::F32 {
                out_features,
                in_features,
                weight,
            } => Ok(GpuLinear2d::F32 {
                out_features: *out_features,
                in_features: *in_features,
                weight: self.upload_raw(weight, 16)?,
            }),
        }
    }

    fn upload_expert_3d(
        &self,
        expert: &ExpertLinear3d,
    ) -> Result<GpuExpertLinear3d, MiniCpm5WeightsError> {
        match expert {
            ExpertLinear3d::StackedAffine {
                bits,
                group_size,
                packed,
                scales,
                biases,
                ..
            } => Ok(GpuExpertLinear3d::Affine {
                bits: *bits,
                // Byte-addressed split MoE kernels handle arbitrary shard offsets cleanly.
                packed: self.upload_raw(packed, 0)?,
                scales: self.upload_affine_meta(scales, *group_size, 0)?,
                biases: self.upload_affine_meta(biases, *group_size, 0)?,
            }),
            ExpertLinear3d::StackedBf16 { weight, .. } => Ok(GpuExpertLinear3d::Bf16 {
                weight: self.upload_raw(weight, 0)?,
            }),
            ExpertLinear3d::StackedF32 { weight, .. } => Ok(GpuExpertLinear3d::F32 {
                weight: self.upload_raw(weight, 0)?,
            }),
            ExpertLinear3d::UnstackedBf16 { experts, .. } => {
                let total: usize = experts.iter().map(|m| m.byte_len).sum();
                let mut stacked = Vec::with_capacity(total);
                for meta in experts {
                    stacked.extend_from_slice(self.weights.tensor_bytes(meta));
                }
                Ok(GpuExpertLinear3d::Bf16 {
                    weight: self.device.buffer_from_bytes(&stacked)?,
                })
            }
            ExpertLinear3d::UnstackedF32 { experts, .. } => {
                let total: usize = experts.iter().map(|m| m.byte_len).sum();
                let mut stacked = Vec::with_capacity(total);
                for meta in experts {
                    stacked.extend_from_slice(self.weights.tensor_bytes(meta));
                }
                Ok(GpuExpertLinear3d::F32 {
                    weight: self.device.buffer_from_bytes(&stacked)?,
                })
            }
        }
    }
}

/// GPU-resident 2D linear weight buffers.
pub enum GpuLinear2d {
    Affine {
        bits: QuantBits,
        out_features: usize,
        in_features: usize,
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
    },
    Bf16 {
        out_features: usize,
        in_features: usize,
        weight: Buffer,
    },
    F32 {
        out_features: usize,
        in_features: usize,
        weight: Buffer,
    },
}

impl GpuLinear2d {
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

    pub const fn shape(&self) -> (usize, usize) {
        match self {
            Self::Affine {
                out_features,
                in_features,
                ..
            }
            | Self::Bf16 {
                out_features,
                in_features,
                ..
            }
            | Self::F32 {
                out_features,
                in_features,
                ..
            } => (*out_features, *in_features),
        }
    }
}

/// GPU-resident 3D stacked expert projection buffers.
pub enum GpuExpertLinear3d {
    Affine {
        bits: QuantBits,
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
    },
    Bf16 {
        weight: Buffer,
    },
    F32 {
        weight: Buffer,
    },
}

impl GpuExpertLinear3d {
    pub fn as_moe_w2(&self) -> MoeExpertWeights<'_> {
        match self {
            Self::Affine {
                bits,
                packed,
                scales,
                biases,
            } => MoeExpertWeights::Affine {
                bits: bits.bits(),
                packed,
                scales,
                biases,
            },
            Self::Bf16 { weight } => MoeExpertWeights::Bf16 { weight },
            Self::F32 { weight } => MoeExpertWeights::F32 { weight },
        }
    }
}

/// GPU-resident attention weights for one layer.
pub struct MappedAttentionWeights {
    pub q_proj: GpuLinear2d,
    pub k_proj: GpuLinear2d,
    pub v_proj: GpuLinear2d,
    pub o_proj: GpuLinear2d,
    /// Optional Apple10 MXU-repacked fused `[q_proj; k_proj; v_proj]` (`Q4G64`).
    pub qkv_mxu: Option<MxuQ4Weight>,
    /// Optional Apple10 MXU-repacked `o_proj` (`Q4G64`).
    pub o_proj_mxu: Option<MxuQ4Weight>,
}

/// GPU-resident dense MLP weights (Layer 0 or shared expert).
pub struct MappedDenseMlpWeights {
    pub gate_proj: GpuLinear2d,
    pub up_proj: GpuLinear2d,
    pub down_proj: GpuLinear2d,
    /// Optional Apple10 MXU-repacked fused `[gate_proj; up_proj]` (`Q4G64`).
    pub gate_up_mxu: Option<MxuQ4Weight>,
    /// Optional Apple10 MXU-repacked `down_proj` (`Q4G64`).
    pub down_mxu: Option<MxuQ4Weight>,
}

/// GPU-resident sparse MoE weights for one layer.
pub struct MappedMoeWeights {
    pub router_weight: GpuLinear2d,
    pub e_score_correction_bias: Buffer,
    pub gate_proj: GpuExpertLinear3d,
    pub up_proj: GpuExpertLinear3d,
    pub down_proj: GpuExpertLinear3d,
    /// `true` when routed experts are streamed from disk and `gate_proj`/`up_proj`/`down_proj`
    /// hold 16-byte placeholder buffers that must never be dispatched directly.
    pub routed_experts_placeholder: bool,
    pub shared_experts: Option<MappedDenseMlpWeights>,
}

impl MappedMoeWeights {
    /// Bind split `gate_proj` and `up_proj` as [`MoeW13Weights`].
    pub fn split_w13(&self) -> Result<MoeW13Weights<'_>, MiniCpm5WeightsError> {
        if self.routed_experts_placeholder {
            return Err(MiniCpm5WeightsError::MissingTensor(
                "switch_mlp.{gate_proj,up_proj} (streamed placeholder)".into(),
            ));
        }
        match (&self.gate_proj, &self.up_proj) {
            (
                GpuExpertLinear3d::Affine {
                    bits: gb,
                    packed: gp,
                    scales: gs,
                    biases: gbi,
                },
                GpuExpertLinear3d::Affine {
                    bits: ub,
                    packed: up,
                    scales: us,
                    biases: ubi,
                },
            ) if gb == ub => Ok(MoeW13Weights::SplitAffine {
                bits: gb.bits(),
                gate_packed: gp,
                gate_scales: gs,
                gate_biases: gbi,
                up_packed: up,
                up_scales: us,
                up_biases: ubi,
            }),
            (GpuExpertLinear3d::Bf16 { weight: gate }, GpuExpertLinear3d::Bf16 { weight: up }) => {
                Ok(MoeW13Weights::SplitBf16 { gate, up })
            }
            (GpuExpertLinear3d::F32 { weight: gate }, GpuExpertLinear3d::F32 { weight: up }) => {
                Ok(MoeW13Weights::SplitF32 { gate, up })
            }
            _ => Err(MiniCpm5WeightsError::UnsupportedQuantization {
                tensor: "switch_mlp.{gate_proj,up_proj}".into(),
                detail: "gate_proj and up_proj must share the same precision format".into(),
            }),
        }
    }
}

/// GPU-resident layer MLP weights.
pub enum MappedMlpWeights {
    Dense(Box<MappedDenseMlpWeights>),
    Moe(Box<MappedMoeWeights>),
}

/// GPU-resident weights for one transformer layer.
pub struct MappedLayerWeights {
    pub input_layernorm: Buffer,
    pub post_attention_layernorm: Buffer,
    pub self_attn: MappedAttentionWeights,
    pub mlp: MappedMlpWeights,
}

/// Full GPU-resident MiniCPM5 weight set.
pub struct MappedMiniCpm5Weights {
    pub embed_tokens: GpuLinear2d,
    pub final_norm: Buffer,
    pub lm_head: GpuLinear2d,
    pub layers: Vec<MappedLayerWeights>,
}

fn validate_disk_span(
    meta_name: &str,
    shard_index: usize,
    file_offset: u64,
    byte_len: usize,
    shard_lens: &[u64],
) -> Result<DiskSpan, MiniCpm5WeightsError> {
    let Some(&file_len) = shard_lens.get(shard_index) else {
        return Err(MiniCpm5WeightsError::InvalidHeader {
            path: meta_name.to_string(),
            reason: format!(
                "shard index {shard_index} out of bounds for {} shard(s)",
                shard_lens.len()
            ),
        });
    };
    let byte_len_u64 =
        u64::try_from(byte_len).map_err(|_| MiniCpm5WeightsError::InvalidHeader {
            path: meta_name.to_string(),
            reason: "span byte_len overflows u64".into(),
        })?;
    let file_end = file_offset.checked_add(byte_len_u64).ok_or_else(|| {
        MiniCpm5WeightsError::InvalidHeader {
            path: meta_name.to_string(),
            reason: format!("span offset {file_offset} + len {byte_len} overflows u64"),
        }
    })?;
    if file_end > file_len {
        return Err(MiniCpm5WeightsError::InvalidHeader {
            path: meta_name.to_string(),
            reason: format!(
                "span [{file_offset}..{file_end}) exceeds shard {shard_index} length {file_len}"
            ),
        });
    }
    Ok(DiskSpan {
        shard_index,
        file_offset,
        byte_len,
    })
}

fn build_stacked_spans(
    meta: &TensorMeta,
    num_experts: usize,
    stride: usize,
    shard_lens: &[u64],
) -> Result<Vec<DiskSpan>, MiniCpm5WeightsError> {
    let expected_total =
        num_experts
            .checked_mul(stride)
            .ok_or_else(|| MiniCpm5WeightsError::InvalidHeader {
                path: meta.name.clone(),
                reason: "stacked expert tensor size overflow".into(),
            })?;
    if meta.byte_len != expected_total {
        return Err(MiniCpm5WeightsError::InvalidHeader {
            path: meta.name.clone(),
            reason: format!(
                "stacked expert byte_len {} != expected {expected_total} ({num_experts} * {stride})",
                meta.byte_len
            ),
        });
    }
    let mut spans = Vec::with_capacity(num_experts);
    for eid in 0..num_experts {
        let rel = (eid as u64).checked_mul(stride as u64).ok_or_else(|| {
            MiniCpm5WeightsError::InvalidHeader {
                path: meta.name.clone(),
                reason: "expert relative offset overflow".into(),
            }
        })?;
        let file_offset = meta.file_offset.checked_add(rel).ok_or_else(|| {
            MiniCpm5WeightsError::InvalidHeader {
                path: meta.name.clone(),
                reason: "expert file offset overflow".into(),
            }
        })?;
        spans.push(validate_disk_span(
            &meta.name,
            meta.shard_index,
            file_offset,
            stride,
            shard_lens,
        )?);
    }
    Ok(spans)
}

fn build_proj_disk_index(
    expert: &ExpertLinear3d,
    num_experts: usize,
    out_features: usize,
    in_features: usize,
    shard_lens: &[u64],
    label: &str,
) -> Result<ExpertProjDiskIndex, MiniCpm5WeightsError> {
    let overflow = || MiniCpm5WeightsError::InvalidHeader {
        path: label.to_string(),
        reason: "expert projection stride overflow".into(),
    };
    match expert {
        ExpertLinear3d::StackedAffine {
            bits,
            group_size,
            num_experts: e,
            out_features: o,
            in_features: i,
            packed,
            scales,
            biases,
        } => {
            if *e != num_experts || *o != out_features || *i != in_features {
                return Err(MiniCpm5WeightsError::ShapeMismatch {
                    tensor: label.to_string(),
                    expected: vec![num_experts, out_features, in_features],
                    actual: vec![*e, *o, *i],
                });
            }
            if !in_features.is_multiple_of(QUANT_GROUP) || !in_features.is_multiple_of(*group_size)
            {
                return Err(MiniCpm5WeightsError::UnsupportedQuantization {
                    tensor: label.to_string(),
                    detail: format!(
                        "in_features={in_features} incompatible with group_size={group_size}"
                    ),
                });
            }
            let g64_groups = in_features / QUANT_GROUP;
            let raw_groups = in_features / *group_size;
            let packed_stride = out_features
                .checked_mul(g64_groups)
                .and_then(|n| n.checked_mul(bits.packed_u32_per_group()))
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(overflow)?;
            let scales_stride = out_features
                .checked_mul(raw_groups)
                .and_then(|n| n.checked_mul(scales.dtype.byte_size()))
                .ok_or_else(overflow)?;
            let biases_stride = out_features
                .checked_mul(raw_groups)
                .and_then(|n| n.checked_mul(biases.dtype.byte_size()))
                .ok_or_else(overflow)?;
            Ok(ExpertProjDiskIndex::Affine {
                bits: *bits,
                group_size: *group_size,
                scales_dtype: scales.dtype,
                biases_dtype: biases.dtype,
                packed: build_stacked_spans(packed, num_experts, packed_stride, shard_lens)?,
                scales: build_stacked_spans(scales, num_experts, scales_stride, shard_lens)?,
                biases: build_stacked_spans(biases, num_experts, biases_stride, shard_lens)?,
            })
        }
        ExpertLinear3d::StackedBf16 {
            num_experts: e,
            out_features: o,
            in_features: i,
            weight,
        } => {
            if *e != num_experts || *o != out_features || *i != in_features {
                return Err(MiniCpm5WeightsError::ShapeMismatch {
                    tensor: label.to_string(),
                    expected: vec![num_experts, out_features, in_features],
                    actual: vec![*e, *o, *i],
                });
            }
            let stride = out_features
                .checked_mul(in_features)
                .and_then(|n| n.checked_mul(Dtype::Bf16.byte_size()))
                .ok_or_else(overflow)?;
            Ok(ExpertProjDiskIndex::Bf16 {
                weight: build_stacked_spans(weight, num_experts, stride, shard_lens)?,
            })
        }
        ExpertLinear3d::StackedF32 {
            num_experts: e,
            out_features: o,
            in_features: i,
            weight,
        } => {
            if *e != num_experts || *o != out_features || *i != in_features {
                return Err(MiniCpm5WeightsError::ShapeMismatch {
                    tensor: label.to_string(),
                    expected: vec![num_experts, out_features, in_features],
                    actual: vec![*e, *o, *i],
                });
            }
            let stride = out_features
                .checked_mul(in_features)
                .and_then(|n| n.checked_mul(Dtype::F32.byte_size()))
                .ok_or_else(overflow)?;
            Ok(ExpertProjDiskIndex::F32 {
                weight: build_stacked_spans(weight, num_experts, stride, shard_lens)?,
            })
        }
        ExpertLinear3d::UnstackedBf16 {
            num_experts: e,
            out_features: o,
            in_features: i,
            experts,
        } => {
            if *e != num_experts || *o != out_features || *i != in_features {
                return Err(MiniCpm5WeightsError::ShapeMismatch {
                    tensor: label.to_string(),
                    expected: vec![num_experts, out_features, in_features],
                    actual: vec![*e, *o, *i],
                });
            }
            if experts.len() != num_experts {
                return Err(MiniCpm5WeightsError::InvalidHeader {
                    path: label.to_string(),
                    reason: format!(
                        "unstacked BF16 expert count {} != expected {num_experts}",
                        experts.len()
                    ),
                });
            }
            let stride = out_features
                .checked_mul(in_features)
                .and_then(|n| n.checked_mul(Dtype::Bf16.byte_size()))
                .ok_or_else(overflow)?;
            let mut spans = Vec::with_capacity(num_experts);
            for meta in experts {
                if meta.byte_len != stride {
                    return Err(MiniCpm5WeightsError::InvalidHeader {
                        path: meta.name.clone(),
                        reason: format!(
                            "unstacked expert byte_len {} != expected {stride}",
                            meta.byte_len
                        ),
                    });
                }
                spans.push(validate_disk_span(
                    &meta.name,
                    meta.shard_index,
                    meta.file_offset,
                    stride,
                    shard_lens,
                )?);
            }
            Ok(ExpertProjDiskIndex::Bf16 { weight: spans })
        }
        ExpertLinear3d::UnstackedF32 {
            num_experts: e,
            out_features: o,
            in_features: i,
            experts,
        } => {
            if *e != num_experts || *o != out_features || *i != in_features {
                return Err(MiniCpm5WeightsError::ShapeMismatch {
                    tensor: label.to_string(),
                    expected: vec![num_experts, out_features, in_features],
                    actual: vec![*e, *o, *i],
                });
            }
            if experts.len() != num_experts {
                return Err(MiniCpm5WeightsError::InvalidHeader {
                    path: label.to_string(),
                    reason: format!(
                        "unstacked F32 expert count {} != expected {num_experts}",
                        experts.len()
                    ),
                });
            }
            let stride = out_features
                .checked_mul(in_features)
                .and_then(|n| n.checked_mul(Dtype::F32.byte_size()))
                .ok_or_else(overflow)?;
            let mut spans = Vec::with_capacity(num_experts);
            for meta in experts {
                if meta.byte_len != stride {
                    return Err(MiniCpm5WeightsError::InvalidHeader {
                        path: meta.name.clone(),
                        reason: format!(
                            "unstacked expert byte_len {} != expected {stride}",
                            meta.byte_len
                        ),
                    });
                }
                spans.push(validate_disk_span(
                    &meta.name,
                    meta.shard_index,
                    meta.file_offset,
                    stride,
                    shard_lens,
                )?);
            }
            Ok(ExpertProjDiskIndex::F32 { weight: spans })
        }
    }
}

fn discover_shard_paths(dir: &Path) -> Result<Vec<PathBuf>, MiniCpm5WeightsError> {
    let index_path = dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        let raw =
            std::fs::read_to_string(&index_path).map_err(|error| MiniCpm5WeightsError::Io {
                path: index_path.display().to_string(),
                reason: error.to_string(),
            })?;
        let index: SafetensorsIndexDoc =
            serde_json::from_str(&raw).map_err(|error| MiniCpm5WeightsError::Json {
                path: index_path.display().to_string(),
                reason: error.to_string(),
            })?;
        let mut unique = BTreeSet::new();
        for file in index.weight_map.values() {
            unique.insert(file.clone());
        }
        if unique.is_empty() {
            return Err(MiniCpm5WeightsError::InvalidHeader {
                path: index_path.display().to_string(),
                reason: "weight_map is empty".into(),
            });
        }
        return Ok(unique.into_iter().map(|f| dir.join(f)).collect());
    }

    let single = dir.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }

    Err(MiniCpm5WeightsError::Io {
        path: dir.display().to_string(),
        reason: "missing model.safetensors.index.json and model.safetensors".into(),
    })
}

fn parse_safetensors_header(
    path: &Path,
    shard_index: usize,
    bytes: &[u8],
    out: &mut HashMap<String, TensorMeta>,
    hasher: &mut Sha256,
) -> Result<(), MiniCpm5WeightsError> {
    if bytes.len() < 8 {
        return Err(MiniCpm5WeightsError::InvalidHeader {
            path: path.display().to_string(),
            reason: "file shorter than 8-byte safetensors header length".into(),
        });
    }
    let header_len = u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ]) as usize;
    let data_base =
        8usize
            .checked_add(header_len)
            .ok_or_else(|| MiniCpm5WeightsError::InvalidHeader {
                path: path.display().to_string(),
                reason: "header length overflow".into(),
            })?;
    if data_base > bytes.len() {
        return Err(MiniCpm5WeightsError::InvalidHeader {
            path: path.display().to_string(),
            reason: format!(
                "header length {header_len} exceeds file size {}",
                bytes.len()
            ),
        });
    }
    let header_slice = &bytes[8..data_base];
    hasher.update(header_slice);

    let root: Value =
        serde_json::from_slice(header_slice).map_err(|error| MiniCpm5WeightsError::Json {
            path: path.display().to_string(),
            reason: error.to_string(),
        })?;
    let map = root
        .as_object()
        .ok_or_else(|| MiniCpm5WeightsError::InvalidHeader {
            path: path.display().to_string(),
            reason: "header JSON must be an object".into(),
        })?;

    for (name, val) in map {
        if name == "__metadata__" {
            continue;
        }
        let obj = val
            .as_object()
            .ok_or_else(|| MiniCpm5WeightsError::InvalidHeader {
                path: path.display().to_string(),
                reason: format!("tensor entry '{name}' is not an object"),
            })?;
        let dtype_str = obj.get("dtype").and_then(Value::as_str).ok_or_else(|| {
            MiniCpm5WeightsError::InvalidHeader {
                path: path.display().to_string(),
                reason: format!("tensor '{name}' missing dtype"),
            }
        })?;
        let dtype = Dtype::parse(dtype_str).ok_or_else(|| MiniCpm5WeightsError::DtypeMismatch {
            tensor: name.clone(),
            expected: "U32, BF16, F32, F16, I32, or U8".into(),
            actual: dtype_str.into(),
        })?;
        let shape: Vec<usize> = obj
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| MiniCpm5WeightsError::InvalidHeader {
                path: path.display().to_string(),
                reason: format!("tensor '{name}' missing shape"),
            })?
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| MiniCpm5WeightsError::InvalidHeader {
                        path: path.display().to_string(),
                        reason: format!("tensor '{name}' has invalid shape element {v}"),
                    })
            })
            .collect::<Result<_, _>>()?;
        let offsets = obj
            .get("data_offsets")
            .and_then(Value::as_array)
            .filter(|arr| arr.len() == 2)
            .ok_or_else(|| MiniCpm5WeightsError::InvalidHeader {
                path: path.display().to_string(),
                reason: format!("tensor '{name}' missing 2-element data_offsets"),
            })?;
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| MiniCpm5WeightsError::InvalidHeader {
                path: path.display().to_string(),
                reason: format!("tensor '{name}' has invalid start offset"),
            })?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| MiniCpm5WeightsError::InvalidHeader {
                path: path.display().to_string(),
                reason: format!("tensor '{name}' has invalid end offset"),
            })?;
        if end < start {
            return Err(MiniCpm5WeightsError::InvalidHeader {
                path: path.display().to_string(),
                reason: format!("tensor '{name}' has inverted data_offsets [{start}, {end}]"),
            });
        }
        let byte_len = (end - start) as usize;
        let file_offset = (data_base as u64).checked_add(start).ok_or_else(|| {
            MiniCpm5WeightsError::InvalidHeader {
                path: path.display().to_string(),
                reason: format!("tensor '{name}' offset overflow"),
            }
        })?;
        if file_offset + (byte_len as u64) > bytes.len() as u64 {
            return Err(MiniCpm5WeightsError::InvalidHeader {
                path: path.display().to_string(),
                reason: format!("tensor '{name}' data exceeds shard size"),
            });
        }
        let elem_count = shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d));
        let expected_bytes = elem_count.and_then(|n| n.checked_mul(dtype.byte_size()));
        if expected_bytes != Some(byte_len) {
            return Err(MiniCpm5WeightsError::InvalidHeader {
                path: path.display().to_string(),
                reason: format!(
                    "tensor '{name}' byte length {byte_len} disagrees with shape {shape:?} and dtype {}",
                    dtype.as_str()
                ),
            });
        }

        out.insert(
            name.clone(),
            TensorMeta {
                name: name.clone(),
                shard_index,
                dtype,
                shape,
                file_offset,
                byte_len,
            },
        );
    }

    Ok(())
}

fn require_1d_norm(
    tensors: &HashMap<String, TensorMeta>,
    name: &str,
    expected_len: usize,
) -> Result<TensorMeta, MiniCpm5WeightsError> {
    let meta = tensors
        .get(name)
        .ok_or_else(|| MiniCpm5WeightsError::MissingTensor(name.to_string()))?;
    if meta.shape != [expected_len] {
        return Err(MiniCpm5WeightsError::ShapeMismatch {
            tensor: name.to_string(),
            expected: vec![expected_len],
            actual: meta.shape.clone(),
        });
    }
    if !matches!(meta.dtype, Dtype::Bf16 | Dtype::F32) {
        return Err(MiniCpm5WeightsError::DtypeMismatch {
            tensor: name.to_string(),
            expected: "BF16 or F32".into(),
            actual: meta.dtype.as_str().into(),
        });
    }
    Ok(meta.clone())
}

fn resolve_linear_2d(
    tensors: &HashMap<String, TensorMeta>,
    base: &str,
    out_features: usize,
    in_features: usize,
) -> Result<Linear2d, MiniCpm5WeightsError> {
    let w_name = format!("{base}.weight");
    let s_name = format!("{base}.scales");
    let b_name = format!("{base}.biases");

    let w = tensors
        .get(&w_name)
        .ok_or_else(|| MiniCpm5WeightsError::MissingTensor(w_name.clone()))?;

    if let (Some(s), Some(b)) = (tensors.get(&s_name), tensors.get(&b_name)) {
        let (bits, group_size) =
            validate_affine_triplet(base, w, s, b, &[out_features], in_features)?;
        return Ok(Linear2d::Affine {
            bits,
            group_size,
            out_features,
            in_features,
            packed: w.clone(),
            scales: s.clone(),
            biases: b.clone(),
        });
    }

    if w.shape != [out_features, in_features] {
        return Err(MiniCpm5WeightsError::ShapeMismatch {
            tensor: w_name,
            expected: vec![out_features, in_features],
            actual: w.shape.clone(),
        });
    }
    match w.dtype {
        Dtype::Bf16 => Ok(Linear2d::Bf16 {
            out_features,
            in_features,
            weight: w.clone(),
        }),
        Dtype::F32 => Ok(Linear2d::F32 {
            out_features,
            in_features,
            weight: w.clone(),
        }),
        other => Err(MiniCpm5WeightsError::DtypeMismatch {
            tensor: w_name,
            expected: "BF16 or F32 (or quantized U32 with scales/biases)".into(),
            actual: other.as_str().into(),
        }),
    }
}

fn resolve_expert_3d(
    tensors: &HashMap<String, TensorMeta>,
    mlp_prefix: &str,
    proj: &str,
    num_experts: usize,
    out_features: usize,
    in_features: usize,
) -> Result<ExpertLinear3d, MiniCpm5WeightsError> {
    let stacked_base = format!("{mlp_prefix}.switch_mlp.{proj}");
    let stacked_w = format!("{stacked_base}.weight");
    if let Some(w) = tensors.get(&stacked_w) {
        let s_name = format!("{stacked_base}.scales");
        let b_name = format!("{stacked_base}.biases");
        if let (Some(s), Some(b)) = (tensors.get(&s_name), tensors.get(&b_name)) {
            let (bits, group_size) = validate_affine_triplet(
                &stacked_base,
                w,
                s,
                b,
                &[num_experts, out_features],
                in_features,
            )?;
            return Ok(ExpertLinear3d::StackedAffine {
                bits,
                group_size,
                num_experts,
                out_features,
                in_features,
                packed: w.clone(),
                scales: s.clone(),
                biases: b.clone(),
            });
        }
        if w.shape != [num_experts, out_features, in_features] {
            return Err(MiniCpm5WeightsError::ShapeMismatch {
                tensor: stacked_w,
                expected: vec![num_experts, out_features, in_features],
                actual: w.shape.clone(),
            });
        }
        return match w.dtype {
            Dtype::Bf16 => Ok(ExpertLinear3d::StackedBf16 {
                num_experts,
                out_features,
                in_features,
                weight: w.clone(),
            }),
            Dtype::F32 => Ok(ExpertLinear3d::StackedF32 {
                num_experts,
                out_features,
                in_features,
                weight: w.clone(),
            }),
            other => Err(MiniCpm5WeightsError::DtypeMismatch {
                tensor: stacked_w,
                expected: "BF16, F32, or U32 with scales/biases".into(),
                actual: other.as_str().into(),
            }),
        };
    }

    // Fall back to unstacked HF BF16/F32 layout: `experts.{0..E-1}.{proj}.weight`.
    let mut experts = Vec::with_capacity(num_experts);
    let mut common_dtype: Option<Dtype> = None;
    for eid in 0..num_experts {
        let name = format!("{mlp_prefix}.experts.{eid}.{proj}.weight");
        let meta = tensors
            .get(&name)
            .ok_or_else(|| MiniCpm5WeightsError::MissingTensor(name.clone()))?;
        if meta.shape != [out_features, in_features] {
            return Err(MiniCpm5WeightsError::ShapeMismatch {
                tensor: name,
                expected: vec![out_features, in_features],
                actual: meta.shape.clone(),
            });
        }
        if !matches!(meta.dtype, Dtype::Bf16 | Dtype::F32) {
            return Err(MiniCpm5WeightsError::DtypeMismatch {
                tensor: name,
                expected: "BF16 or F32".into(),
                actual: meta.dtype.as_str().into(),
            });
        }
        match common_dtype {
            None => common_dtype = Some(meta.dtype),
            Some(dt) if dt != meta.dtype => {
                return Err(MiniCpm5WeightsError::DtypeMismatch {
                    tensor: name,
                    expected: dt.as_str().into(),
                    actual: meta.dtype.as_str().into(),
                })
            }
            _ => {}
        }
        experts.push(meta.clone());
    }

    match common_dtype.unwrap_or(Dtype::Bf16) {
        Dtype::Bf16 => Ok(ExpertLinear3d::UnstackedBf16 {
            num_experts,
            out_features,
            in_features,
            experts,
        }),
        Dtype::F32 => Ok(ExpertLinear3d::UnstackedF32 {
            num_experts,
            out_features,
            in_features,
            experts,
        }),
        _ => unreachable!(),
    }
}

fn validate_affine_triplet(
    base: &str,
    packed: &TensorMeta,
    scales: &TensorMeta,
    biases: &TensorMeta,
    leading_dims: &[usize],
    in_features: usize,
) -> Result<(QuantBits, usize), MiniCpm5WeightsError> {
    if packed.dtype != Dtype::U32 {
        return Err(MiniCpm5WeightsError::DtypeMismatch {
            tensor: packed.name.clone(),
            expected: "U32".into(),
            actual: packed.dtype.as_str().into(),
        });
    }
    if !matches!(scales.dtype, Dtype::Bf16 | Dtype::F32) {
        return Err(MiniCpm5WeightsError::UnsupportedQuantization {
            tensor: scales.name.clone(),
            detail: format!(
                "affine scales have unsupported dtype {}; expected BF16 or F32",
                scales.dtype.as_str()
            ),
        });
    }
    if !matches!(biases.dtype, Dtype::Bf16 | Dtype::F32) {
        return Err(MiniCpm5WeightsError::UnsupportedQuantization {
            tensor: biases.name.clone(),
            detail: format!(
                "affine biases have unsupported dtype {}; expected BF16 or F32",
                biases.dtype.as_str()
            ),
        });
    }
    if !in_features.is_multiple_of(QUANT_GROUP) {
        return Err(MiniCpm5WeightsError::UnsupportedQuantization {
            tensor: base.to_string(),
            detail: format!(
                "in_features={in_features} is not divisible by native group_size={QUANT_GROUP}"
            ),
        });
    }
    if scales.shape.len() != leading_dims.len() + 1
        || scales.shape[..leading_dims.len()] != *leading_dims
    {
        let mut expected_sb_shape = leading_dims.to_vec();
        expected_sb_shape.push(in_features / QUANT_GROUP);
        return Err(MiniCpm5WeightsError::ShapeMismatch {
            tensor: scales.name.clone(),
            expected: expected_sb_shape,
            actual: scales.shape.clone(),
        });
    }
    if biases.shape != scales.shape {
        return Err(MiniCpm5WeightsError::ShapeMismatch {
            tensor: biases.name.clone(),
            expected: scales.shape.clone(),
            actual: biases.shape.clone(),
        });
    }
    let actual_groups = *scales.shape.last().unwrap_or(&0);
    if actual_groups == 0 || !in_features.is_multiple_of(actual_groups) {
        return Err(MiniCpm5WeightsError::UnsupportedQuantization {
            tensor: scales.name.clone(),
            detail: format!(
                "scales group count {actual_groups} does not evenly divide in_features={in_features}"
            ),
        });
    }
    let group_size = in_features / actual_groups;
    if !SUPPORTED_QUANT_GROUPS.contains(&group_size) {
        return Err(MiniCpm5WeightsError::UnsupportedQuantization {
            tensor: scales.name.clone(),
            detail: format!(
                "detected group_size={group_size} (scales shape {:?}); Genie supports group_size=64 natively and group_size=128 via loader-side 2x metadata expansion",
                scales.shape
            ),
        });
    }

    if packed.shape.len() != leading_dims.len() + 1
        || packed.shape[..leading_dims.len()] != *leading_dims
    {
        return Err(MiniCpm5WeightsError::ShapeMismatch {
            tensor: packed.name.clone(),
            expected: leading_dims.to_vec(),
            actual: packed.shape.clone(),
        });
    }
    let g64_groups = in_features / QUANT_GROUP;
    let packed_cols = *packed.shape.last().unwrap_or(&0);
    if !packed_cols.is_multiple_of(g64_groups) {
        return Err(MiniCpm5WeightsError::UnsupportedQuantization {
            tensor: packed.name.clone(),
            detail: format!(
                "packed column count {packed_cols} is not divisible by {g64_groups} native G64 groups"
            ),
        });
    }
    let u32_per_g64_group = packed_cols / g64_groups;
    let bits = QuantBits::from_packed_u32_per_group(u32_per_g64_group).ok_or_else(|| {
        MiniCpm5WeightsError::UnsupportedQuantization {
            tensor: packed.name.clone(),
            detail: format!(
                "packed u32/g64_group={u32_per_g64_group} does not match Q4 (8), Q5 (10), Q6 (12), or Q8 (16)"
            ),
        }
    })?;
    Ok((bits, group_size))
}

/// Convert a single IEEE-754 BF16 bit pattern to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Convert `f32` to round-to-nearest-even BF16 bit pattern.
#[inline]
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF + lsb;
    ((bits.wrapping_add(rounding_bias)) >> 16) as u16
}

/// Pack a slice of `f32` values into little-endian raw bytes.
pub fn f32_slice_to_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Broadcast an affine `scales` or `biases` metadata tensor from `group_size`
/// (`64` or `128`) and `dtype` (`BF16` or `F32`) into Genie's native `G64 BF16` layout.
///
/// Each `G128` group value is emitted twice consecutively (`[v0, v0, v1, v1, ...]`)
/// because 1 affine group of 128 elements equals 2 identical consecutive groups of 64.
pub fn expand_affine_meta_to_g64_bf16(raw: &[u8], dtype: Dtype, group_size: usize) -> Vec<u8> {
    let repeat = group_size / QUANT_GROUP;
    assert!(repeat == 1 || repeat == 2);
    match dtype {
        Dtype::Bf16 => {
            let mut out = Vec::with_capacity(raw.len() * repeat);
            for &chunk in raw.as_chunks::<2>().0 {
                for _ in 0..repeat {
                    out.extend_from_slice(&chunk);
                }
            }
            out
        }
        Dtype::F32 => {
            let mut out = Vec::with_capacity((raw.len() / 2) * repeat);
            for &chunk in raw.as_chunks::<4>().0 {
                let bf16 = f32_to_bf16(f32::from_le_bytes(chunk)).to_le_bytes();
                for _ in 0..repeat {
                    out.extend_from_slice(&bf16);
                }
            }
            out
        }
        other => panic!("unsupported affine metadata dtype {}", other.as_str()),
    }
}

/// Dequantize a row-major `[rows, cols]` affine G64 matrix (`BF16` scales/biases) to `f32`.
pub fn dequantize_affine_matrix(
    bits: QuantBits,
    rows: usize,
    cols: usize,
    packed_bytes: &[u8],
    scales_bytes: &[u8],
    biases_bytes: &[u8],
) -> Vec<f32> {
    dequantize_affine_matrix_with_meta(
        bits,
        QUANT_GROUP,
        rows,
        cols,
        packed_bytes,
        scales_bytes,
        Dtype::Bf16,
        biases_bytes,
        Dtype::Bf16,
    )
}

/// Dequantize a row-major `[rows, cols]` affine matrix with arbitrary supported
/// `group_size` (`64` or `128`) and `BF16` or exact `F32` scales/biases.
#[allow(clippy::too_many_arguments)]
pub fn dequantize_affine_matrix_with_meta(
    bits: QuantBits,
    group_size: usize,
    rows: usize,
    cols: usize,
    packed_bytes: &[u8],
    scales_bytes: &[u8],
    scales_dtype: Dtype,
    biases_bytes: &[u8],
    biases_dtype: Dtype,
) -> Vec<f32> {
    let groups = cols / group_size;
    let g64_per_group = group_size / QUANT_GROUP;
    let u32_per_group = bits.packed_u32_per_group() * g64_per_group;
    let mask: u64 = (1u64 << bits.bits()) - 1;
    let bit_width = bits.bits() as usize;

    let read_meta = |buf: &[u8], dtype: Dtype, idx: usize| -> f32 {
        match dtype {
            Dtype::Bf16 => {
                let off = idx * 2;
                bf16_to_f32(u16::from_le_bytes([buf[off], buf[off + 1]]))
            }
            Dtype::F32 => {
                let off = idx * 4;
                f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
            }
            other => panic!("unsupported affine metadata dtype {}", other.as_str()),
        }
    };

    let mut out = vec![0.0f32; rows * cols];
    let mut words = vec![0u32; u32_per_group];
    for r in 0..rows {
        for g in 0..groups {
            let meta_idx = r * groups + g;
            let scale = read_meta(scales_bytes, scales_dtype, meta_idx);
            let bias = read_meta(biases_bytes, biases_dtype, meta_idx);

            let p_base = meta_idx * u32_per_group * 4;
            for (w_idx, slot) in words.iter_mut().enumerate() {
                let off = p_base + w_idx * 4;
                *slot = u32::from_le_bytes([
                    packed_bytes[off],
                    packed_bytes[off + 1],
                    packed_bytes[off + 2],
                    packed_bytes[off + 3],
                ]);
            }

            let dst = &mut out[r * cols + g * group_size..r * cols + (g + 1) * group_size];
            for (elem, dst_slot) in dst.iter_mut().enumerate() {
                let bit_pos = elem * bit_width;
                let word_idx = bit_pos / 32;
                let shift = bit_pos % 32;
                let mut raw = u64::from(words[word_idx] >> shift);
                if shift + bit_width > 32 {
                    raw |= u64::from(words[word_idx + 1]) << (32 - shift);
                }
                let q = (raw & mask) as f32;
                *dst_slot = q * scale + bias;
            }
        }
    }
    out
}

/// Quantize a row-major `[rows, cols]` `f32` matrix into affine `group_size = 128`
/// (`U32` packed weights + exact `F32` scales/biases) matching `openbmb/MiniCPM5-15B-A2.5B-MLX`.
pub fn quantize_affine_matrix_g128_f32(
    bits: QuantBits,
    rows: usize,
    cols: usize,
    values: &[f32],
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let group_size = 128usize;
    assert_eq!(values.len(), rows * cols);
    assert!(cols.is_multiple_of(group_size));
    let groups = cols / group_size;
    let u32_per_group = bits.packed_u32_per_group() * 2;
    let bit_width = bits.bits() as usize;
    let qmax = ((1u32 << bits.bits()) - 1) as f32;

    let mut packed = Vec::with_capacity(rows * groups * u32_per_group * 4);
    let mut scales = Vec::with_capacity(rows * groups * 4);
    let mut biases = Vec::with_capacity(rows * groups * 4);
    let mut words = vec![0u32; u32_per_group];

    for r in 0..rows {
        for g in 0..groups {
            let slice = &values[r * cols + g * group_size..r * cols + (g + 1) * group_size];
            let mut vmin = f32::INFINITY;
            let mut vmax = f32::NEG_INFINITY;
            for &v in slice {
                vmin = vmin.min(v);
                vmax = vmax.max(v);
            }
            let scale = if (vmax - vmin).abs() < 1e-12 {
                1.0f32
            } else {
                (vmax - vmin) / qmax
            };
            let bias = vmin;
            scales.extend_from_slice(&scale.to_le_bytes());
            biases.extend_from_slice(&bias.to_le_bytes());

            words.fill(0);
            for (elem, &v) in slice.iter().enumerate() {
                let q = ((v - bias) / scale).round().clamp(0.0, qmax) as u32;
                let bit_pos = elem * bit_width;
                let word_idx = bit_pos / 32;
                let shift = bit_pos % 32;
                words[word_idx] |= q << shift;
                if shift + bit_width > 32 {
                    words[word_idx + 1] |= q >> (32 - shift);
                }
            }
            for &w in &words {
                packed.extend_from_slice(&w.to_le_bytes());
            }
        }
    }
    (packed, scales, biases)
}

/// Quantize a row-major `[rows, cols]` `f32` matrix into affine `group_size = 64`
/// (`U32` packed weights + `BF16` scales/biases) for deterministic testing.
pub fn quantize_affine_matrix(
    bits: QuantBits,
    rows: usize,
    cols: usize,
    values: &[f32],
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    assert_eq!(values.len(), rows * cols);
    assert!(cols.is_multiple_of(QUANT_GROUP));
    let groups = cols / QUANT_GROUP;
    let u32_per_group = bits.packed_u32_per_group();
    let bit_width = bits.bits() as usize;
    let qmax = ((1u32 << bits.bits()) - 1) as f32;

    let mut packed = Vec::with_capacity(rows * groups * u32_per_group * 4);
    let mut scales = Vec::with_capacity(rows * groups * 2);
    let mut biases = Vec::with_capacity(rows * groups * 2);

    for r in 0..rows {
        for g in 0..groups {
            let slice = &values[r * cols + g * QUANT_GROUP..r * cols + (g + 1) * QUANT_GROUP];
            let mut vmin = f32::INFINITY;
            let mut vmax = f32::NEG_INFINITY;
            for &v in slice {
                vmin = vmin.min(v);
                vmax = vmax.max(v);
            }
            let raw_scale = if (vmax - vmin).abs() < 1e-12 {
                1.0f32
            } else {
                (vmax - vmin) / qmax
            };
            let s_bf16 = f32_to_bf16(raw_scale);
            let b_bf16 = f32_to_bf16(vmin);
            let scale = bf16_to_f32(s_bf16);
            let bias = bf16_to_f32(b_bf16);
            scales.extend_from_slice(&s_bf16.to_le_bytes());
            biases.extend_from_slice(&b_bf16.to_le_bytes());

            let mut words = [0u32; 16];
            for (elem, &v) in slice.iter().enumerate() {
                let q = if scale == 0.0 {
                    0u32
                } else {
                    ((v - bias) / scale).round().clamp(0.0, qmax) as u32
                };
                let bit_pos = elem * bit_width;
                let word_idx = bit_pos / 32;
                let shift = bit_pos % 32;
                words[word_idx] |= q << shift;
                if shift + bit_width > 32 {
                    words[word_idx + 1] |= q >> (32 - shift);
                }
            }
            for &w in words.iter().take(u32_per_group) {
                packed.extend_from_slice(&w.to_le_bytes());
            }
        }
    }
    (packed, scales, biases)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut body = Vec::new();
        for (name, dtype, shape, data) in tensors {
            let start = body.len();
            body.extend_from_slice(data);
            let end = body.len();
            header.insert(
                (*name).to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + body.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&body);
        std::fs::write(path, file_bytes).unwrap();
    }

    #[test]
    fn quantize_and_dequantize_roundtrip_all_bit_widths() {
        let rows = 4;
        let cols = 128;
        let src: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.13).sin() * 1.5)
            .collect();
        for (bits, tol) in [
            (QuantBits::Q4, 0.25f32),
            (QuantBits::Q5, 0.12),
            (QuantBits::Q6, 0.06),
            (QuantBits::Q8, 0.02),
        ] {
            let (p, s, b) = quantize_affine_matrix(bits, rows, cols, &src);
            let rec = dequantize_affine_matrix(bits, rows, cols, &p, &s, &b);
            let max_err = src
                .iter()
                .zip(rec.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= tol,
                "{bits:?} max error {max_err} exceeded {tol}"
            );
        }
    }

    #[test]
    fn g128_f32_to_g64_bf16_expansion_matches_exact_dequant_within_bf16_ulp() {
        let rows = 8;
        let cols = 256;
        let src: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.17).sin() * 0.8 + ((i as f32) * 0.03).cos() * 0.2)
            .collect();
        for bits in [QuantBits::Q4, QuantBits::Q5, QuantBits::Q6, QuantBits::Q8] {
            let (packed, scales_f32, biases_f32) =
                quantize_affine_matrix_g128_f32(bits, rows, cols, &src);
            // Native G128 + exact F32 scales/biases dequantization.
            let exact_f32 = dequantize_affine_matrix_with_meta(
                bits,
                128,
                rows,
                cols,
                &packed,
                &scales_f32,
                Dtype::F32,
                &biases_f32,
                Dtype::F32,
            );
            // Loader-side 2x broadcast + F32->BF16 cast feeding Genie's G64 kernels
            // on the byte-identical packed U32 weights (zero repacking!).
            let expanded_scales = expand_affine_meta_to_g64_bf16(&scales_f32, Dtype::F32, 128);
            let expanded_biases = expand_affine_meta_to_g64_bf16(&biases_f32, Dtype::F32, 128);
            assert_eq!(expanded_scales.len(), scales_f32.len());
            assert_eq!(expanded_biases.len(), biases_f32.len());
            let expanded_bf16 = dequantize_affine_matrix(
                bits,
                rows,
                cols,
                &packed,
                &expanded_scales,
                &expanded_biases,
            );
            // BF16 has 7 mantissa bits (~2^-8 = 0.0039 max relative rounding on scale/bias).
            let max_abs_diff = exact_f32
                .iter()
                .zip(expanded_bf16.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_mag = exact_f32.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
            assert!(
                max_abs_diff <= 0.01 && (max_abs_diff / max_mag) <= 0.01,
                "{bits:?} G128-F32 vs expanded G64-BF16 drift too large: max_abs={max_abs_diff:.6}, rel={:.6}",
                max_abs_diff / max_mag
            );
        }
    }

    #[test]
    fn rejects_unsupported_group_size_32_and_f16_scales() {
        let dir = tempfile::tempdir().unwrap();
        let cfg_doc = json!({
            "architectures": ["MiniCPM5MoEForCausalLM"],
            "model_type": "minicpm5_moe",
            "hidden_size": 128,
            "intermediate_size": 128,
            "moe_intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "vocab_size": 32,
            "n_routed_experts": 4,
            "n_shared_experts": 0,
            "num_experts_per_tok": 2,
            "first_k_dense_replace": 1,
            "routed_scaling_factor": 1.0,
            "use_gated_attention": true
        });
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_vec(&cfg_doc).unwrap(),
        )
        .unwrap();
        let cfg = MiniCpm5Config::from_json(&cfg_doc).unwrap();

        // F16 scales must be rejected.
        let packed = vec![0u8; 32 * 16 * 4];
        let f16_scales = vec![0u8; 32 * 2 * 2];
        let f16_biases = vec![0u8; 32 * 2 * 2];
        write_safetensors(
            &dir.path().join("model.safetensors"),
            &[
                (
                    "model.embed_tokens.weight",
                    "U32",
                    vec![32, 16],
                    packed.clone(),
                ),
                ("model.embed_tokens.scales", "F16", vec![32, 2], f16_scales),
                ("model.embed_tokens.biases", "F16", vec![32, 2], f16_biases),
            ],
        );
        let err = match MiniCpm5Weights::open(dir.path(), cfg.clone()) {
            Ok(_) => panic!("expected F16 scales to be rejected"),
            Err(err) => err,
        };
        assert!(matches!(
            err,
            MiniCpm5WeightsError::UnsupportedQuantization { .. }
        ));
        assert!(err.to_string().contains("F16"));

        // group_size=32 (4 groups for in_features=128) must be rejected.
        let bf16_scales_g32 = vec![0u8; 32 * 4 * 2];
        let bf16_biases_g32 = vec![0u8; 32 * 4 * 2];
        write_safetensors(
            &dir.path().join("model.safetensors"),
            &[
                ("model.embed_tokens.weight", "U32", vec![32, 16], packed),
                (
                    "model.embed_tokens.scales",
                    "BF16",
                    vec![32, 4],
                    bf16_scales_g32,
                ),
                (
                    "model.embed_tokens.biases",
                    "BF16",
                    vec![32, 4],
                    bf16_biases_g32,
                ),
            ],
        );
        let err_g32 = match MiniCpm5Weights::open(dir.path(), cfg) {
            Ok(_) => panic!("expected group_size=32 to be rejected"),
            Err(err) => err,
        };
        assert!(matches!(
            err_g32,
            MiniCpm5WeightsError::UnsupportedQuantization { .. }
        ));
        assert!(err_g32.to_string().contains("group_size=32"));
    }

    #[test]
    fn disk_index_covers_all_five_variants_validates_gpu_bytes_and_rejects_truncation() {
        let hidden = 128usize;
        let inter = 128usize;
        let n_experts = 4usize;
        let top_k = 2usize;

        #[derive(Clone, Copy)]
        enum Variant {
            StackedAffineG64Bf16,
            StackedAffineG128F32,
            StackedAffineG128Bf16,
            StackedBf16,
            StackedF32,
            UnstackedBf16,
            UnstackedF32,
        }

        for variant in [
            Variant::StackedAffineG64Bf16,
            Variant::StackedAffineG128F32,
            Variant::StackedAffineG128Bf16,
            Variant::StackedBf16,
            Variant::StackedF32,
            Variant::UnstackedBf16,
            Variant::UnstackedF32,
        ] {
            let dir = tempfile::tempdir().unwrap();
            let mut cfg_doc = json!({
                "architectures": ["MiniCPM5MoEForCausalLM"],
                "model_type": "minicpm5_moe",
                "hidden_size": hidden,
                "intermediate_size": inter,
                "moe_intermediate_size": inter,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 64,
                "vocab_size": 32,
                "n_routed_experts": n_experts,
                "n_shared_experts": 0,
                "num_experts_per_tok": top_k,
                "first_k_dense_replace": 0,
                "routed_scaling_factor": 1.0,
                "use_gated_attention": false,
                "tie_word_embeddings": true
            });
            let (is_affine, g_size) = match variant {
                Variant::StackedAffineG64Bf16 => (true, 64),
                Variant::StackedAffineG128F32 | Variant::StackedAffineG128Bf16 => (true, 128),
                _ => (false, 64),
            };
            if is_affine {
                cfg_doc["quantization"] = json!({
                    "bits": 4,
                    "group_size": g_size,
                    "mode": "affine"
                });
            }
            std::fs::write(
                dir.path().join("config.json"),
                serde_json::to_vec(&cfg_doc).unwrap(),
            )
            .unwrap();
            let cfg = MiniCpm5Config::from_json(&cfg_doc).unwrap();

            let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![
                (
                    "model.embed_tokens.weight".into(),
                    "BF16",
                    vec![32, hidden],
                    vec![0u8; 32 * hidden * 2],
                ),
                (
                    "model.norm.weight".into(),
                    "F32",
                    vec![hidden],
                    vec![0u8; hidden * 4],
                ),
                (
                    "model.layers.0.input_layernorm.weight".into(),
                    "F32",
                    vec![hidden],
                    vec![0u8; hidden * 4],
                ),
                (
                    "model.layers.0.post_attention_layernorm.weight".into(),
                    "F32",
                    vec![hidden],
                    vec![0u8; hidden * 4],
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight".into(),
                    "BF16",
                    vec![128, hidden],
                    vec![0u8; 128 * hidden * 2],
                ),
                (
                    "model.layers.0.self_attn.k_proj.weight".into(),
                    "BF16",
                    vec![64, hidden],
                    vec![0u8; 64 * hidden * 2],
                ),
                (
                    "model.layers.0.self_attn.v_proj.weight".into(),
                    "BF16",
                    vec![64, hidden],
                    vec![0u8; 64 * hidden * 2],
                ),
                (
                    "model.layers.0.self_attn.o_proj.weight".into(),
                    "BF16",
                    vec![hidden, 128],
                    vec![0u8; hidden * 128 * 2],
                ),
                (
                    "model.layers.0.mlp.gate.weight".into(),
                    "BF16",
                    vec![n_experts, hidden],
                    vec![0u8; n_experts * hidden * 2],
                ),
                (
                    "model.layers.0.mlp.gate.e_score_correction_bias".into(),
                    "F32",
                    vec![n_experts],
                    vec![0u8; n_experts * 4],
                ),
            ];

            for (proj, out_f, in_f) in [
                ("gate_proj", inter, hidden),
                ("up_proj", inter, hidden),
                ("down_proj", hidden, inter),
            ] {
                match variant {
                    Variant::StackedAffineG64Bf16 => {
                        let groups = in_f / 64;
                        tensors.push((
                            format!("model.layers.0.mlp.switch_mlp.{proj}.weight"),
                            "U32",
                            vec![n_experts, out_f, groups * 8],
                            vec![0u8; n_experts * out_f * groups * 8 * 4],
                        ));
                        tensors.push((
                            format!("model.layers.0.mlp.switch_mlp.{proj}.scales"),
                            "BF16",
                            vec![n_experts, out_f, groups],
                            vec![0u8; n_experts * out_f * groups * 2],
                        ));
                        tensors.push((
                            format!("model.layers.0.mlp.switch_mlp.{proj}.biases"),
                            "BF16",
                            vec![n_experts, out_f, groups],
                            vec![0u8; n_experts * out_f * groups * 2],
                        ));
                    }
                    Variant::StackedAffineG128F32 => {
                        let g64 = in_f / 64;
                        let g128 = in_f / 128;
                        tensors.push((
                            format!("model.layers.0.mlp.switch_mlp.{proj}.weight"),
                            "U32",
                            vec![n_experts, out_f, g64 * 8],
                            vec![0u8; n_experts * out_f * g64 * 8 * 4],
                        ));
                        tensors.push((
                            format!("model.layers.0.mlp.switch_mlp.{proj}.scales"),
                            "F32",
                            vec![n_experts, out_f, g128],
                            vec![0u8; n_experts * out_f * g128 * 4],
                        ));
                        tensors.push((
                            format!("model.layers.0.mlp.switch_mlp.{proj}.biases"),
                            "F32",
                            vec![n_experts, out_f, g128],
                            vec![0u8; n_experts * out_f * g128 * 4],
                        ));
                    }
                    Variant::StackedAffineG128Bf16 => {
                        let g64 = in_f / 64;
                        let g128 = in_f / 128;
                        tensors.push((
                            format!("model.layers.0.mlp.switch_mlp.{proj}.weight"),
                            "U32",
                            vec![n_experts, out_f, g64 * 8],
                            vec![0u8; n_experts * out_f * g64 * 8 * 4],
                        ));
                        tensors.push((
                            format!("model.layers.0.mlp.switch_mlp.{proj}.scales"),
                            "BF16",
                            vec![n_experts, out_f, g128],
                            vec![0u8; n_experts * out_f * g128 * 2],
                        ));
                        tensors.push((
                            format!("model.layers.0.mlp.switch_mlp.{proj}.biases"),
                            "BF16",
                            vec![n_experts, out_f, g128],
                            vec![0u8; n_experts * out_f * g128 * 2],
                        ));
                    }
                    Variant::StackedBf16 => {
                        tensors.push((
                            format!("model.layers.0.mlp.switch_mlp.{proj}.weight"),
                            "BF16",
                            vec![n_experts, out_f, in_f],
                            vec![0u8; n_experts * out_f * in_f * 2],
                        ));
                    }
                    Variant::StackedF32 => {
                        tensors.push((
                            format!("model.layers.0.mlp.switch_mlp.{proj}.weight"),
                            "F32",
                            vec![n_experts, out_f, in_f],
                            vec![0u8; n_experts * out_f * in_f * 4],
                        ));
                    }
                    Variant::UnstackedBf16 => {
                        for eid in 0..n_experts {
                            tensors.push((
                                format!("model.layers.0.mlp.experts.{eid}.{proj}.weight"),
                                "BF16",
                                vec![out_f, in_f],
                                vec![0u8; out_f * in_f * 2],
                            ));
                        }
                    }
                    Variant::UnstackedF32 => {
                        for eid in 0..n_experts {
                            tensors.push((
                                format!("model.layers.0.mlp.experts.{eid}.{proj}.weight"),
                                "F32",
                                vec![out_f, in_f],
                                vec![0u8; out_f * in_f * 4],
                            ));
                        }
                    }
                }
            }

            let borrowed: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
                .iter()
                .map(|(n, dt, sh, d)| (n.as_str(), *dt, sh.clone(), d.clone()))
                .collect();
            write_safetensors(&dir.path().join("model.safetensors"), &borrowed);

            let weights = MiniCpm5Weights::open(dir.path(), cfg).unwrap();
            let index = weights.build_expert_disk_index().unwrap();
            assert_eq!(index.len(), 1);
            assert_eq!(index[0].model_layer, 0);
            assert_eq!(index[0].pool_index, 0);
            assert_eq!(index[0].num_experts, n_experts);
            assert_eq!(index[0].top_k, top_k);
            assert_eq!(
                weights.routed_expert_weight_bytes,
                (n_experts * index[0].precision.bytes_per_expert().unwrap()) as u64
            );
            assert_eq!(
                index[0].bytes_per_expert,
                index[0].precision.bytes_per_expert().unwrap()
            );
            match variant {
                Variant::StackedAffineG64Bf16 => assert!(!index[0].needs_cpu_meta_norm()),
                Variant::StackedAffineG128F32 | Variant::StackedAffineG128Bf16 => {
                    assert!(index[0].needs_cpu_meta_norm());
                }
                _ => assert!(!index[0].needs_cpu_meta_norm()),
            }

            // Negative control: truncating the shard by 1 byte must be rejected.
            let truncated = vec![weights.shard_lens()[0].saturating_sub(1)];
            assert!(weights
                .build_expert_disk_index_with_lens(&truncated)
                .is_err());
        }
    }
}
