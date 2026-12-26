#![forbid(unsafe_code)]

//! Sharded GGUF v3 weight loading and whole-shard `MAP_PRIVATE` zero-copy Metal
//! buffer binding for `DeepSeek-V4.1-Flash`.
//!
//! Backbone shards are mapped once via `mmap::MappedShard` (`16 KiB` aligned,
//! verified `<= MTLDevice.maxBufferLength`). External `per_layer_token_embd.weight`
//! is strictly excluded from GPU UMA mapping and handed to [`crate::engram`].

use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};

use blocks::engram::f16_to_f32;
use blocks::gguf::{
    discover_gguf_shards, GgmlType, GgufError, GgufShardSet, GgufShardTensor, PLE_TENSOR_NAME,
};
use metal::nn::ggml_linear::{GgmlWeight, GgmlWeightFormat};
use metal::nn::moe::{GgmlMoeFormat, GgmlMoeWeightSlice};
use metal::nn::moe_pool::MoeSlotPrecision;
use metal::nn::{Buffer, Device, GpuError};

use crate::config::{DeepSeekV4ConfigError, DeepSeekV4FlashConfig};
use crate::engram::ExternalEngramTensor;
use crate::mmap::{open_nocache_readonly, pread_exact_at, MappedShard, MmapError};

/// Errors returned while discovering, mapping, or binding `DeepSeek-V4.1-Flash` GGUF weights.
#[derive(Debug)]
pub enum DeepSeekV4WeightsError {
    /// GGUF shard discovery or parsing error.
    Gguf(GgufError),
    /// Configuration validation error.
    Config(DeepSeekV4ConfigError),
    /// Shard `mmap` or `maxBufferLength` zero-copy binding error.
    Mmap(MmapError),
    /// Metal buffer creation or slice error.
    Gpu(GpuError),
    /// Required tensor is absent from the GGUF shard set.
    MissingTensor(String),
    /// Tensor dimensions disagreed with the parsed `DeepSeekV4FlashConfig`.
    ShapeMismatch {
        tensor: String,
        expected: Vec<u64>,
        actual: Vec<u64>,
    },
    /// Tensor uses a `ggml_type` unsupported for its role.
    UnsupportedType {
        tensor: String,
        ggml_type: GgmlType,
        role: &'static str,
    },
    /// External `per_layer_token_embd.weight` shard is missing a disk path.
    InvalidExternalEngram(String),
}

impl From<GgufError> for DeepSeekV4WeightsError {
    fn from(err: GgufError) -> Self {
        Self::Gguf(err)
    }
}

impl From<DeepSeekV4ConfigError> for DeepSeekV4WeightsError {
    fn from(err: DeepSeekV4ConfigError) -> Self {
        Self::Config(err)
    }
}

impl From<MmapError> for DeepSeekV4WeightsError {
    fn from(err: MmapError) -> Self {
        Self::Mmap(err)
    }
}

impl From<GpuError> for DeepSeekV4WeightsError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

impl fmt::Display for DeepSeekV4WeightsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(err) => fmt::Display::fmt(err, f),
            Self::Config(err) => fmt::Display::fmt(err, f),
            Self::Mmap(err) => fmt::Display::fmt(err, f),
            Self::Gpu(err) => fmt::Display::fmt(err, f),
            Self::MissingTensor(name) => write!(f, "missing required deepseek41 tensor '{name}'"),
            Self::ShapeMismatch {
                tensor,
                expected,
                actual,
            } => write!(
                f,
                "tensor '{tensor}' shape mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::UnsupportedType {
                tensor,
                ggml_type,
                role,
            } => write!(
                f,
                "tensor '{tensor}' uses unsupported ggml_type {ggml_type} for {role}"
            ),
            Self::InvalidExternalEngram(msg) => {
                write!(f, "invalid external Engram tensor: {msg}")
            }
        }
    }
}

impl std::error::Error for DeepSeekV4WeightsError {}

/// Bound 2D dense weight matrix `[out_features, in_features]` (GGML `{in_features, out_features}`).
pub enum DenseLinearWeight {
    /// Block-quantized GGML weight (`Q8_0` / `Q5_K`) addressed inside a whole-shard buffer.
    Ggml {
        format: GgmlWeightFormat,
        shard_index: usize,
        byte_offset: u64,
        out_features: usize,
        in_features: usize,
    },
    /// Zero-copy FP32 weight sub-buffer.
    F32 {
        buffer: Buffer,
        out_features: usize,
        in_features: usize,
    },
    /// Zero-copy BF16 weight sub-buffer.
    Bf16 {
        buffer: Buffer,
        out_features: usize,
        in_features: usize,
    },
    /// Zero-copy FP16 weight sub-buffer.
    F16 {
        buffer: Buffer,
        out_features: usize,
        in_features: usize,
    },
}

impl DenseLinearWeight {
    /// Borrow a [`GgmlWeight`] descriptor when this tensor is `Q8_0` or `Q5_K`.
    pub fn as_ggml<'a>(&self, shards: &'a [Buffer]) -> Option<GgmlWeight<'a>> {
        match *self {
            Self::Ggml {
                format,
                shard_index,
                byte_offset,
                ..
            } => Some(GgmlWeight::new(format, &shards[shard_index], byte_offset)),
            _ => None,
        }
    }

    pub const fn out_features(&self) -> usize {
        match *self {
            Self::Ggml { out_features, .. }
            | Self::F32 { out_features, .. }
            | Self::Bf16 { out_features, .. }
            | Self::F16 { out_features, .. } => out_features,
        }
    }

    pub const fn in_features(&self) -> usize {
        match *self {
            Self::Ggml { in_features, .. }
            | Self::F32 { in_features, .. }
            | Self::Bf16 { in_features, .. }
            | Self::F16 { in_features, .. } => in_features,
        }
    }
}

/// Bound 3D routed MoE weight tensor `[num_experts, out_features, in_features]`
/// (GGML `{in_features, out_features, num_experts}`).
pub enum RoutedExpertWeight {
    /// Sub-2-bit GGML IQ1/IQ2 weight executed directly by `encode_ggml_moe`.
    GgmlIq {
        format: GgmlMoeFormat,
        shard_index: usize,
        byte_offset: u64,
        expert_stride_bytes: u64,
        row_stride_bytes: usize,
    },
    /// Streamed GGML IQ1/IQ2 expert tensor backed by `MoeSlotPool` + NVMe `AnyIoTransport`.
    Streamed {
        pool_layer_idx: usize,
        format: GgmlMoeFormat,
        slot_stride_bytes: u64,
        row_stride_bytes: usize,
    },
    /// Dense fallback (`Q8_0` / `Q5_K` / `F32` / `BF16`) for tiny synthetic test fixtures.
    DenseFallback {
        ggml_type: GgmlType,
        shard_index: usize,
        byte_offset: u64,
        expert_stride_bytes: u64,
        out_features: usize,
        in_features: usize,
    },
}

impl RoutedExpertWeight {
    /// Borrow a [`GgmlMoeWeightSlice`] when stored resident in `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`.
    pub fn as_ggml_moe<'a>(&self, shards: &'a [Buffer]) -> Option<GgmlMoeWeightSlice<'a>> {
        match *self {
            Self::GgmlIq {
                format,
                shard_index,
                byte_offset,
                expert_stride_bytes,
                row_stride_bytes,
            } => Some(GgmlMoeWeightSlice {
                buffer: &shards[shard_index],
                format,
                base_byte_offset: byte_offset,
                expert_stride_bytes,
                row_stride_bytes,
            }),
            Self::Streamed { .. } | Self::DenseFallback { .. } => None,
        }
    }
}

/// On-disk byte location and format metadata for one routed MoE matrix (`gate`, `up`, or `down`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgmlMoeTensorDiskSpan {
    pub format: GgmlMoeFormat,
    pub shard_index: usize,
    pub base_file_offset: u64,
    pub raw_expert_bytes: usize,
    pub slot_stride_bytes: usize,
    pub row_stride_bytes: usize,
}

impl GgmlMoeTensorDiskSpan {
    /// Byte offset inside `shard_index` for expert `eid`.
    pub fn expert_file_offset(&self, eid: usize) -> Result<u64, DeepSeekV4WeightsError> {
        let delta = (eid as u64)
            .checked_mul(self.raw_expert_bytes as u64)
            .ok_or(DeepSeekV4WeightsError::Gguf(GgufError::SizeOverflow {
                context: "streamed expert file offset",
            }))?;
        self.base_file_offset
            .checked_add(delta)
            .ok_or(DeepSeekV4WeightsError::Gguf(GgufError::SizeOverflow {
                context: "streamed expert file offset",
            }))
    }
}

/// Per-layer on-disk routed MoE spans (`gate`, `up`, `down`) for NVMe `MoeSlotPool` streaming.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeepSeekV4MoeLayerDiskIndex {
    pub num_experts: usize,
    pub gate: GgmlMoeTensorDiskSpan,
    pub up: GgmlMoeTensorDiskSpan,
    pub down: GgmlMoeTensorDiskSpan,
}

impl DeepSeekV4MoeLayerDiskIndex {
    /// [`MoeSlotPrecision::RawSplit`] matching this layer's 16-byte-aligned split slot strides.
    pub fn slot_precision(&self) -> MoeSlotPrecision {
        MoeSlotPrecision::RawSplit {
            gate_stride: self.gate.slot_stride_bytes,
            up_stride: self.up.slot_stride_bytes,
            down_stride: self.down.slot_stride_bytes,
        }
    }

    /// Total GPU bytes occupied by one resident expert slot (`gate + up + down`).
    pub const fn bytes_per_expert(&self) -> usize {
        self.gate.slot_stride_bytes + self.up.slot_stride_bytes + self.down.slot_stride_bytes
    }

    /// Primary disk offset of `eid` used for elevator-sorting NVMe wave reads.
    pub fn primary_disk_offset(&self, eid: usize) -> (usize, u64) {
        (
            self.gate.shard_index,
            self.gate.base_file_offset + (eid as u64) * (self.gate.raw_expert_bytes as u64),
        )
    }
}

/// Backbone shard file paths and per-layer routed MoE disk indices for NVMe `MoeSlotPool`.
#[derive(Debug, Clone)]
pub struct DeepSeekV4MoeDiskIndex {
    pub shard_paths: Vec<PathBuf>,
    pub layers: Vec<DeepSeekV4MoeLayerDiskIndex>,
}

/// Bound KV compressor + indexer key producer weights (present only on `kv_source_layers`).
pub struct KvSourceLayerWeights {
    pub attn_compressor_kv: DenseLinearWeight,
    pub attn_compressor_norm: Buffer,
    /// Present only when `compress_ratios[layer] > 1` (`L2, 8, 14`; absent on `L20`).
    pub attn_compressor_gate: Option<DenseLinearWeight>,
    pub indexer_attn_k: DenseLinearWeight,
    pub indexer_k_norm: Buffer,
}

/// Bound DSA indexer query/projection weights (present only on `indexer.source_layers`).
pub struct IndexerSourceLayerWeights {
    pub indexer_attn_q_b: DenseLinearWeight,
    /// Pre-scaled FP32 `[idx_n_head, hidden_size]` weight (`indexer.proj * 1 / sqrt(idx_key_len * idx_n_head)`).
    pub indexer_proj_scaled_f32: Buffer,
}

/// Bound Engram layer projection & gate weights (present only on `ple.layers`).
pub struct EngramLayerWeights {
    pub engram_kv: DenseLinearWeight,
    /// FP32 `[4, hidden_size]` pre-folded gate weight.
    pub engram_gate: Buffer,
}

/// Bound weights for one `DeepSeek-V4.1-Flash` transformer block (`blk.{i}.*`).
pub struct DeepSeekV4LayerWeights {
    pub hc_attn_fn: DenseLinearWeight,
    pub hc_attn_base: Buffer,
    pub hc_attn_scale: Buffer,
    pub hc_ffn_fn: DenseLinearWeight,
    pub hc_ffn_base: Buffer,
    pub hc_ffn_scale: Buffer,

    pub attn_norm: Buffer,
    pub attn_sinks: Buffer,
    pub attn_q_a: DenseLinearWeight,
    pub attn_q_a_norm: Buffer,
    pub attn_q_b: DenseLinearWeight,
    pub attn_kv: DenseLinearWeight,
    pub attn_kv_a_norm: Buffer,
    pub attn_output_a: DenseLinearWeight,
    pub attn_output_b: DenseLinearWeight,

    pub kv_source: Option<KvSourceLayerWeights>,
    pub indexer_source: Option<IndexerSourceLayerWeights>,
    pub engram: Option<EngramLayerWeights>,

    pub ffn_norm: Buffer,
    pub ffn_gate_inp: DenseLinearWeight,
    pub exp_probs_b: Buffer,
    /// Optional vision router bias (`blk.{i}.exp_probs_b_vl.bias`), parsed and retained for `v2a`.
    pub exp_probs_b_vl: Option<Buffer>,

    pub ffn_gate_exps: RoutedExpertWeight,
    pub ffn_up_exps: RoutedExpertWeight,
    pub ffn_down_exps: RoutedExpertWeight,

    pub ffn_gate_shexp: Option<DenseLinearWeight>,
    pub ffn_up_shexp: Option<DenseLinearWeight>,
    pub ffn_down_shexp: Option<DenseLinearWeight>,
}

/// Complete GPU-bound `DeepSeek-V4.1-Flash` backbone weights (either zero-copy
/// `FullResident` whole-shard `MTLBuffer`s or compact dense-only `Streamed` buffers
/// paired with [`DeepSeekV4MoeDiskIndex`]) plus optional external NVMe `IQ4_NL`
/// Engram tensor descriptor.
pub struct DeepSeekV4FlashWeights {
    /// Whole-shard zero-copy Metal buffers in `FullResident` mode, or compact dense
    /// `Q8_0`/`Q5_K` GPU buffers in `Streamed` mode (PLE shard is never mapped).
    pub shard_buffers: Vec<Buffer>,
    /// Root token embedding table (`token_embd.weight`).
    pub token_embd: DenseLinearWeight,
    /// Final RMSNorm weight (`output_norm.weight`, FP32 `[hidden_size]`).
    pub output_norm: Buffer,
    /// LM head projection (`output.weight`).
    pub output: DenseLinearWeight,
    /// Per-layer weights (`0..config.num_layers`).
    pub layers: Vec<DeepSeekV4LayerWeights>,
    /// External NVMe `per_layer_token_embd.weight` descriptor (never mapped into GPU UMA).
    pub external_engram: Option<ExternalEngramTensor>,
    /// Exact total backbone bytes in the checkpoint (excluding `per_layer_token_embd.weight`).
    pub backbone_weight_bytes: u64,
    /// Exact GPU-resident bytes owned by this struct (equals `backbone_weight_bytes` in
    /// `FullResident`, or non-expert dense trunk bytes only in `Streamed`).
    pub resident_trunk_bytes: u64,
    /// Exact external NVMe Engram bytes (excluded from GPU UMA weight budget).
    pub engram_nvme_bytes: u64,
}

impl DeepSeekV4FlashWeights {
    /// Discover and open a sharded GGUF model from `model_path` (either shard-1 `.gguf`
    /// or directory) plus optional `extra_gguf_shards` (e.g. explicit PLE override).
    pub fn open_shard_set(
        model_path: &Path,
        extra_gguf_shards: &[PathBuf],
    ) -> Result<GgufShardSet, DeepSeekV4WeightsError> {
        let discovered = discover_gguf_shards(model_path)?;
        let mut aux_shards = extra_gguf_shards.to_vec();
        if aux_shards.is_empty() {
            if let Some(ple) = discovered.ple_shard {
                aux_shards.push(ple);
            }
        }
        Ok(GgufShardSet::open_explicit(
            &discovered.backbone_shards,
            &aux_shards,
        )?)
    }

    /// Map backbone GGUF shards zero-copy onto `device` and bind every tensor
    /// required by `config` (`FullResident` mode).
    pub fn load(
        device: &Device,
        shards: &GgufShardSet,
        config: &DeepSeekV4FlashConfig,
    ) -> Result<Self, DeepSeekV4WeightsError> {
        config.validate()?;

        // Map ONLY backbone shards via MAP_PRIVATE + zero-copy readonly MTLBuffer.
        let backbone_count = shards.backbone_shards().len();
        let mut mapped_shards = Vec::with_capacity(backbone_count);
        let mut shard_buffers = Vec::with_capacity(backbone_count);
        for shard in shards.backbone_shards() {
            let path = shard.path.as_ref().ok_or_else(|| {
                DeepSeekV4WeightsError::InvalidExternalEngram(
                    "GGUF backbone shard was not opened from a disk path".to_owned(),
                )
            })?;
            let mapped = MappedShard::open(path)?;
            let buf = mapped.bind_zero_copy_readonly(device)?;
            mapped_shards.push(mapped);
            shard_buffers.push(buf);
        }

        let mut ctx = BindCtx {
            device,
            shards,
            mode: BindMode::ZeroCopy {
                mapped_shards: &mapped_shards,
                shard_buffers: &shard_buffers,
            },
        };

        let (weights, _) = Self::bind_all(&mut ctx, shards, config, false)?;
        let backbone_weight_bytes = DeepSeekV4FlashConfig::backbone_weight_bytes(shards);
        let engram_nvme_bytes = DeepSeekV4FlashConfig::engram_nvme_bytes(shards);
        Ok(Self {
            shard_buffers,
            token_embd: weights.token_embd,
            output_norm: weights.output_norm,
            output: weights.output,
            layers: weights.layers,
            external_engram: weights.external_engram,
            backbone_weight_bytes,
            resident_trunk_bytes: backbone_weight_bytes,
            engram_nvme_bytes,
        })
    }

    /// Load ONLY dense non-expert backbone tensors into compact GPU buffers via
    /// page-cache-bypassing `F_NOCACHE` `pread` and index 3D routed MoE tensors
    /// on disk for NVMe `MoeSlotPool` streaming (`Streamed` mode).
    ///
    /// Never maps whole backbone shards into GPU UMA, keeping GPU residency
    /// bounded to the dense trunk (`~7–8 GiB` on 40L Flash) plus the caller's
    /// bounded `MoeSlotPool`.
    pub fn load_streamed(
        device: &Device,
        shards: &GgufShardSet,
        config: &DeepSeekV4FlashConfig,
    ) -> Result<(Self, DeepSeekV4MoeDiskIndex), DeepSeekV4WeightsError> {
        config.validate()?;

        let backbone_count = shards.backbone_shards().len();
        let mut shard_paths = Vec::with_capacity(backbone_count);
        let mut shard_files = Vec::with_capacity(backbone_count);
        for shard in shards.backbone_shards() {
            let path = shard.path.as_ref().ok_or_else(|| {
                DeepSeekV4WeightsError::InvalidExternalEngram(
                    "GGUF backbone shard was not opened from a disk path".to_owned(),
                )
            })?;
            let file = open_nocache_readonly(path).map_err(|err| MmapError::Io {
                path: path.clone(),
                reason: err.to_string(),
            })?;
            shard_paths.push(path.clone());
            shard_files.push(file);
        }

        let mut dense_ggml_buffers = Vec::new();
        let mut ctx = BindCtx {
            device,
            shards,
            mode: BindMode::Streamed {
                shard_files: &shard_files,
                dense_ggml_buffers: &mut dense_ggml_buffers,
            },
        };

        let (weights, moe_layers) = Self::bind_all(&mut ctx, shards, config, true)?;
        let backbone_weight_bytes = DeepSeekV4FlashConfig::backbone_weight_bytes(shards);
        let resident_trunk_bytes = DeepSeekV4FlashConfig::non_expert_backbone_bytes(shards);
        let engram_nvme_bytes = DeepSeekV4FlashConfig::engram_nvme_bytes(shards);

        Ok((
            Self {
                shard_buffers: dense_ggml_buffers,
                token_embd: weights.token_embd,
                output_norm: weights.output_norm,
                output: weights.output,
                layers: weights.layers,
                external_engram: weights.external_engram,
                backbone_weight_bytes,
                resident_trunk_bytes,
                engram_nvme_bytes,
            },
            DeepSeekV4MoeDiskIndex {
                shard_paths,
                layers: moe_layers,
            },
        ))
    }

    fn bind_all(
        ctx: &mut BindCtx<'_>,
        shards: &GgufShardSet,
        config: &DeepSeekV4FlashConfig,
        stream_routed_experts: bool,
    ) -> Result<(BoundTrunkParts, Vec<DeepSeekV4MoeLayerDiskIndex>), DeepSeekV4WeightsError> {
        let h = config.hidden_size;
        let v = config.vocab_size;
        let n_head = config.num_q_heads;
        let hd = config.head_dim;
        let q_rank = config.q_lora_rank;
        let o_groups = config.output_group_count;
        let o_rank = config.output_lora_rank;
        let hc_dim = config.mhc.count * h;
        let hc_mix_dim = (2 + config.mhc.count) * config.mhc.count;
        let idx_hd = config.indexer.key_length;
        let idx_nh = config.indexer.num_heads;
        let n_exp = config.moe.num_experts;
        let exp_ff = config.moe.expert_intermediate_size;
        let sh_ff = exp_ff * config.moe.shared_expert_count;

        let token_embd = ctx.bind_dense_2d("token_embd.weight", v, h)?;
        let output_norm = ctx.bind_f32_1d("output_norm.weight", h)?;
        let output = ctx.bind_dense_2d("output.weight", v, h)?;

        let external_engram = if let Some(engram_cfg) = &config.engram {
            let ple = shards
                .tensor(PLE_TENSOR_NAME)
                .ok_or_else(|| DeepSeekV4WeightsError::MissingTensor(PLE_TENSOR_NAME.to_owned()))?;
            if ple.info.ggml_type != GgmlType::Iq4Nl {
                return Err(DeepSeekV4WeightsError::UnsupportedType {
                    tensor: PLE_TENSOR_NAME.to_owned(),
                    ggml_type: ple.info.ggml_type,
                    role: "external Engram PLE table (expected IQ4_NL)",
                });
            }
            if ple.info.dims.len() != 2 || ple.info.dims[0] != engram_cfg.head_dim as u64 {
                return Err(DeepSeekV4WeightsError::ShapeMismatch {
                    tensor: PLE_TENSOR_NAME.to_owned(),
                    expected: vec![engram_cfg.head_dim as u64, engram_cfg.min_table_rows()],
                    actual: ple.info.dims.clone(),
                });
            }
            let total_rows = ple.info.dims[1];
            let shard_path = shards.shards()[ple.shard_index]
                .path
                .clone()
                .ok_or_else(|| {
                    DeepSeekV4WeightsError::InvalidExternalEngram(
                        "PLE shard has no backing file path".to_owned(),
                    )
                })?;
            let row_bytes = ple.info.row_bytes()? as usize;
            Some(ExternalEngramTensor {
                path: shard_path,
                file_offset: ple.info.data_offset,
                total_rows,
                head_dim: engram_cfg.head_dim,
                row_bytes,
            })
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.num_layers);
        let mut moe_disk_layers = if stream_routed_experts {
            Vec::with_capacity(config.num_layers)
        } else {
            Vec::new()
        };
        for i in 0..config.num_layers {
            let hc_attn_fn =
                ctx.bind_dense_2d(&format!("blk.{i}.hc_attn_fn.weight"), hc_mix_dim, hc_dim)?;
            let hc_attn_base =
                ctx.bind_f32_1d(&format!("blk.{i}.hc_attn_base.weight"), hc_mix_dim)?;
            let hc_attn_scale = ctx.bind_f32_1d(&format!("blk.{i}.hc_attn_scale.weight"), 3)?;
            let hc_ffn_fn =
                ctx.bind_dense_2d(&format!("blk.{i}.hc_ffn_fn.weight"), hc_mix_dim, hc_dim)?;
            let hc_ffn_base =
                ctx.bind_f32_1d(&format!("blk.{i}.hc_ffn_base.weight"), hc_mix_dim)?;
            let hc_ffn_scale = ctx.bind_f32_1d(&format!("blk.{i}.hc_ffn_scale.weight"), 3)?;

            let attn_norm = ctx.bind_f32_1d(&format!("blk.{i}.attn_norm.weight"), h)?;
            let attn_sinks = ctx.bind_f32_1d(&format!("blk.{i}.attn_sinks.weight"), n_head)?;
            let attn_q_a = ctx.bind_dense_2d(&format!("blk.{i}.attn_q_a.weight"), q_rank, h)?;
            let attn_q_a_norm =
                ctx.bind_f32_1d(&format!("blk.{i}.attn_q_a_norm.weight"), q_rank)?;
            let attn_q_b =
                ctx.bind_dense_2d(&format!("blk.{i}.attn_q_b.weight"), n_head * hd, q_rank)?;
            let attn_kv = ctx.bind_dense_2d(&format!("blk.{i}.attn_kv.weight"), hd, h)?;
            // Exact T0-verified GGUF name: `blk.{i}.attn_kv_a_norm.weight`
            let attn_kv_a_norm = ctx.bind_f32_1d(&format!("blk.{i}.attn_kv_a_norm.weight"), hd)?;
            let attn_output_a = ctx.bind_output_a(
                &format!("blk.{i}.attn_output_a.weight"),
                (n_head * hd) / o_groups,
                o_rank,
                o_groups,
            )?;
            let attn_output_b = ctx.bind_dense_2d(
                &format!("blk.{i}.attn_output_b.weight"),
                h,
                o_groups * o_rank,
            )?;

            let kv_source = if config.kv_src_for_layer[i] == Some(i) {
                let attn_compressor_kv =
                    ctx.bind_dense_2d(&format!("blk.{i}.attn_compressor_kv.weight"), hd, h)?;
                let attn_compressor_norm =
                    ctx.bind_f32_1d(&format!("blk.{i}.attn_compressor_norm.weight"), hd)?;
                // Present ONLY on ratio > 1 (`L2, 8, 14`); absent on `L20` (`ratio == 1`)!
                let attn_compressor_gate = if config.compress_ratios[i] > 1 {
                    Some(ctx.bind_dense_2d(
                        &format!("blk.{i}.attn_compressor_gate.weight"),
                        hd,
                        h,
                    )?)
                } else {
                    None
                };
                let indexer_attn_k =
                    ctx.bind_dense_2d(&format!("blk.{i}.indexer.attn_k.weight"), idx_hd, hd)?;
                let indexer_k_norm =
                    ctx.bind_f32_1d(&format!("blk.{i}.indexer.k_norm.weight"), idx_hd)?;
                Some(KvSourceLayerWeights {
                    attn_compressor_kv,
                    attn_compressor_norm,
                    attn_compressor_gate,
                    indexer_attn_k,
                    indexer_k_norm,
                })
            } else {
                None
            };

            let indexer_source = if config.topk_src_for_layer[i] == Some(i) {
                let indexer_attn_q_b = ctx.bind_dense_2d(
                    &format!("blk.{i}.indexer.attn_q_b.weight"),
                    idx_nh * idx_hd,
                    q_rank,
                )?;
                let iw_scale = 1.0f32 / ((idx_hd * idx_nh) as f32).sqrt();
                let indexer_proj_scaled_f32 = ctx.bind_scaled_f32_matrix(
                    &format!("blk.{i}.indexer.proj.weight"),
                    idx_nh,
                    h,
                    iw_scale,
                )?;
                Some(IndexerSourceLayerWeights {
                    indexer_attn_q_b,
                    indexer_proj_scaled_f32,
                })
            } else {
                None
            };

            let engram = if config.engram_slot_for_layer[i].is_some() {
                let engram_cfg = config
                    .engram
                    .as_ref()
                    .expect("engram_slot implies engram config");
                let engram_kv = ctx.bind_dense_2d(
                    &format!("blk.{i}.engram_kv.weight"),
                    h * (config.mhc.count + 1),
                    engram_cfg.concat_width(),
                )?;
                let engram_gate =
                    ctx.bind_f32_2d(&format!("blk.{i}.engram_gate.weight"), config.mhc.count, h)?;
                Some(EngramLayerWeights {
                    engram_kv,
                    engram_gate,
                })
            } else {
                None
            };

            let ffn_norm = ctx.bind_f32_1d(&format!("blk.{i}.ffn_norm.weight"), h)?;
            let ffn_gate_inp =
                ctx.bind_dense_2d(&format!("blk.{i}.ffn_gate_inp.weight"), n_exp, h)?;
            // Exact T0-verified GGUF name: `blk.{i}.exp_probs_b.bias` (no `ffn_` prefix)
            let exp_probs_b = ctx.bind_f32_1d(&format!("blk.{i}.exp_probs_b.bias"), n_exp)?;
            // Optional vision router bias (`blk.{i}.exp_probs_b_vl.bias`) retained for v2a
            let exp_probs_b_vl_name = format!("blk.{i}.exp_probs_b_vl.bias");
            let exp_probs_b_vl = if shards.tensor(&exp_probs_b_vl_name).is_some() {
                Some(ctx.bind_f32_1d(&exp_probs_b_vl_name, n_exp)?)
            } else {
                None
            };

            let (ffn_gate_exps, ffn_up_exps, ffn_down_exps) = if stream_routed_experts {
                let gate_span = ctx.inspect_streamed_routed_3d(
                    &format!("blk.{i}.ffn_gate_exps.weight"),
                    n_exp,
                    exp_ff,
                    h,
                )?;
                let up_span = ctx.inspect_streamed_routed_3d(
                    &format!("blk.{i}.ffn_up_exps.weight"),
                    n_exp,
                    exp_ff,
                    h,
                )?;
                let down_span = ctx.inspect_streamed_routed_3d(
                    &format!("blk.{i}.ffn_down_exps.weight"),
                    n_exp,
                    h,
                    exp_ff,
                )?;
                if gate_span.format != up_span.format
                    || gate_span.row_stride_bytes != up_span.row_stride_bytes
                    || gate_span.slot_stride_bytes != up_span.slot_stride_bytes
                {
                    return Err(DeepSeekV4WeightsError::InvalidExternalEngram(format!(
                        "layer {i} streamed gate/up MoE formats or strides disagree ({:?} vs {:?})",
                        gate_span.format, up_span.format
                    )));
                }
                moe_disk_layers.push(DeepSeekV4MoeLayerDiskIndex {
                    num_experts: n_exp,
                    gate: gate_span,
                    up: up_span,
                    down: down_span,
                });
                (
                    RoutedExpertWeight::Streamed {
                        pool_layer_idx: i,
                        format: gate_span.format,
                        slot_stride_bytes: gate_span.slot_stride_bytes as u64,
                        row_stride_bytes: gate_span.row_stride_bytes,
                    },
                    RoutedExpertWeight::Streamed {
                        pool_layer_idx: i,
                        format: up_span.format,
                        slot_stride_bytes: up_span.slot_stride_bytes as u64,
                        row_stride_bytes: up_span.row_stride_bytes,
                    },
                    RoutedExpertWeight::Streamed {
                        pool_layer_idx: i,
                        format: down_span.format,
                        slot_stride_bytes: down_span.slot_stride_bytes as u64,
                        row_stride_bytes: down_span.row_stride_bytes,
                    },
                )
            } else {
                (
                    ctx.bind_routed_3d(&format!("blk.{i}.ffn_gate_exps.weight"), n_exp, exp_ff, h)?,
                    ctx.bind_routed_3d(&format!("blk.{i}.ffn_up_exps.weight"), n_exp, exp_ff, h)?,
                    ctx.bind_routed_3d(&format!("blk.{i}.ffn_down_exps.weight"), n_exp, h, exp_ff)?,
                )
            };

            let (ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp) = if sh_ff > 0 {
                (
                    Some(ctx.bind_dense_2d(&format!("blk.{i}.ffn_gate_shexp.weight"), sh_ff, h)?),
                    Some(ctx.bind_dense_2d(&format!("blk.{i}.ffn_up_shexp.weight"), sh_ff, h)?),
                    Some(ctx.bind_dense_2d(&format!("blk.{i}.ffn_down_shexp.weight"), h, sh_ff)?),
                )
            } else {
                (None, None, None)
            };

            layers.push(DeepSeekV4LayerWeights {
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
                kv_source,
                indexer_source,
                engram,
                ffn_norm,
                ffn_gate_inp,
                exp_probs_b,
                exp_probs_b_vl,
                ffn_gate_exps,
                ffn_up_exps,
                ffn_down_exps,
                ffn_gate_shexp,
                ffn_up_shexp,
                ffn_down_shexp,
            });
        }

        Ok((
            BoundTrunkParts {
                token_embd,
                output_norm,
                output,
                layers,
                external_engram,
            },
            moe_disk_layers,
        ))
    }
}

struct BoundTrunkParts {
    token_embd: DenseLinearWeight,
    output_norm: Buffer,
    output: DenseLinearWeight,
    layers: Vec<DeepSeekV4LayerWeights>,
    external_engram: Option<ExternalEngramTensor>,
}

enum BindMode<'a> {
    ZeroCopy {
        mapped_shards: &'a [MappedShard],
        shard_buffers: &'a [Buffer],
    },
    Streamed {
        shard_files: &'a [File],
        dense_ggml_buffers: &'a mut Vec<Buffer>,
    },
}

struct BindCtx<'a> {
    device: &'a Device,
    shards: &'a GgufShardSet,
    mode: BindMode<'a>,
}

impl<'a> BindCtx<'a> {
    fn backbone_shard_count(&self) -> usize {
        match &self.mode {
            BindMode::ZeroCopy { shard_buffers, .. } => shard_buffers.len(),
            BindMode::Streamed { shard_files, .. } => shard_files.len(),
        }
    }

    fn req_backbone_tensor(
        &self,
        name: &str,
    ) -> Result<&'a GgufShardTensor, DeepSeekV4WeightsError> {
        let entry = self
            .shards
            .tensor(name)
            .ok_or_else(|| DeepSeekV4WeightsError::MissingTensor(name.to_owned()))?;
        if entry.is_auxiliary || entry.shard_index >= self.backbone_shard_count() {
            return Err(DeepSeekV4WeightsError::InvalidExternalEngram(format!(
                "backbone tensor '{name}' resides in auxiliary shard {}",
                entry.shard_index
            )));
        }
        Ok(entry)
    }

    fn read_tensor_bytes(
        &self,
        entry: &GgufShardTensor,
    ) -> Result<Vec<u8>, DeepSeekV4WeightsError> {
        let len = usize::try_from(entry.info.byte_len).map_err(|_| {
            DeepSeekV4WeightsError::Gguf(GgufError::SizeOverflow {
                context: "tensor byte len",
            })
        })?;
        match &self.mode {
            BindMode::ZeroCopy { mapped_shards, .. } => {
                let start = usize::try_from(entry.info.data_offset).map_err(|_| {
                    DeepSeekV4WeightsError::Gguf(GgufError::SizeOverflow {
                        context: "tensor buffer offset",
                    })
                })?;
                Ok(mapped_shards[entry.shard_index].as_slice()[start..start + len].to_vec())
            }
            BindMode::Streamed { shard_files, .. } => {
                let mut buf = vec![0u8; len];
                pread_exact_at(
                    &shard_files[entry.shard_index],
                    entry.info.data_offset,
                    &mut buf,
                )
                .map_err(|err| MmapError::Io {
                    path: self.shards.shards()[entry.shard_index]
                        .path
                        .clone()
                        .unwrap_or_default(),
                    reason: err.to_string(),
                })?;
                Ok(buf)
            }
        }
    }

    fn slice_or_upload_buffer(
        &self,
        entry: &GgufShardTensor,
    ) -> Result<Buffer, DeepSeekV4WeightsError> {
        match &self.mode {
            BindMode::ZeroCopy { shard_buffers, .. } => {
                let offset = usize::try_from(entry.info.data_offset).map_err(|_| {
                    DeepSeekV4WeightsError::Gguf(GgufError::SizeOverflow {
                        context: "tensor buffer offset",
                    })
                })?;
                let len = usize::try_from(entry.info.byte_len).map_err(|_| {
                    DeepSeekV4WeightsError::Gguf(GgufError::SizeOverflow {
                        context: "tensor buffer len",
                    })
                })?;
                Ok(shard_buffers[entry.shard_index].byte_slice(offset, len)?)
            }
            BindMode::Streamed { .. } => {
                let raw = self.read_tensor_bytes(entry)?;
                Ok(self.device.buffer_from_bytes(&raw)?)
            }
        }
    }

    fn bind_f32_1d(
        &self,
        name: &str,
        expected_len: usize,
    ) -> Result<Buffer, DeepSeekV4WeightsError> {
        let entry = self.req_backbone_tensor(name)?;
        if entry.info.dims != [expected_len as u64] {
            return Err(DeepSeekV4WeightsError::ShapeMismatch {
                tensor: name.to_owned(),
                expected: vec![expected_len as u64],
                actual: entry.info.dims.clone(),
            });
        }
        self.bind_as_f32_buffer(name, entry, expected_len)
    }

    fn bind_f32_2d(
        &self,
        name: &str,
        outer: usize,
        inner: usize,
    ) -> Result<Buffer, DeepSeekV4WeightsError> {
        let entry = self.req_backbone_tensor(name)?;
        if entry.info.dims != [inner as u64, outer as u64] {
            return Err(DeepSeekV4WeightsError::ShapeMismatch {
                tensor: name.to_owned(),
                expected: vec![inner as u64, outer as u64],
                actual: entry.info.dims.clone(),
            });
        }
        self.bind_as_f32_buffer(name, entry, outer * inner)
    }

    fn bind_as_f32_buffer(
        &self,
        name: &str,
        entry: &GgufShardTensor,
        count: usize,
    ) -> Result<Buffer, DeepSeekV4WeightsError> {
        match entry.info.ggml_type {
            GgmlType::F32 => self.slice_or_upload_buffer(entry),
            GgmlType::F16 | GgmlType::Bf16 => {
                let raw = self.read_tensor_bytes(entry)?;
                let mut f32_bytes = Vec::with_capacity(count * 4);
                for &chunk in raw.as_chunks::<2>().0 {
                    let bits = u16::from_le_bytes(chunk);
                    let v = if entry.info.ggml_type == GgmlType::F16 {
                        f16_to_f32(bits)
                    } else {
                        f32::from_bits(u32::from(bits) << 16)
                    };
                    f32_bytes.extend_from_slice(&v.to_le_bytes());
                }
                Ok(self.device.buffer_from_bytes(&f32_bytes)?)
            }
            other => Err(DeepSeekV4WeightsError::UnsupportedType {
                tensor: name.to_owned(),
                ggml_type: other,
                role: "FP32 norm/bias/scale/gate vector",
            }),
        }
    }

    fn bind_scaled_f32_matrix(
        &self,
        name: &str,
        out_features: usize,
        in_features: usize,
        scale: f32,
    ) -> Result<Buffer, DeepSeekV4WeightsError> {
        let entry = self.req_backbone_tensor(name)?;
        if entry.info.dims != [in_features as u64, out_features as u64] {
            return Err(DeepSeekV4WeightsError::ShapeMismatch {
                tensor: name.to_owned(),
                expected: vec![in_features as u64, out_features as u64],
                actual: entry.info.dims.clone(),
            });
        }
        let raw = self.read_tensor_bytes(entry)?;
        let decoded = dequant_dense_matrix_to_f32(
            name,
            entry.info.ggml_type,
            &raw,
            out_features,
            in_features,
        )?;
        let mut bytes = Vec::with_capacity(decoded.len() * 4);
        for v in decoded {
            bytes.extend_from_slice(&(v * scale).to_le_bytes());
        }
        Ok(self.device.buffer_from_bytes(&bytes)?)
    }

    fn bind_dense_2d(
        &mut self,
        name: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<DenseLinearWeight, DeepSeekV4WeightsError> {
        let entry = self.req_backbone_tensor(name)?;
        if entry.info.dims != [in_features as u64, out_features as u64] {
            return Err(DeepSeekV4WeightsError::ShapeMismatch {
                tensor: name.to_owned(),
                expected: vec![in_features as u64, out_features as u64],
                actual: entry.info.dims.clone(),
            });
        }
        self.bind_dense_entry(name, entry, out_features, in_features)
    }

    fn bind_output_a(
        &mut self,
        name: &str,
        group_in: usize,
        group_out: usize,
        num_groups: usize,
    ) -> Result<DenseLinearWeight, DeepSeekV4WeightsError> {
        let entry = self.req_backbone_tensor(name)?;
        let total_out = group_out * num_groups;
        let ok_2d = entry.info.dims == [group_in as u64, total_out as u64];
        let ok_3d = entry.info.dims == [group_in as u64, group_out as u64, num_groups as u64];
        if !ok_2d && !ok_3d {
            return Err(DeepSeekV4WeightsError::ShapeMismatch {
                tensor: name.to_owned(),
                expected: vec![group_in as u64, total_out as u64],
                actual: entry.info.dims.clone(),
            });
        }
        self.bind_dense_entry(name, entry, total_out, group_in)
    }

    fn bind_dense_entry(
        &mut self,
        name: &str,
        entry: &GgufShardTensor,
        out_features: usize,
        in_features: usize,
    ) -> Result<DenseLinearWeight, DeepSeekV4WeightsError> {
        match entry.info.ggml_type {
            GgmlType::Q8_0 | GgmlType::Q5_K => {
                let format = if entry.info.ggml_type == GgmlType::Q8_0 {
                    GgmlWeightFormat::Q8_0
                } else {
                    GgmlWeightFormat::Q5K
                };
                match &mut self.mode {
                    BindMode::ZeroCopy { .. } => Ok(DenseLinearWeight::Ggml {
                        format,
                        shard_index: entry.shard_index,
                        byte_offset: entry.info.data_offset,
                        out_features,
                        in_features,
                    }),
                    BindMode::Streamed {
                        shard_files,
                        dense_ggml_buffers,
                    } => {
                        let len = usize::try_from(entry.info.byte_len).map_err(|_| {
                            DeepSeekV4WeightsError::Gguf(GgufError::SizeOverflow {
                                context: "dense ggml tensor byte len",
                            })
                        })?;
                        let mut raw = vec![0u8; len];
                        pread_exact_at(
                            &shard_files[entry.shard_index],
                            entry.info.data_offset,
                            &mut raw,
                        )
                        .map_err(|err| MmapError::Io {
                            path: self.shards.shards()[entry.shard_index]
                                .path
                                .clone()
                                .unwrap_or_default(),
                            reason: err.to_string(),
                        })?;
                        let buf = self.device.buffer_from_bytes(&raw)?;
                        let idx = dense_ggml_buffers.len();
                        dense_ggml_buffers.push(buf);
                        Ok(DenseLinearWeight::Ggml {
                            format,
                            shard_index: idx,
                            byte_offset: 0,
                            out_features,
                            in_features,
                        })
                    }
                }
            }
            GgmlType::F32 => Ok(DenseLinearWeight::F32 {
                buffer: self.slice_or_upload_buffer(entry)?,
                out_features,
                in_features,
            }),
            GgmlType::Bf16 => Ok(DenseLinearWeight::Bf16 {
                buffer: self.slice_or_upload_buffer(entry)?,
                out_features,
                in_features,
            }),
            GgmlType::F16 => Ok(DenseLinearWeight::F16 {
                buffer: self.slice_or_upload_buffer(entry)?,
                out_features,
                in_features,
            }),
            other => Err(DeepSeekV4WeightsError::UnsupportedType {
                tensor: name.to_owned(),
                ggml_type: other,
                role: "dense linear projection",
            }),
        }
    }

    fn inspect_streamed_routed_3d(
        &self,
        name: &str,
        num_experts: usize,
        out_features: usize,
        in_features: usize,
    ) -> Result<GgmlMoeTensorDiskSpan, DeepSeekV4WeightsError> {
        let entry = self.req_backbone_tensor(name)?;
        if entry.info.dims != [in_features as u64, out_features as u64, num_experts as u64] {
            return Err(DeepSeekV4WeightsError::ShapeMismatch {
                tensor: name.to_owned(),
                expected: vec![in_features as u64, out_features as u64, num_experts as u64],
                actual: entry.info.dims.clone(),
            });
        }
        let format = match entry.info.ggml_type {
            GgmlType::Iq1S => GgmlMoeFormat::Iq1S,
            GgmlType::Iq1M => GgmlMoeFormat::Iq1M,
            GgmlType::Iq2Xxs => GgmlMoeFormat::Iq2Xxs,
            GgmlType::Iq2Xs => GgmlMoeFormat::Iq2Xs,
            GgmlType::Iq2S => GgmlMoeFormat::Iq2S,
            other => {
                return Err(DeepSeekV4WeightsError::UnsupportedType {
                    tensor: name.to_owned(),
                    ggml_type: other,
                    role: "streamed routed MoE expert tensor (expected IQ1/IQ2)",
                });
            }
        };
        let row_bytes = entry.info.row_bytes()?;
        let raw_expert_bytes = row_bytes
            .checked_mul(out_features as u64)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(DeepSeekV4WeightsError::Gguf(GgufError::SizeOverflow {
                context: "streamed routed expert stride",
            }))?;
        let slot_stride_bytes = raw_expert_bytes
            .checked_add(15)
            .map(|v| v & !15usize)
            .ok_or(DeepSeekV4WeightsError::Gguf(GgufError::SizeOverflow {
                context: "streamed routed expert aligned slot stride",
            }))?;
        let row_stride_bytes = usize::try_from(row_bytes).map_err(|_| {
            DeepSeekV4WeightsError::Gguf(GgufError::SizeOverflow {
                context: "streamed routed row stride",
            })
        })?;
        Ok(GgmlMoeTensorDiskSpan {
            format,
            shard_index: entry.shard_index,
            base_file_offset: entry.info.data_offset,
            raw_expert_bytes,
            slot_stride_bytes,
            row_stride_bytes,
        })
    }

    fn bind_routed_3d(
        &self,
        name: &str,
        num_experts: usize,
        out_features: usize,
        in_features: usize,
    ) -> Result<RoutedExpertWeight, DeepSeekV4WeightsError> {
        let entry = self.req_backbone_tensor(name)?;
        if entry.info.dims != [in_features as u64, out_features as u64, num_experts as u64] {
            return Err(DeepSeekV4WeightsError::ShapeMismatch {
                tensor: name.to_owned(),
                expected: vec![in_features as u64, out_features as u64, num_experts as u64],
                actual: entry.info.dims.clone(),
            });
        }
        let row_bytes = entry.info.row_bytes()?;
        let expert_stride_bytes =
            row_bytes
                .checked_mul(out_features as u64)
                .ok_or(DeepSeekV4WeightsError::Gguf(GgufError::SizeOverflow {
                    context: "routed expert stride",
                }))?;
        let row_stride_bytes = usize::try_from(row_bytes).map_err(|_| {
            DeepSeekV4WeightsError::Gguf(GgufError::SizeOverflow {
                context: "routed row stride",
            })
        })?;
        let moe_fmt = match entry.info.ggml_type {
            GgmlType::Iq1S => Some(GgmlMoeFormat::Iq1S),
            GgmlType::Iq1M => Some(GgmlMoeFormat::Iq1M),
            GgmlType::Iq2Xxs => Some(GgmlMoeFormat::Iq2Xxs),
            GgmlType::Iq2Xs => Some(GgmlMoeFormat::Iq2Xs),
            GgmlType::Iq2S => Some(GgmlMoeFormat::Iq2S),
            _ => None,
        };
        if let Some(format) = moe_fmt {
            return Ok(RoutedExpertWeight::GgmlIq {
                format,
                shard_index: entry.shard_index,
                byte_offset: entry.info.data_offset,
                expert_stride_bytes,
                row_stride_bytes,
            });
        }
        match entry.info.ggml_type {
            GgmlType::Q8_0 | GgmlType::Q5_K | GgmlType::F32 | GgmlType::Bf16 => {
                Ok(RoutedExpertWeight::DenseFallback {
                    ggml_type: entry.info.ggml_type,
                    shard_index: entry.shard_index,
                    byte_offset: entry.info.data_offset,
                    expert_stride_bytes,
                    out_features,
                    in_features,
                })
            }
            other => Err(DeepSeekV4WeightsError::UnsupportedType {
                tensor: name.to_owned(),
                ggml_type: other,
                role: "routed MoE expert tensor",
            }),
        }
    }
}

/// CPU dequantizer for tiny dense matrices (`indexer.proj.weight` pre-scaling).
fn dequant_dense_matrix_to_f32(
    name: &str,
    ggml_type: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, DeepSeekV4WeightsError> {
    let mut out = vec![0.0f32; rows * cols];
    match ggml_type {
        GgmlType::F32 => {
            for (dst, &chunk) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(chunk);
            }
        }
        GgmlType::F16 => {
            for (dst, &chunk) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *dst = f16_to_f32(u16::from_le_bytes(chunk));
            }
        }
        GgmlType::Bf16 => {
            for (dst, &chunk) in out.iter_mut().zip(raw.as_chunks::<2>().0) {
                *dst = f32::from_bits(u32::from(u16::from_le_bytes(chunk)) << 16);
            }
        }
        GgmlType::Q8_0 => {
            let nblk = (rows * cols) / 32;
            for b in 0..nblk {
                let blk = &raw[b * 34..(b + 1) * 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..32 {
                    out[b * 32 + j] = d * f32::from(blk[2 + j] as i8);
                }
            }
        }
        GgmlType::Q5_K => {
            let nblk = (rows * cols) / 256;
            for b in 0..nblk {
                let blk = &raw[b * 176..(b + 1) * 176];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut is = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * f32::from(sc1);
                    let min1 = dmin * f32::from(m1);
                    let d2 = d * f32::from(sc2);
                    let min2 = dmin * f32::from(m2);
                    let q_slice = &qs[j * 32..(j + 1) * 32];
                    for l in 0..32 {
                        let q_lo = (q_slice[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let q_hi = (q_slice[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        out[b * 256 + j * 64 + l] = d1 * f32::from(q_lo) - min1;
                        out[b * 256 + j * 64 + 32 + l] = d2 * f32::from(q_hi) - min2;
                    }
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        other => {
            return Err(DeepSeekV4WeightsError::UnsupportedType {
                tensor: name.to_owned(),
                ggml_type: other,
                role: "indexer.proj weight",
            })
        }
    }
    Ok(out)
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}
