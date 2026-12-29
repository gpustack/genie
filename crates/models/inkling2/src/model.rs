//! Metal GPU executor for `Inkling2Loop` (`thinkingmachines/Inkling-2-Mini`).
//!
//! Executes all virtual layers (`24` physical -> `48` virtual via `[6..18) x 3`
//! Rank-64 loop controllers) in **Virtual-Layer-First** order for prefill
//! (`T > 8`, 4-bucket `{128, 64, 32, 16}` Grouped MoE GEMM reading each expert
//! weight once per virtual visit) and **Indirect Grouped MoE GEMV** for decode
//! (`M = 1`) and small-batch speculative verification (`M <= 16`).

use std::cell::RefCell;
use std::collections::VecDeque;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use blocks::attn_res::AttnResError;
use blocks::looped::{LoopError, LoopSchedule};
use blocks::moe::{MoeActivation, MoeError, MoeRouterConfig};
use blocks::shortconv::{ShortConvError, DEFAULT_SPEC_CAPACITY};
use blocks::swa::{SwaError, SwaWindowConfig};
use blocks::{
    plan_moe_residency_context_first, visit_weights_from_schedule, ContextFirstResidencyInputs,
    ExpertResidencyMode, ExpertResidencyPolicy, LayerExpertSpec, MoeCacheError, MoeLayerCache,
    StepPhase, UmaResidencyPlan,
};
pub use blocks::{
    ExpertHotsetProfile, ExpertHotsetTracker, LayerHotset, EXPERT_HOTSET_FILENAME,
    EXPERT_HOTSET_SAVE_INTERVAL, EXPERT_HOTSET_VERSION, MIN_EXPERT_HOTSET_TOKENS,
};
#[cfg(all(test, feature = "device-tests"))]
use metal::io::PreadTransport;
use metal::io::{
    AnyIoTransport, ExpertIoTransport, IoBatchOp, IoError, IoSubmission, IoWaitFence, ShardReadSpan,
};
use metal::kv_pool::{KvFormat, KvPagePool, KvPoolLayout, PhysicalPage, DEFAULT_KV_PAGE_SIZE};
use metal::nn::draft_select_tree::DRAFT_SELECT_MAX_WIDTH;
use metal::nn::loop_ops::{
    encode_bf16_matmul_f32, encode_bf16_matmul_f32_mma, encode_bf16_matmul_row_f32,
    encode_copy_f32, encode_logit_softcap, encode_loop_controller_apply,
    encode_loop_controller_mix, encode_loop_rms_concat, encode_moe_route_topk,
    encode_q4_matmul_row_f32, encode_shortconv, encode_shortconv_batched,
    encode_shortconv_residual, encode_split_rows_5way_f32, required_loop_ops_kernels,
    MoeActivationKind, MoeExpertWeights, MoeGroupedWorkspace, MoeScoringKind,
    RelPosAttnSplitScratch, RelPosBiasLaunch, RelPosPagedAttentionLaunch, RelPosPagedLaneSlice,
    ShortConvLaneSlice, ShortConvLaunch, ATTN_RES_SPLIT_SCRATCH_FLOATS_PER_ROW,
    MAX_ATTN_RES_STATES, MAX_BATCHED_STATE_LANES, MAX_LOOP_CTRL_RANK, MAX_MOE_INDIRECT_GEMV_TOKENS,
    MAX_SHORTCONV_BATCHED_ROWS,
};
use metal::nn::moe::{
    encode_attn_res_mix_bf16_blocks_with_scratch, encode_attn_res_mix_f32_with_optional_rmsnorm,
    encode_copy_bf16_unpadded, encode_copy_f32_to_bf16_unpadded, encode_kv_prep_paged_batched_fmt,
    encode_loop_controllers_bf16_batched_with_f16_down, encode_moe_bucketed_gemm_tensor_w4a8_wave,
    encode_moe_bucketed_gemm_tensor_w4a8_with_epilogue,
    encode_moe_bucketed_gemm_tensor_wave_with_options,
    encode_moe_bucketed_gemm_tensor_with_options, encode_moe_bucketed_gemm_wave,
    encode_moe_bucketed_gemm_with_epilogue, encode_moe_combine_canonical, encode_moe_combine_rows,
    encode_moe_combine_rows_canonical, encode_moe_indirect_gemv_wave,
    encode_moe_indirect_gemv_with_epilogue, encode_q6_matmul_tensor_f16_fast_typed,
    encode_q6_matmul_tensor_split5_f16_fast, encode_q8_matmul_tensor_f16_fast_typed,
    encode_relpos_paged_attention_mma_gqa_bq8_batched_fmt,
    encode_relpos_paged_attention_mma_hd128_fmt,
    encode_relpos_paged_attention_split_batched_fmt_t16_opt,
    encode_relpos_paged_attention_split_fmt,
    encode_relpos_paged_attention_tensor_hd128_fmt_with_scratch, encode_rmsnorm_batched,
    encode_shortconv_compact_tree, encode_shortconv_kv_pair_batched,
    encode_shortconv_kv_pair_tree_batched, encode_shortconv_tree_batched,
    try_encode_shortconv_kv_pair_tree_kv_prep_paged_b4, MoeCombineEpilogue,
    MoeTensorDispatchOptions, EXTRA_SMALL_M_KERNELS,
};
use metal::nn::moe_pool::{
    MoeLayerSlotPool, MoeSlotPool, MoeSlotPrecision, MoeSlotWriteTarget, MoeSplitExpertOffsets,
    MoeSplitStagingBuffer, MoeStreamWorkspace,
};
use metal::nn::relpos_attention_split::{
    encode_pack_relpos_gpu_tree_inputs, encode_relpos_paged_int8_tensor_gqa_split_batched_t16_opt,
    encode_relpos_paged_int8_tensor_gqa_split_t16_opt, RelPosGpuTreePackBuffers,
    RelPosGpuTreePackLane, ATTN_RELPOS_INT8_SPLIT_REDUCE_HD128_KERNEL,
    MOE_W13_Q4_IDX_TENSOR_SK4_M16_KERNEL, RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS,
};
use metal::nn::relpos_prefill::{MoeTensorPrefillScratch, MAX_RELPOS_FLASH_DIM};
use metal::nn::{
    encode_bf16_f16a_matmul_tensor_f16, encode_bf16_matmul_bfloat_mma,
    encode_bf16_matmul_tensor_strided, encode_embed_gather, encode_f32_to_bf16_into,
    encode_f32_to_f16_into, encode_f32_to_i8_g64_into, encode_kv_compact_tree_paged,
    encode_linear_typed, encode_q4_matmul_mma_half, encode_q4_matmul_tensor_f16,
    encode_q4_matmul_tensor_w4a8_i8, encode_q5_matmul_row, encode_q6_matmul_row,
    encode_q8_matmul_row, encode_rmsnorm, q4_tensor_padded_rows, w4a8_codes_bytes,
    w4a8_scales_bytes, ActivationFormat, Buffer, DeferredCommit, Device, EmbedWeight, Encoder,
    F32Act, GpuError, HalfMmaMatmulShape, LinearInput, LinearParams, LinearScratch, LinearWeight,
    RawBf16Act, RawF16Act, TensorMatmulShape, W4A8Int8Act,
};

use crate::config::{ConfigError, Inkling2Config, Inkling2VisionConfig};
use crate::vision::{
    Inkling2VisionTower, PreparedInklingImage, VisionError, INKLING_VISION_KERNELS,
};
use crate::weights::{
    ControllerLinearSet, Dtype, ExpertLinear3d, ExpertW13Spans, ExpertWeightSpans, Inkling2Weights,
    LayerExpertDiskIndex, LayerInputNorm, LayerKvShortConv, Linear2d, MappedLayerControllers,
    QuantBits, TensorMeta, WeightsError, QUANT_GROUP,
};

/// Recommended `ShortConv` speculative ring capacity (`36` slots -> `ring_slots = 40` on `K = 4`)
/// supporting up to `32`-node branching verify trees without wrapping past committed lag state.
pub const SCONV_TREE_SPEC_CAPACITY: usize = 36;

/// Errors produced during `Inkling2Model` GPU initialization, forward execution, or rollback.
#[derive(Debug)]
pub enum ModelError {
    /// Model configuration is invalid.
    Config(ConfigError),
    /// Checkpoint weights failed to map or load.
    Weights(WeightsError),
    /// Loop schedule or controller validation failure.
    Loop(LoopError),
    /// Sliding-window or global attention validation failure.
    Swa(SwaError),
    /// Sparse MoE router validation failure.
    Moe(MoeError),
    /// UMA expert residency planning or slot cache failure.
    MoeCache(MoeCacheError),
    /// Shard NVMe/host streaming I/O failure.
    Io(IoError),
    /// Short-convolution ring validation or rollback failure.
    ShortConv(ShortConvError),
    /// Block depth attention residual validation failure.
    AttnRes(AttnResError),
    /// Metal GPU allocation, pipeline, or command encoding failure.
    Gpu(GpuError),
    /// Empty token slice passed to prefill or speculative verify.
    EmptyInput,
    /// Input token ID is outside `0..vocab_size`.
    TokenOutOfVocabulary { token: u32, vocab_size: usize },
    /// Speculative rollback requested an invalid target length or mismatched snapshot.
    InvalidRollback(String),
    /// Vision encoder loading or execution failure.
    Vision(VisionError),
}

impl fmt::Display for ModelError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(e) => write!(formatter, "{e}"),
            Self::Weights(e) => write!(formatter, "{e}"),
            Self::Loop(e) => write!(formatter, "{e}"),
            Self::Swa(e) => write!(formatter, "{e}"),
            Self::Moe(e) => write!(formatter, "{e}"),
            Self::MoeCache(e) => write!(formatter, "{e}"),
            Self::Io(e) => write!(formatter, "{e}"),
            Self::ShortConv(e) => write!(formatter, "{e}"),
            Self::AttnRes(e) => write!(formatter, "{e}"),
            Self::Gpu(e) => write!(formatter, "{e}"),
            Self::EmptyInput => formatter.write_str("token batch must be non-empty"),
            Self::TokenOutOfVocabulary { token, vocab_size } => write!(
                formatter,
                "token ID {token} is out of vocabulary bounds 0..{vocab_size}"
            ),
            Self::InvalidRollback(reason) => write!(formatter, "invalid GPU rollback: {reason}"),
            Self::Vision(e) => write!(formatter, "{e}"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<VisionError> for ModelError {
    fn from(value: VisionError) -> Self {
        Self::Vision(value)
    }
}

impl From<ConfigError> for ModelError {
    fn from(value: ConfigError) -> Self {
        Self::Config(value)
    }
}

impl From<WeightsError> for ModelError {
    fn from(value: WeightsError) -> Self {
        Self::Weights(value)
    }
}

impl From<LoopError> for ModelError {
    fn from(value: LoopError) -> Self {
        Self::Loop(value)
    }
}

impl From<SwaError> for ModelError {
    fn from(value: SwaError) -> Self {
        Self::Swa(value)
    }
}

impl From<MoeError> for ModelError {
    fn from(value: MoeError) -> Self {
        Self::Moe(value)
    }
}

impl From<MoeCacheError> for ModelError {
    fn from(value: MoeCacheError) -> Self {
        Self::MoeCache(value)
    }
}

impl From<IoError> for ModelError {
    fn from(value: IoError) -> Self {
        Self::Io(value)
    }
}

impl From<ShortConvError> for ModelError {
    fn from(value: ShortConvError) -> Self {
        Self::ShortConv(value)
    }
}

impl From<AttnResError> for ModelError {
    fn from(value: AttnResError) -> Self {
        Self::AttnRes(value)
    }
}

impl From<GpuError> for ModelError {
    fn from(value: GpuError) -> Self {
        Self::Gpu(value)
    }
}

fn f32_slice_to_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

struct ShardBuffers {
    shards: Vec<Option<Buffer>>,
}

impl ShardBuffers {
    fn from_weights(device: &Device, weights: &Inkling2Weights) -> Self {
        let shards = weights
            .map_shards()
            .into_iter()
            .map(|mapped| {
                let shard = mapped?;
                let aligned_len = shard.aligned_mapping_len();
                if aligned_len == 0 {
                    return None;
                }
                let mapping = shard.mapping_clone();
                let ptr = std::ptr::NonNull::new(mapping.as_ptr() as *mut std::ffi::c_void)?;
                let slot = std::sync::Mutex::new(Some(mapping));
                device
                    .buffer_zero_copy_readonly(ptr, aligned_len, move |_, _| {
                        if let Ok(mut guard) = slot.lock() {
                            *guard = None;
                        }
                    })
                    .ok()
            })
            .collect();
        Self { shards }
    }
}

fn upload_tensor_slice_tracked(
    device: &Device,
    shards: &ShardBuffers,
    weights: &Inkling2Weights,
    meta: &TensorMeta,
    len: usize,
    alignment: usize,
) -> Result<(Buffer, bool), ModelError> {
    if len > 0 && len <= meta.byte_len {
        if let Ok(offset) = usize::try_from(meta.file_offset) {
            if alignment == 0 || offset.is_multiple_of(alignment) {
                if let Some(Some(shard_buf)) = shards.shards.get(meta.shard_index) {
                    if let Ok(view) = device.buffer_view(shard_buf, offset, len) {
                        return Ok((view, true));
                    }
                }
            }
        }
    }
    let raw = weights.read_slice(meta, 0, len)?;
    Ok((device.buffer_from_bytes(&raw)?, false))
}

fn upload_tensor_slice(
    device: &Device,
    shards: &ShardBuffers,
    weights: &Inkling2Weights,
    meta: &TensorMeta,
    len: usize,
    alignment: usize,
) -> Result<Buffer, ModelError> {
    Ok(upload_tensor_slice_tracked(device, shards, weights, meta, len, alignment)?.0)
}

fn upload_f32_tensor(
    device: &Device,
    shards: &ShardBuffers,
    weights: &Inkling2Weights,
    meta: &TensorMeta,
) -> Result<Buffer, ModelError> {
    if meta.dtype == Dtype::F32 {
        return upload_tensor_slice(device, shards, weights, meta, meta.byte_len, 16);
    }
    let vals = weights.read_f32(meta)?;
    Ok(device.buffer_from_bytes(&f32_slice_to_bytes(&vals))?)
}

fn upload_f32_broadcast_scale(
    device: &Device,
    weights: &Inkling2Weights,
    meta: &TensorMeta,
    expected_full: usize,
    expected_head: usize,
) -> Result<Buffer, ModelError> {
    let vals = weights.read_f32(meta)?;
    let expanded = if vals.len() == expected_full {
        vals
    } else if expected_head > 0
        && vals.len() == expected_head
        && expected_full.is_multiple_of(expected_head)
    {
        let heads = expected_full / expected_head;
        let mut out = Vec::with_capacity(expected_full);
        for _ in 0..heads {
            out.extend_from_slice(&vals);
        }
        out
    } else {
        return Err(WeightsError::ShapeDisagreement {
            key: meta.name.clone(),
            reason: format!(
                "expected {expected_full} or {expected_head} clip scale elements, got {}",
                vals.len()
            ),
        }
        .into());
    };
    Ok(device.buffer_from_bytes(&f32_slice_to_bytes(&expanded))?)
}

enum GpuEmbed {
    Affine {
        bits: QuantBits,
        packed: Buffer,
        scales: Buffer,
        biases: Buffer,
        vocab_size: usize,
        hidden_size: usize,
    },
    Bf16 {
        table: Buffer,
        vocab_size: usize,
        hidden_size: usize,
    },
    F32 {
        table: Buffer,
        vocab_size: usize,
        hidden_size: usize,
    },
}

impl GpuEmbed {
    fn upload(
        device: &Device,
        shards: &ShardBuffers,
        weights: &Inkling2Weights,
        linear: &Linear2d,
    ) -> Result<Self, ModelError> {
        match linear {
            Linear2d::Quantized(q) => Ok(Self::Affine {
                bits: q.bits,
                packed: upload_tensor_slice(
                    device,
                    shards,
                    weights,
                    &q.packed,
                    q.packed.byte_len,
                    16,
                )?,
                scales: upload_tensor_slice(
                    device,
                    shards,
                    weights,
                    &q.scales,
                    q.scales.byte_len,
                    4,
                )?,
                biases: upload_tensor_slice(
                    device,
                    shards,
                    weights,
                    &q.biases,
                    q.biases.byte_len,
                    4,
                )?,
                vocab_size: q.shape.0,
                hidden_size: q.shape.1,
            }),
            Linear2d::Dense { weight, shape } => {
                if weight.dtype == Dtype::Bf16 {
                    Ok(Self::Bf16 {
                        table: upload_tensor_slice(
                            device,
                            shards,
                            weights,
                            weight,
                            weight.byte_len,
                            16,
                        )?,
                        vocab_size: shape.0,
                        hidden_size: shape.1,
                    })
                } else {
                    Ok(Self::F32 {
                        table: upload_f32_tensor(device, shards, weights, weight)?,
                        vocab_size: shape.0,
                        hidden_size: shape.1,
                    })
                }
            }
        }
    }

    const fn vocab_size(&self) -> usize {
        match self {
            Self::Affine { vocab_size, .. }
            | Self::Bf16 { vocab_size, .. }
            | Self::F32 { vocab_size, .. } => *vocab_size,
        }
    }

    const fn hidden_size(&self) -> usize {
        match self {
            Self::Affine { hidden_size, .. }
            | Self::Bf16 { hidden_size, .. }
            | Self::F32 { hidden_size, .. } => *hidden_size,
        }
    }

    fn resident_bytes(&self) -> usize {
        match self {
            Self::Affine {
                packed,
                scales,
                biases,
                ..
            } => packed.len() + scales.len() + biases.len(),
            Self::Bf16 { table, .. } | Self::F32 { table, .. } => table.len(),
        }
    }

    fn encode(
        &self,
        encoder: &Encoder<'_>,
        batch: usize,
        tokens: &Buffer,
        out: &Buffer,
    ) -> Result<(), GpuError> {
        let (vocab_size, hidden_size, weight) = match self {
            Self::Affine {
                bits,
                packed,
                scales,
                biases,
                vocab_size,
                hidden_size,
            } => {
                let w = match bits {
                    QuantBits::Q4 => EmbedWeight::Q4G64 {
                        packed,
                        scales,
                        biases,
                    },
                    QuantBits::Q5 => EmbedWeight::Q5G64 {
                        packed,
                        scales,
                        biases,
                    },
                    QuantBits::Q6 => EmbedWeight::Q6G64 {
                        packed,
                        scales,
                        biases,
                    },
                    QuantBits::Q8 => EmbedWeight::Q8G64 {
                        packed,
                        scales,
                        biases,
                    },
                };
                (*vocab_size, *hidden_size, w)
            }
            Self::Bf16 {
                table,
                vocab_size,
                hidden_size,
            } => (*vocab_size, *hidden_size, EmbedWeight::Bf16 { table }),
            Self::F32 {
                table,
                vocab_size,
                hidden_size,
            } => (*vocab_size, *hidden_size, EmbedWeight::F32 { table }),
        };
        encode_embed_gather(encoder, batch, vocab_size, hidden_size, weight, tokens, out)?;
        Ok(())
    }
}

#[derive(Clone)]
struct DualActivationScratch<'a> {
    x_half: &'a Buffer,
    x_bf16: &'a Buffer,
    x_i8_codes: &'a Buffer,
    x_i8_scales: &'a Buffer,
    x_half_act: Option<RawF16Act>,
    x_bf16_act: Option<RawBf16Act>,
    x_i8_act: Option<W4A8Int8Act>,
    allow_f16_prefill: bool,
    allow_w4a8: bool,
}

impl<'a> DualActivationScratch<'a> {
    const fn fresh(
        x_half: &'a Buffer,
        x_bf16: &'a Buffer,
        x_i8_codes: &'a Buffer,
        x_i8_scales: &'a Buffer,
        activation_format: ActivationFormat,
    ) -> Self {
        Self {
            x_half,
            x_bf16,
            x_i8_codes,
            x_i8_scales,
            x_half_act: None,
            x_bf16_act: None,
            x_i8_act: None,
            allow_f16_prefill: activation_format.uses_bf16_prefill(),
            allow_w4a8: activation_format.uses_w4a8_prefill(),
        }
    }

    const fn reset_ready(&self) -> Self {
        Self {
            x_half: self.x_half,
            x_bf16: self.x_bf16,
            x_i8_codes: self.x_i8_codes,
            x_i8_scales: self.x_i8_scales,
            x_half_act: None,
            x_bf16_act: None,
            x_i8_act: None,
            allow_f16_prefill: self.allow_f16_prefill,
            allow_w4a8: self.allow_w4a8,
        }
    }

    fn resolve_half_act(
        &self,
        encoder: &Encoder<'_>,
        x: &Buffer,
        rows: usize,
        cols: usize,
    ) -> Result<RawF16Act, GpuError> {
        if let Some(act) = &self.x_half_act {
            if act.rows() == rows && act.cols() == cols {
                return Ok(act.clone());
            }
        }
        encode_f32_to_f16_into(encoder, x, self.x_half, rows, cols)
    }

    fn ensure_half_act(
        &mut self,
        encoder: &Encoder<'_>,
        x: &Buffer,
        rows: usize,
        cols: usize,
    ) -> Result<&RawF16Act, GpuError> {
        let needs_populate = !matches!(
            &self.x_half_act,
            Some(act) if act.rows() == rows && act.cols() == cols
        );
        if needs_populate {
            self.x_half_act = Some(encode_f32_to_f16_into(encoder, x, self.x_half, rows, cols)?);
        }
        Ok(self.x_half_act.as_ref().expect("populated x_half_act"))
    }

    fn resolve_bf16_act(
        &self,
        encoder: &Encoder<'_>,
        x: &Buffer,
        rows: usize,
        cols: usize,
    ) -> Result<RawBf16Act, GpuError> {
        if let Some(act) = &self.x_bf16_act {
            if act.rows() == rows && act.cols() == cols {
                return Ok(act.clone());
            }
        }
        encode_f32_to_bf16_into(encoder, x, self.x_bf16, rows, cols)
    }

    fn ensure_bf16_act(
        &mut self,
        encoder: &Encoder<'_>,
        x: &Buffer,
        rows: usize,
        cols: usize,
    ) -> Result<&RawBf16Act, GpuError> {
        let needs_populate = !matches!(
            &self.x_bf16_act,
            Some(act) if act.rows() == rows && act.cols() == cols
        );
        if needs_populate {
            self.x_bf16_act = Some(encode_f32_to_bf16_into(
                encoder,
                x,
                self.x_bf16,
                rows,
                cols,
            )?);
        }
        Ok(self.x_bf16_act.as_ref().expect("populated x_bf16_act"))
    }

    fn resolve_i8_act(
        &self,
        encoder: &Encoder<'_>,
        x: &Buffer,
        rows: usize,
        cols: usize,
    ) -> Result<W4A8Int8Act, GpuError> {
        if let Some(act) = &self.x_i8_act {
            if act.rows() == rows && act.cols() == cols {
                return Ok(act.clone());
            }
        }
        encode_f32_to_i8_g64_into(encoder, rows, cols, x, self.x_i8_codes, self.x_i8_scales)
    }

    fn ensure_i8_act(
        &mut self,
        encoder: &Encoder<'_>,
        x: &Buffer,
        rows: usize,
        cols: usize,
    ) -> Result<&W4A8Int8Act, GpuError> {
        let needs_populate = !matches!(
            &self.x_i8_act,
            Some(act) if act.rows() == rows && act.cols() == cols
        );
        if needs_populate {
            self.x_i8_act = Some(encode_f32_to_i8_g64_into(
                encoder,
                rows,
                cols,
                x,
                self.x_i8_codes,
                self.x_i8_scales,
            )?);
        }
        Ok(self.x_i8_act.as_ref().expect("populated x_i8_act"))
    }
}

enum GpuLinear2d {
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

impl GpuLinear2d {
    fn upload(
        device: &Device,
        shards: &ShardBuffers,
        weights: &Inkling2Weights,
        linear: &Linear2d,
        truncate_out: Option<usize>,
    ) -> Result<Self, ModelError> {
        match linear {
            Linear2d::Quantized(q) => {
                let out_f = truncate_out.unwrap_or(q.shape.0).min(q.shape.0);
                let in_f = q.shape.1;
                let p_bytes = out_f * q.bits.packed_words(in_f) * 4;
                let sb_bytes = out_f * (in_f / QUANT_GROUP) * 2;
                Ok(Self::Affine {
                    bits: q.bits,
                    packed: upload_tensor_slice(device, shards, weights, &q.packed, p_bytes, 16)?,
                    scales: upload_tensor_slice(device, shards, weights, &q.scales, sb_bytes, 4)?,
                    biases: upload_tensor_slice(device, shards, weights, &q.biases, sb_bytes, 4)?,
                    out_features: out_f,
                    in_features: in_f,
                })
            }
            Linear2d::Dense { weight, shape } => {
                let out_f = truncate_out.unwrap_or(shape.0).min(shape.0);
                let in_f = shape.1;
                if weight.dtype == Dtype::Bf16 {
                    Ok(Self::Bf16 {
                        weight: upload_tensor_slice(
                            device,
                            shards,
                            weights,
                            weight,
                            out_f * in_f * 2,
                            16,
                        )?,
                        out_features: out_f,
                        in_features: in_f,
                    })
                } else if weight.dtype == Dtype::F32 {
                    Ok(Self::F32 {
                        weight: upload_tensor_slice(
                            device,
                            shards,
                            weights,
                            weight,
                            out_f * in_f * 4,
                            16,
                        )?,
                        out_features: out_f,
                        in_features: in_f,
                    })
                } else {
                    let mut vals = weights.read_f32(weight)?;
                    vals.truncate(out_f * in_f);
                    Ok(Self::F32 {
                        weight: device.buffer_from_bytes(&f32_slice_to_bytes(&vals))?,
                        out_features: out_f,
                        in_features: in_f,
                    })
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn upload_stacked_qrgkv(
        device: &Device,
        shards: &ShardBuffers,
        weights: &Inkling2Weights,
        wq_lin: &Linear2d,
        wr_lin: &Linear2d,
        wgate_lin: &Linear2d,
        wk_lin: &Linear2d,
        wv_lin: &Linear2d,
    ) -> Result<(Self, Self, Self, Self, Self, Option<Self>, Option<Self>), ModelError> {
        if let (
            Linear2d::Quantized(qq),
            Linear2d::Quantized(qr),
            Linear2d::Quantized(qg),
            Linear2d::Quantized(qk),
            Linear2d::Quantized(qv),
        ) = (wq_lin, wr_lin, wgate_lin, wk_lin, wv_lin)
        {
            let bits = qq.bits;
            let in_f = qq.shape.1;
            let same_fmt = qr.bits == bits
                && qg.bits == bits
                && qk.bits == bits
                && qv.bits == bits
                && qr.shape.1 == in_f
                && qg.shape.1 == in_f
                && qk.shape.1 == in_f
                && qv.shape.1 == in_f;
            if same_fmt {
                let rows = [qq.shape.0, qr.shape.0, qg.shape.0, qk.shape.0, qv.shape.0];
                let p_row_bytes = bits.packed_words(in_f) * 4;
                let sb_row_bytes = (in_f / QUANT_GROUP) * 2;
                let mut row_offs = [0usize; 6];
                for i in 0..5 {
                    row_offs[i + 1] = row_offs[i] + rows[i];
                }
                // Metal buffer binding offsets require 256-byte alignment on macOS GPUs.
                let aligned = row_offs.iter().all(|&ro| {
                    (ro * p_row_bytes).is_multiple_of(256)
                        && (ro * sb_row_bytes).is_multiple_of(256)
                });
                if aligned {
                    let tot_rows = row_offs[5];
                    let mut p_all = Vec::with_capacity(tot_rows * p_row_bytes);
                    let mut s_all = Vec::with_capacity(tot_rows * sb_row_bytes);
                    let mut b_all = Vec::with_capacity(tot_rows * sb_row_bytes);
                    for q in [qq, qr, qg, qk, qv] {
                        let r = q.shape.0;
                        p_all.extend_from_slice(&weights.read_slice(
                            &q.packed,
                            0,
                            r * p_row_bytes,
                        )?);
                        s_all.extend_from_slice(&weights.read_slice(
                            &q.scales,
                            0,
                            r * sb_row_bytes,
                        )?);
                        b_all.extend_from_slice(&weights.read_slice(
                            &q.biases,
                            0,
                            r * sb_row_bytes,
                        )?);
                    }
                    let packed_buf = device.buffer_from_bytes(&p_all)?;
                    let scales_buf = device.buffer_from_bytes(&s_all)?;
                    let biases_buf = device.buffer_from_bytes(&b_all)?;
                    let slice_lin = |r_start: usize, r_len: usize| -> Result<Self, ModelError> {
                        Ok(Self::Affine {
                            bits,
                            packed: packed_buf
                                .byte_slice(r_start * p_row_bytes, r_len * p_row_bytes)?,
                            scales: scales_buf
                                .byte_slice(r_start * sb_row_bytes, r_len * sb_row_bytes)?,
                            biases: biases_buf
                                .byte_slice(r_start * sb_row_bytes, r_len * sb_row_bytes)?,
                            out_features: r_len,
                            in_features: in_f,
                        })
                    };
                    let wq = slice_lin(row_offs[0], rows[0])?;
                    let wr = slice_lin(row_offs[1], rows[1])?;
                    let wgate = slice_lin(row_offs[2], rows[2])?;
                    let wk = slice_lin(row_offs[3], rows[3])?;
                    let wv = slice_lin(row_offs[4], rows[4])?;
                    let wqrg = slice_lin(0, row_offs[3])?;
                    let wqrgkv = slice_lin(0, row_offs[5])?;
                    return Ok((wq, wk, wv, wr, wgate, Some(wqrg), Some(wqrgkv)));
                }
            }
        }
        Ok((
            Self::upload(device, shards, weights, wq_lin, None)?,
            Self::upload(device, shards, weights, wk_lin, None)?,
            Self::upload(device, shards, weights, wv_lin, None)?,
            Self::upload(device, shards, weights, wr_lin, None)?,
            Self::upload(device, shards, weights, wgate_lin, None)?,
            None,
            None,
        ))
    }

    fn uses_w4a8_tensor(&self, device: &Device, rows: usize, allow_w4a8: bool) -> bool {
        if !allow_w4a8 || rows <= 64 || !device.supports_w4a8_tensor_matmul() {
            return false;
        }
        match self {
            Self::Affine {
                bits: QuantBits::Q4,
                out_features,
                in_features,
                ..
            } => *out_features >= 64 && *in_features >= 512 && in_features.is_multiple_of(64),
            _ => false,
        }
    }

    fn bf16_f16a_has_occupancy(rows: usize, out_features: usize) -> bool {
        rows > 32 || (rows > 16 && out_features >= 64)
    }

    fn uses_f16_tensor(
        &self,
        device: &Device,
        rows: usize,
        scratch: &DualActivationScratch<'_>,
    ) -> bool {
        if !scratch.allow_f16_prefill || self.uses_w4a8_tensor(device, rows, scratch.allow_w4a8) {
            return false;
        }
        match self {
            Self::Affine {
                bits, out_features, ..
            } if *out_features >= 64 => match bits {
                QuantBits::Q4 => rows > 8 && device.supports_tensor_matmul(),
                QuantBits::Q5 => rows > 8 && device.supports_q5_tensor_matmul(),
                QuantBits::Q6 => rows >= 2 && device.supports_q6_tensor_matmul(),
                QuantBits::Q8 => rows > 8 && device.supports_q8_tensor_matmul(),
            },
            Self::Bf16 {
                out_features,
                in_features,
                ..
            } if *out_features >= 16 && *out_features <= 128 && *in_features > 128 => {
                Self::bf16_f16a_has_occupancy(rows, *out_features)
                    && device.supports_bf16_f16a_tensor_matmul()
            }
            _ => false,
        }
    }

    fn try_encode_q6_split5(
        &self,
        encoder: &Encoder<'_>,
        rows: usize,
        x: &Buffer,
        scratch: &mut DualActivationScratch<'_>,
        outputs: &[(&Buffer, usize)],
    ) -> Result<bool, GpuError> {
        if outputs.is_empty() || outputs.len() > 5 {
            return Ok(false);
        }
        let Self::Affine {
            bits: QuantBits::Q6,
            packed,
            scales,
            biases,
            out_features,
            in_features,
        } = self
        else {
            return Ok(false);
        };
        let dev = encoder.device();
        if !dev.supports_q6_tensor_matmul() {
            return Ok(false);
        }
        if rows < 2
            || !scratch.allow_f16_prefill
            || !outputs.iter().all(|&(_, w)| w > 0 && w.is_multiple_of(64))
        {
            return Ok(false);
        }
        let shape = TensorMatmulShape::new(rows, *out_features, *in_features)?;
        let half_act = scratch.ensure_half_act(encoder, x, rows, *in_features)?;
        encode_q6_matmul_tensor_split5_f16_fast(
            encoder,
            shape,
            half_act.buf(),
            packed,
            scales,
            biases,
            outputs,
        )?;
        Ok(true)
    }

    fn uses_bf16_tensor(
        &self,
        device: &Device,
        rows: usize,
        scratch: &DualActivationScratch<'_>,
    ) -> bool {
        if !scratch.allow_f16_prefill {
            return false;
        }
        match self {
            Self::Bf16 {
                out_features,
                in_features,
                ..
            } if *out_features > 128 && *in_features > 128 => {
                rows > 16 && device.supports_bf16_tensor_matmul()
            }
            _ => false,
        }
    }

    fn encode_with_scratch(
        &self,
        encoder: &Encoder<'_>,
        rows: usize,
        x: &Buffer,
        out: &Buffer,
        scratch: Option<&DualActivationScratch<'_>>,
    ) -> Result<(), GpuError> {
        let dev = encoder.device();
        match self {
            Self::Affine {
                bits,
                packed,
                scales,
                biases,
                out_features,
                in_features,
            } => {
                let bufs = [x, packed, scales, biases, out];
                match bits {
                    QuantBits::Q4 => {
                        if rows <= 8 || *out_features < 64 {
                            encode_q4_matmul_row_f32(
                                encoder,
                                rows,
                                *out_features,
                                *in_features,
                                bufs,
                            )
                        } else if let Some(sc) =
                            scratch.filter(|sc| self.uses_w4a8_tensor(dev, rows, sc.allow_w4a8))
                        {
                            let shape = TensorMatmulShape::new(rows, *out_features, *in_features)?;
                            let i8_act = sc.resolve_i8_act(encoder, x, rows, *in_features)?;
                            encode_q4_matmul_tensor_w4a8_i8(
                                encoder,
                                shape,
                                i8_act.codes(),
                                i8_act.scales(),
                                packed,
                                scales,
                                biases,
                                out,
                            )
                        } else if dev.supports_tensor_matmul() {
                            if let Some(sc) = scratch.filter(|sc| sc.allow_f16_prefill) {
                                let shape =
                                    TensorMatmulShape::new(rows, *out_features, *in_features)?;
                                let half_act =
                                    sc.resolve_half_act(encoder, x, rows, *in_features)?;
                                let x_half = half_act
                                    .require_zero_padded_rows(q4_tensor_padded_rows(rows))?;
                                encode_q4_matmul_tensor_f16(
                                    encoder, shape, x_half, packed, scales, biases, out,
                                )
                            } else if dev.supports_half_mma()
                                && scratch.is_none_or(|sc| sc.allow_f16_prefill)
                            {
                                let shape =
                                    HalfMmaMatmulShape::new(rows, *out_features, *in_features)?;
                                encode_q4_matmul_mma_half(
                                    encoder, shape, x, packed, scales, biases, out,
                                )
                            } else {
                                encode_q4_matmul_row_f32(
                                    encoder,
                                    rows,
                                    *out_features,
                                    *in_features,
                                    bufs,
                                )
                            }
                        } else if dev.supports_half_mma()
                            && scratch.is_none_or(|sc| sc.allow_f16_prefill)
                        {
                            let shape = HalfMmaMatmulShape::new(rows, *out_features, *in_features)?;
                            encode_q4_matmul_mma_half(
                                encoder, shape, x, packed, scales, biases, out,
                            )
                        } else {
                            encode_q4_matmul_row_f32(
                                encoder,
                                rows,
                                *out_features,
                                *in_features,
                                bufs,
                            )
                        }
                    }
                    QuantBits::Q5 => {
                        if *out_features < 64 {
                            encode_q5_matmul_row(encoder, rows, *out_features, *in_features, bufs)
                        } else {
                            let input =
                                match scratch.and_then(|s| s.x_half_act.as_ref()).filter(|act| {
                                    act.rows() == rows
                                        && act.cols() == *in_features
                                        && rows > 8
                                        && dev.supports_q5_tensor_matmul()
                                }) {
                                    Some(act) => LinearInput::RawF16(act.clone()),
                                    None => LinearInput::F32(F32Act::new(
                                        x.clone(),
                                        rows,
                                        *in_features,
                                    )?),
                                };
                            let disp_scratch =
                                LinearScratch::new().with_activation(scratch.map(|s| s.x_half));
                            encode_linear_typed(
                                encoder,
                                LinearParams::f32_out(rows, *out_features, *in_features),
                                input,
                                LinearWeight::Q5G64 {
                                    packed,
                                    scales,
                                    biases,
                                },
                                out,
                                disp_scratch,
                            )?;
                            Ok(())
                        }
                    }
                    QuantBits::Q6 => {
                        if *out_features < 64 {
                            encode_q6_matmul_row(encoder, rows, *out_features, *in_features, bufs)
                        } else if rows >= 2 && dev.supports_q6_tensor_matmul() {
                            if let Some(sc) = scratch.filter(|sc| sc.allow_f16_prefill) {
                                let half_act =
                                    sc.resolve_half_act(encoder, x, rows, *in_features)?;
                                encode_q6_matmul_tensor_f16_fast_typed(
                                    encoder,
                                    *out_features,
                                    &half_act,
                                    packed,
                                    scales,
                                    biases,
                                    out,
                                )
                            } else {
                                let input = match scratch
                                    .and_then(|s| s.x_half_act.as_ref())
                                    .filter(|act| act.rows() == rows && act.cols() == *in_features)
                                {
                                    Some(act) => LinearInput::RawF16(act.clone()),
                                    None => LinearInput::F32(F32Act::new(
                                        x.clone(),
                                        rows,
                                        *in_features,
                                    )?),
                                };
                                let disp_scratch =
                                    LinearScratch::new().with_activation(scratch.map(|s| s.x_half));
                                encode_linear_typed(
                                    encoder,
                                    LinearParams::f32_out(rows, *out_features, *in_features),
                                    input,
                                    LinearWeight::Q6G64 {
                                        packed,
                                        scales,
                                        biases,
                                    },
                                    out,
                                    disp_scratch,
                                )?;
                                Ok(())
                            }
                        } else {
                            let disp_scratch =
                                LinearScratch::new().with_activation(scratch.map(|s| s.x_half));
                            encode_linear_typed(
                                encoder,
                                LinearParams::f32_out(rows, *out_features, *in_features),
                                F32Act::new(x.clone(), rows, *in_features)?.into(),
                                LinearWeight::Q6G64 {
                                    packed,
                                    scales,
                                    biases,
                                },
                                out,
                                disp_scratch,
                            )?;
                            Ok(())
                        }
                    }
                    QuantBits::Q8 => {
                        if *out_features < 64 {
                            encode_q8_matmul_row(encoder, rows, *out_features, *in_features, bufs)
                        } else if rows > 8 && dev.supports_q8_tensor_matmul() {
                            if let Some(sc) = scratch.filter(|sc| sc.allow_f16_prefill) {
                                let half_act =
                                    sc.resolve_half_act(encoder, x, rows, *in_features)?;
                                encode_q8_matmul_tensor_f16_fast_typed(
                                    encoder,
                                    *out_features,
                                    &half_act,
                                    packed,
                                    scales,
                                    biases,
                                    out,
                                )
                            } else {
                                let input = match scratch
                                    .and_then(|s| s.x_half_act.as_ref())
                                    .filter(|act| act.rows() == rows && act.cols() == *in_features)
                                {
                                    Some(act) => LinearInput::RawF16(act.clone()),
                                    None => LinearInput::F32(F32Act::new(
                                        x.clone(),
                                        rows,
                                        *in_features,
                                    )?),
                                };
                                let disp_scratch =
                                    LinearScratch::new().with_activation(scratch.map(|s| s.x_half));
                                encode_linear_typed(
                                    encoder,
                                    LinearParams::f32_out(rows, *out_features, *in_features),
                                    input,
                                    LinearWeight::Q8G64 {
                                        packed,
                                        scales,
                                        biases,
                                    },
                                    out,
                                    disp_scratch,
                                )?;
                                Ok(())
                            }
                        } else {
                            let raw_ok = (rows > 8
                                || (rows >= 2 && *in_features >= 1024 && *out_features >= 256))
                                && dev.supports_q8_tensor_matmul();
                            let input =
                                match scratch.and_then(|s| s.x_half_act.as_ref()).filter(|act| {
                                    raw_ok && act.rows() == rows && act.cols() == *in_features
                                }) {
                                    Some(act) => LinearInput::RawF16(act.clone()),
                                    None => LinearInput::F32(F32Act::new(
                                        x.clone(),
                                        rows,
                                        *in_features,
                                    )?),
                                };
                            let disp_scratch =
                                LinearScratch::new().with_activation(scratch.map(|s| s.x_half));
                            encode_linear_typed(
                                encoder,
                                LinearParams::f32_out(rows, *out_features, *in_features),
                                input,
                                LinearWeight::Q8G64 {
                                    packed,
                                    scales,
                                    biases,
                                },
                                out,
                                disp_scratch,
                            )?;
                            Ok(())
                        }
                    }
                }
            }
            Self::Bf16 {
                weight,
                out_features,
                in_features,
            } => {
                if rows <= 1 {
                    encode_bf16_matmul_row_f32(
                        encoder,
                        rows,
                        *out_features,
                        *in_features,
                        x,
                        weight,
                        out,
                    )
                } else if *out_features <= 128 || *in_features <= 128 {
                    if Self::bf16_f16a_has_occupancy(rows, *out_features)
                        && *out_features >= 16
                        && *in_features > 128
                        && dev.supports_bf16_f16a_tensor_matmul()
                    {
                        if let Some(sc) = scratch.filter(|sc| sc.allow_f16_prefill) {
                            let half_act = sc.resolve_half_act(encoder, x, rows, *in_features)?;
                            return encode_bf16_f16a_matmul_tensor_f16(
                                encoder,
                                rows,
                                *out_features,
                                *in_features,
                                half_act.buf(),
                                weight,
                                out,
                            );
                        }
                    }
                    if rows <= 32 && *out_features < 256 && *in_features >= 256 {
                        encode_bf16_matmul_row_f32(
                            encoder,
                            rows,
                            *out_features,
                            *in_features,
                            x,
                            weight,
                            out,
                        )
                    } else {
                        encode_bf16_matmul_f32_mma(
                            encoder,
                            rows,
                            *out_features,
                            *in_features,
                            x,
                            weight,
                            out,
                        )
                    }
                } else if rows <= 16
                    && in_features.is_multiple_of(32)
                    && dev.supports_bf16_bfloat_mma()
                {
                    encode_bf16_matmul_bfloat_mma(
                        encoder,
                        rows,
                        *out_features,
                        *in_features,
                        x,
                        weight,
                        out,
                    )
                } else if dev.supports_bf16_tensor_matmul() {
                    if let Some(sc) = scratch {
                        let bf16_act = sc.resolve_bf16_act(encoder, x, rows, *in_features)?;
                        let x_bf16 = bf16_act.require_zero_padded_rows(rows.div_ceil(64) * 64)?;
                        encode_bf16_matmul_tensor_strided(
                            encoder,
                            rows,
                            *out_features,
                            *in_features,
                            x_bf16,
                            weight,
                            out,
                            0,
                            *out_features,
                        )
                    } else {
                        encode_bf16_matmul_f32(
                            encoder,
                            rows,
                            *out_features,
                            *in_features,
                            x,
                            weight,
                            out,
                        )
                    }
                } else {
                    encode_bf16_matmul_f32(
                        encoder,
                        rows,
                        *out_features,
                        *in_features,
                        x,
                        weight,
                        out,
                    )
                }
            }
            Self::F32 {
                weight,
                out_features,
                in_features,
            } => {
                encode_linear_typed(
                    encoder,
                    LinearParams::f32_out(rows, *out_features, *in_features),
                    F32Act::new(x.clone(), rows, *in_features)?.into(),
                    LinearWeight::F32 { weight },
                    out,
                    LinearScratch::new(),
                )?;
                Ok(())
            }
        }
    }

    const fn out_features(&self) -> usize {
        match self {
            Self::Affine { out_features, .. }
            | Self::Bf16 { out_features, .. }
            | Self::F32 { out_features, .. } => *out_features,
        }
    }

    fn resident_bytes(&self) -> usize {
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

enum GpuExperts3d {
    Affine {
        bits: u32,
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
    SplitAffine {
        bits: u32,
        gate_packed: Buffer,
        gate_scales: Buffer,
        gate_biases: Buffer,
        up_packed: Buffer,
        up_scales: Buffer,
        up_biases: Buffer,
    },
    SplitBf16 {
        gate: Buffer,
        up: Buffer,
    },
    SplitF32 {
        gate: Buffer,
        up: Buffer,
    },
}

fn interleave_3d_bytes(
    gate: &[u8],
    up: &[u8],
    num_experts: usize,
    half_rows: usize,
    row_bytes: usize,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(gate.len() + up.len());
    let exp_bytes = half_rows * row_bytes;
    for e in 0..num_experts {
        let g_exp = &gate[e * exp_bytes..(e + 1) * exp_bytes];
        let u_exp = &up[e * exp_bytes..(e + 1) * exp_bytes];
        for r in 0..half_rows {
            let start = r * row_bytes;
            let end = start + row_bytes;
            out.extend_from_slice(&g_exp[start..end]);
            out.extend_from_slice(&u_exp[start..end]);
        }
    }
    out
}

impl GpuExperts3d {
    fn upload(
        device: &Device,
        shards: &ShardBuffers,
        weights: &Inkling2Weights,
        experts: &ExpertLinear3d,
        allow_unaligned_zero_copy: bool,
    ) -> Result<Self, ModelError> {
        let split_supported = device.supports_split_moe();
        let (packed_align, scale_align, dense_align) =
            if allow_unaligned_zero_copy && split_supported {
                (1, 1, 1)
            } else {
                (16, 4, 16)
            };
        match experts {
            ExpertLinear3d::Quantized(q) => Ok(Self::Affine {
                bits: q.bits.bits(),
                packed: upload_tensor_slice(
                    device,
                    shards,
                    weights,
                    &q.packed,
                    q.packed.byte_len,
                    packed_align,
                )?,
                scales: upload_tensor_slice(
                    device,
                    shards,
                    weights,
                    &q.scales,
                    q.scales.byte_len,
                    scale_align,
                )?,
                biases: upload_tensor_slice(
                    device,
                    shards,
                    weights,
                    &q.biases,
                    q.biases.byte_len,
                    scale_align,
                )?,
            }),
            ExpertLinear3d::Dense { weight, .. } => {
                if weight.dtype == Dtype::Bf16 {
                    Ok(Self::Bf16 {
                        weight: upload_tensor_slice(
                            device,
                            shards,
                            weights,
                            weight,
                            weight.byte_len,
                            dense_align,
                        )?,
                    })
                } else if weight.dtype == Dtype::F32 {
                    Ok(Self::F32 {
                        weight: upload_tensor_slice(
                            device,
                            shards,
                            weights,
                            weight,
                            weight.byte_len,
                            dense_align,
                        )?,
                    })
                } else {
                    Ok(Self::F32 {
                        weight: upload_f32_tensor(device, shards, weights, weight)?,
                    })
                }
            }
            ExpertLinear3d::SplitInterleaved { gate, up } => match (gate.as_ref(), up.as_ref()) {
                (ExpertLinear3d::Quantized(qg), ExpertLinear3d::Quantized(qu)) => {
                    if split_supported {
                        Ok(Self::SplitAffine {
                            bits: qg.bits.bits(),
                            gate_packed: upload_tensor_slice(
                                device,
                                shards,
                                weights,
                                &qg.packed,
                                qg.packed.byte_len,
                                1,
                            )?,
                            gate_scales: upload_tensor_slice(
                                device,
                                shards,
                                weights,
                                &qg.scales,
                                qg.scales.byte_len,
                                1,
                            )?,
                            gate_biases: upload_tensor_slice(
                                device,
                                shards,
                                weights,
                                &qg.biases,
                                qg.biases.byte_len,
                                1,
                            )?,
                            up_packed: upload_tensor_slice(
                                device,
                                shards,
                                weights,
                                &qu.packed,
                                qu.packed.byte_len,
                                1,
                            )?,
                            up_scales: upload_tensor_slice(
                                device,
                                shards,
                                weights,
                                &qu.scales,
                                qu.scales.byte_len,
                                1,
                            )?,
                            up_biases: upload_tensor_slice(
                                device,
                                shards,
                                weights,
                                &qu.biases,
                                qu.biases.byte_len,
                                1,
                            )?,
                        })
                    } else {
                        let (num_exp, half_rows, in_f) = qg.shape;
                        let p_row = qg.bits.packed_words(in_f) * 4;
                        let sb_row = (in_f / QUANT_GROUP) * 2;
                        let pg = weights.read_slice(&qg.packed, 0, qg.packed.byte_len)?;
                        let pu = weights.read_slice(&qu.packed, 0, qu.packed.byte_len)?;
                        let sg = weights.read_slice(&qg.scales, 0, qg.scales.byte_len)?;
                        let su = weights.read_slice(&qu.scales, 0, qu.scales.byte_len)?;
                        let bg = weights.read_slice(&qg.biases, 0, qg.biases.byte_len)?;
                        let bu = weights.read_slice(&qu.biases, 0, qu.biases.byte_len)?;
                        let p = interleave_3d_bytes(&pg, &pu, num_exp, half_rows, p_row);
                        let s = interleave_3d_bytes(&sg, &su, num_exp, half_rows, sb_row);
                        let b = interleave_3d_bytes(&bg, &bu, num_exp, half_rows, sb_row);
                        Ok(Self::Affine {
                            bits: qg.bits.bits(),
                            packed: device.buffer_from_bytes(&p)?,
                            scales: device.buffer_from_bytes(&s)?,
                            biases: device.buffer_from_bytes(&b)?,
                        })
                    }
                }
                (
                    ExpertLinear3d::Dense {
                        weight: wg,
                        shape: (num_exp, half_rows, in_f),
                    },
                    ExpertLinear3d::Dense { weight: wu, .. },
                ) => {
                    if split_supported {
                        if wg.dtype == Dtype::Bf16 && wu.dtype == Dtype::Bf16 {
                            Ok(Self::SplitBf16 {
                                gate: upload_tensor_slice(
                                    device,
                                    shards,
                                    weights,
                                    wg,
                                    wg.byte_len,
                                    1,
                                )?,
                                up: upload_tensor_slice(
                                    device,
                                    shards,
                                    weights,
                                    wu,
                                    wu.byte_len,
                                    1,
                                )?,
                            })
                        } else {
                            let gate_buf = if wg.dtype == Dtype::F32 {
                                upload_tensor_slice(device, shards, weights, wg, wg.byte_len, 1)?
                            } else {
                                upload_f32_tensor(device, shards, weights, wg)?
                            };
                            let up_buf = if wu.dtype == Dtype::F32 {
                                upload_tensor_slice(device, shards, weights, wu, wu.byte_len, 1)?
                            } else {
                                upload_f32_tensor(device, shards, weights, wu)?
                            };
                            Ok(Self::SplitF32 {
                                gate: gate_buf,
                                up: up_buf,
                            })
                        }
                    } else if wg.dtype == Dtype::Bf16 && wu.dtype == Dtype::Bf16 {
                        let raw_g = weights.read_slice(wg, 0, wg.byte_len)?;
                        let raw_u = weights.read_slice(wu, 0, wu.byte_len)?;
                        let raw =
                            interleave_3d_bytes(&raw_g, &raw_u, *num_exp, *half_rows, *in_f * 2);
                        Ok(Self::Bf16 {
                            weight: device.buffer_from_bytes(&raw)?,
                        })
                    } else {
                        let fg = f32_slice_to_bytes(&weights.read_f32(wg)?);
                        let fu = f32_slice_to_bytes(&weights.read_f32(wu)?);
                        let raw = interleave_3d_bytes(&fg, &fu, *num_exp, *half_rows, *in_f * 4);
                        Ok(Self::F32 {
                            weight: device.buffer_from_bytes(&raw)?,
                        })
                    }
                }
                _ => Err(WeightsError::ShapeDisagreement {
                    key: "mlp.switch_mlp.{gate_proj,up_proj}".to_string(),
                    reason: "split gate_proj and up_proj must share quantized or dense format"
                        .to_string(),
                }
                .into()),
            },
        }
    }

    fn is_affine(&self) -> bool {
        matches!(self, Self::Affine { .. } | Self::SplitAffine { .. })
    }

    fn is_q4(&self) -> bool {
        matches!(
            self,
            Self::Affine { bits: 4, .. } | Self::SplitAffine { bits: 4, .. }
        )
    }

    fn as_view(&self) -> MoeExpertWeights<'_> {
        match self {
            Self::Affine {
                bits,
                packed,
                scales,
                biases,
            } => MoeExpertWeights::Affine {
                bits: *bits,
                packed,
                scales,
                biases,
            },
            Self::Bf16 { weight } => MoeExpertWeights::Bf16 { weight },
            Self::F32 { weight } => MoeExpertWeights::F32 { weight },
            Self::SplitAffine { .. } | Self::SplitBf16 { .. } | Self::SplitF32 { .. } => {
                unreachable!("split gate/up experts must use as_w13_view")
            }
        }
    }

    fn as_w13_view(&self) -> metal::nn::moe::MoeW13Weights<'_> {
        match self {
            Self::Affine { .. } | Self::Bf16 { .. } | Self::F32 { .. } => {
                metal::nn::moe::MoeW13Weights::Interleaved(self.as_view())
            }
            Self::SplitAffine {
                bits,
                gate_packed,
                gate_scales,
                gate_biases,
                up_packed,
                up_scales,
                up_biases,
            } => metal::nn::moe::MoeW13Weights::SplitAffine {
                bits: *bits,
                gate_packed,
                gate_scales,
                gate_biases,
                up_packed,
                up_scales,
                up_biases,
            },
            Self::SplitBf16 { gate, up } => metal::nn::moe::MoeW13Weights::SplitBf16 { gate, up },
            Self::SplitF32 { gate, up } => metal::nn::moe::MoeW13Weights::SplitF32 { gate, up },
        }
    }

    fn resident_bytes(&self) -> usize {
        match self {
            Self::Affine {
                packed,
                scales,
                biases,
                ..
            } => packed.len() + scales.len() + biases.len(),
            Self::Bf16 { weight } | Self::F32 { weight } => weight.len(),
            Self::SplitAffine {
                gate_packed,
                gate_scales,
                gate_biases,
                up_packed,
                up_scales,
                up_biases,
                ..
            } => {
                gate_packed.len()
                    + gate_scales.len()
                    + gate_biases.len()
                    + up_packed.len()
                    + up_scales.len()
                    + up_biases.len()
            }
            Self::SplitBf16 { gate, up } | Self::SplitF32 { gate, up } => gate.len() + up.len(),
        }
    }
}

enum GpuExpertsBackend {
    Resident {
        w13: Box<GpuExperts3d>,
        w2: Box<GpuExperts3d>,
    },
    Streamed {
        pool_layer_idx: usize,
        is_affine: bool,
        both_q4: bool,
    },
}

impl GpuExpertsBackend {
    fn resident_bytes(&self) -> usize {
        match self {
            Self::Resident { w13, w2 } => w13.resident_bytes() + w2.resident_bytes(),
            Self::Streamed { .. } => 0,
        }
    }
}

struct Inkling2PendingPrefetch {
    layer_idx: usize,
    submission: IoSubmission,
    loads: Vec<(u32, u32)>,
}

const PREFILL_LOOKAHEAD_ENV: &str = "GENIE_MOE_PREFILL_LOOKAHEAD";

fn prefill_lookahead_enabled() -> bool {
    std::env::var(PREFILL_LOOKAHEAD_ENV)
        .ok()
        .is_some_and(|val| {
            let trimmed = val.trim();
            trimmed == "1"
                || trimmed.eq_ignore_ascii_case("true")
                || trimmed.eq_ignore_ascii_case("on")
        })
}

struct Inkling2MoeStreamState {
    disk_index: Vec<LayerExpertDiskIndex>,
    transport: AnyIoTransport,
    is_pread: bool,
    pool: MoeSlotPool,
    caches: Vec<MoeLayerCache>,
    promoted_resident: Vec<bool>,
    stream_ws: MoeStreamWorkspace,
    topk_scratch: Vec<u32>,
    lookahead_topk_scratch: Vec<u32>,
    pread_interleave_scratch: Vec<u8>,
    pending_prefetch: Option<Inkling2PendingPrefetch>,
    lookahead_enabled: bool,
    gpu_wave_ewma_secs: f64,
    /// Set if a mid-forward GPU drain (`enc.finish()`) fails so subsequent
    /// streamed forwards refuse to evict slots that an un-drained GPU wave may
    /// still be reading.
    poisoned: bool,
    #[cfg(test)]
    fault_countdown: Option<usize>,
}

impl Inkling2MoeStreamState {
    fn advance_all_completed_epochs(&mut self) {
        let done = self.pool.fence().completed_epoch();
        for cache in &mut self.caches {
            cache.advance_completed_epoch(done);
        }
    }

    fn drain_pending_prefetch(&mut self) -> Result<(), ModelError> {
        let Some(pending) = self.pending_prefetch.take() else {
            return Ok(());
        };
        if let Err(err) = pending.submission.wait_until_completed() {
            if let Some(cache) = self.caches.get_mut(pending.layer_idx) {
                cache.rollback_unverified_pairs(&pending.loads);
            }
            return Err(err.into());
        }
        Ok(())
    }

    fn drain_and_rollback_pending_prefetch_on_error(&mut self) {
        if let Some(pending) = self.pending_prefetch.take() {
            if pending.submission.wait_until_completed().is_err() {
                if let Some(cache) = self.caches.get_mut(pending.layer_idx) {
                    cache.rollback_unverified_pairs(&pending.loads);
                }
            }
        }
    }

    fn try_promote_layer(&mut self, device: &Device, layer_idx: usize) {
        if self
            .promoted_resident
            .get(layer_idx)
            .copied()
            .unwrap_or(false)
        {
            return;
        }
        if let Some(cache) = self.caches.get(layer_idx) {
            if cache.is_identity_mode() && cache.is_fully_resident() {
                if let Some(layer_pool) = self.pool.layer(layer_idx) {
                    layer_pool.include_in_residency(device);
                    self.promoted_resident[layer_idx] = true;
                }
            }
        }
    }

    fn release_all_pins_after_drain(&mut self) {
        self.drain_and_rollback_pending_prefetch_on_error();
        let done = self.pool.fence().completed_epoch();
        for cache in &mut self.caches {
            cache.advance_completed_epoch(done);
            cache.release_all_pins();
        }
    }

    fn mark_poisoned(&mut self) {
        self.poisoned = true;
    }

    fn reset_layer_cache_on_io_error(&mut self, layer_idx: usize) {
        let done = self.pool.fence().completed_epoch();
        metal::log_warn!(
            metal::log::LogDomain::Metal,
            model = crate::MODEL_TYPE,
            "resetting streamed MoE layer {layer_idx} slot cache after I/O error (completed epoch {done})"
        );
        if let Some(promoted) = self.promoted_resident.get_mut(layer_idx) {
            *promoted = false;
        }
        if let Some(cache) = self.caches.get_mut(layer_idx) {
            if let Ok(mut fresh) = MoeLayerCache::new(cache.num_experts(), cache.slot_count()) {
                fresh.advance_completed_epoch(done);
                *cache = fresh;
            } else {
                cache.advance_completed_epoch(done);
                cache.release_all_pins();
            }
        }
    }
}

fn slot_precision_for_layer(
    layer_idx: &LayerExpertDiskIndex,
) -> Result<MoeSlotPrecision, ModelError> {
    let (two_inter, hidden_size) = layer_idx.w13_shape;
    let intermediate_size = two_inter / 2;
    let w13_sp = match layer_idx.expert_w13(0)? {
        ExpertW13Spans::Fused(sp) => sp,
        ExpertW13Spans::Split { gate, .. } => gate,
    };
    let w2_sp = layer_idx.expert_w2(0)?;
    let precision = match (w13_sp, w2_sp) {
        (
            ExpertWeightSpans::Affine { bits: b1, .. },
            ExpertWeightSpans::Affine { bits: b2, .. },
        ) if b1 == b2 => {
            MoeSlotPrecision::from_affine_geometry(b1, hidden_size, intermediate_size)?
        }
        (ExpertWeightSpans::Bf16 { .. }, ExpertWeightSpans::Bf16 { .. }) => {
            MoeSlotPrecision::from_bf16_geometry(hidden_size, intermediate_size)?
        }
        (ExpertWeightSpans::F32 { .. }, ExpertWeightSpans::F32 { .. }) => {
            MoeSlotPrecision::from_f32_geometry(hidden_size, intermediate_size)?
        }
        _ => {
            return Err(WeightsError::ShapeDisagreement {
                key: "mlp.experts".to_string(),
                reason: "streamed MoE layer requires matching w13 and w2 storage formats"
                    .to_string(),
            }
            .into());
        }
    };
    if precision.bytes_per_expert()? != layer_idx.bytes_per_expert {
        return Err(WeightsError::ShapeDisagreement {
            key: "mlp.experts".to_string(),
            reason: format!(
                "streamed MoE slot stride ({}) disagrees with on-disk expert byte_len ({})",
                precision.bytes_per_expert()?,
                layer_idx.bytes_per_expert
            ),
        }
        .into());
    }
    Ok(precision)
}

fn expert_primary_disk_offset(
    layer_meta: &LayerExpertDiskIndex,
    expert_id: usize,
) -> (usize, u64, usize) {
    let span_key = |sp: ExpertWeightSpans| match sp {
        ExpertWeightSpans::Affine { packed, .. } => (packed.shard_index, packed.file_offset),
        ExpertWeightSpans::Bf16 { weight } | ExpertWeightSpans::F32 { weight } => {
            (weight.shard_index, weight.file_offset)
        }
    };
    let (shard_idx, file_offset) = match layer_meta.expert_w13(expert_id) {
        Ok(ExpertW13Spans::Fused(sp)) => span_key(sp),
        Ok(ExpertW13Spans::Split { gate, .. }) => span_key(gate),
        Err(_) => (usize::MAX, u64::MAX),
    };
    (shard_idx, file_offset, expert_id)
}

fn push_weight_span_ops<'a>(
    ops: &mut Vec<IoBatchOp<'a>>,
    spans: ExpertWeightSpans,
    target: MoeSlotWriteTarget<'a>,
) -> Result<(), ModelError> {
    match (spans, target) {
        (
            ExpertWeightSpans::Affine {
                bits: sb,
                packed,
                scales,
                biases,
            },
            MoeSlotWriteTarget::Affine {
                bits: tb,
                packed: dst_p,
                packed_offset,
                packed_bytes,
                scales: dst_s,
                scales_offset,
                scales_bytes,
                biases: dst_b,
                biases_offset,
                biases_bytes,
            },
        ) => {
            if sb != tb
                || packed.byte_len != packed_bytes
                || scales.byte_len != scales_bytes
                || biases.byte_len != biases_bytes
            {
                return Err(GpuError::Encode(
                    "affine expert span byte lengths disagree with slot target".into(),
                )
                .into());
            }
            ops.push(IoBatchOp {
                span: ShardReadSpan {
                    shard_index: packed.shard_index,
                    file_offset: packed.file_offset,
                    byte_len: packed.byte_len,
                    dst_offset: packed_offset,
                },
                dst: dst_p,
            });
            ops.push(IoBatchOp {
                span: ShardReadSpan {
                    shard_index: scales.shard_index,
                    file_offset: scales.file_offset,
                    byte_len: scales.byte_len,
                    dst_offset: scales_offset,
                },
                dst: dst_s,
            });
            ops.push(IoBatchOp {
                span: ShardReadSpan {
                    shard_index: biases.shard_index,
                    file_offset: biases.file_offset,
                    byte_len: biases.byte_len,
                    dst_offset: biases_offset,
                },
                dst: dst_b,
            });
            Ok(())
        }
        (
            ExpertWeightSpans::Bf16 { weight } | ExpertWeightSpans::F32 { weight },
            MoeSlotWriteTarget::Dense {
                weight: dst_w,
                weight_offset,
                weight_bytes,
            },
        ) => {
            if weight.byte_len != weight_bytes {
                return Err(GpuError::Encode(
                    "dense expert span byte length disagrees with slot target".into(),
                )
                .into());
            }
            ops.push(IoBatchOp {
                span: ShardReadSpan {
                    shard_index: weight.shard_index,
                    file_offset: weight.file_offset,
                    byte_len: weight.byte_len,
                    dst_offset: weight_offset,
                },
                dst: dst_w,
            });
            Ok(())
        }
        _ => Err(GpuError::Encode("expert span and slot target format mismatch".into()).into()),
    }
}

fn push_split_staging_ops<'a>(
    ops: &mut Vec<IoBatchOp<'a>>,
    staging_buf: &'a Buffer,
    gate: ExpertWeightSpans,
    up: ExpertWeightSpans,
    offsets: MoeSplitExpertOffsets,
) -> Result<(), ModelError> {
    match (gate, up, offsets) {
        (
            ExpertWeightSpans::Affine {
                packed: gp,
                scales: gs,
                biases: gb,
                ..
            },
            ExpertWeightSpans::Affine {
                packed: up_p,
                scales: up_s,
                biases: up_b,
                ..
            },
            MoeSplitExpertOffsets::Affine {
                gate_packed_offset,
                up_packed_offset,
                packed_bytes,
                gate_scales_offset,
                up_scales_offset,
                gate_biases_offset,
                up_biases_offset,
                sb_bytes,
            },
        ) => {
            if gp.byte_len != packed_bytes
                || up_p.byte_len != packed_bytes
                || gs.byte_len != sb_bytes
                || up_s.byte_len != sb_bytes
                || gb.byte_len != sb_bytes
                || up_b.byte_len != sb_bytes
            {
                return Err(GpuError::Encode(
                    "split affine expert spans disagree with staging offsets".into(),
                )
                .into());
            }
            for (span, dst_offset) in [
                (gp, gate_packed_offset),
                (up_p, up_packed_offset),
                (gs, gate_scales_offset),
                (up_s, up_scales_offset),
                (gb, gate_biases_offset),
                (up_b, up_biases_offset),
            ] {
                ops.push(IoBatchOp {
                    span: ShardReadSpan {
                        shard_index: span.shard_index,
                        file_offset: span.file_offset,
                        byte_len: span.byte_len,
                        dst_offset,
                    },
                    dst: staging_buf,
                });
            }
            Ok(())
        }
        (
            ExpertWeightSpans::Bf16 { weight: gw },
            ExpertWeightSpans::Bf16 { weight: uw },
            MoeSplitExpertOffsets::Dense {
                gate_weight_offset,
                up_weight_offset,
                weight_bytes,
            },
        )
        | (
            ExpertWeightSpans::F32 { weight: gw },
            ExpertWeightSpans::F32 { weight: uw },
            MoeSplitExpertOffsets::Dense {
                gate_weight_offset,
                up_weight_offset,
                weight_bytes,
            },
        ) => {
            if gw.byte_len != weight_bytes || uw.byte_len != weight_bytes {
                return Err(GpuError::Encode(
                    "split dense expert spans disagree with staging offsets".into(),
                )
                .into());
            }
            ops.push(IoBatchOp {
                span: ShardReadSpan {
                    shard_index: gw.shard_index,
                    file_offset: gw.file_offset,
                    byte_len: gw.byte_len,
                    dst_offset: gate_weight_offset,
                },
                dst: staging_buf,
            });
            ops.push(IoBatchOp {
                span: ShardReadSpan {
                    shard_index: uw.shard_index,
                    file_offset: uw.file_offset,
                    byte_len: uw.byte_len,
                    dst_offset: up_weight_offset,
                },
                dst: staging_buf,
            });
            Ok(())
        }
        _ => Err(GpuError::Encode("split expert spans and staging offsets mismatch".into()).into()),
    }
}

fn interleave_single_expert_rows(
    gate: &[u8],
    up: &[u8],
    half_rows: usize,
    row_bytes: usize,
    scratch: &mut Vec<u8>,
) {
    let total = 2 * half_rows * row_bytes;
    scratch.clear();
    if scratch.capacity() < total {
        scratch.reserve(total - scratch.capacity());
    }
    for r in 0..half_rows {
        let start = r * row_bytes;
        let end = start + row_bytes;
        scratch.extend_from_slice(&gate[start..end]);
        scratch.extend_from_slice(&up[start..end]);
    }
}

fn submit_checked_io_batch<'a>(
    transport: &AnyIoTransport,
    #[cfg(test)] fault_countdown: &mut Option<usize>,
    ops: &[IoBatchOp<'a>],
    wait: Option<IoWaitFence<'a>>,
) -> Result<IoSubmission, IoError> {
    #[cfg(test)]
    if !ops.is_empty() {
        if let Some(rem) = fault_countdown.as_mut() {
            if *rem == 0 {
                *fault_countdown = None;
                return Err(IoError::TransferFailed {
                    status: "InjectedFault".to_string(),
                    reason: "synthetic mid-forward I/O fault injection".to_string(),
                });
            }
            *rem -= 1;
        }
    }
    transport.submit_batch(ops, wait, None)
}

fn flush_and_wait_encoder<'a>(device: &'a Device, enc: &mut Encoder<'a>) -> Result<(), GpuError> {
    let next = device.encode_plain()?;
    let prev = std::mem::replace(enc, next);
    prev.finish()
}

struct GpuController {
    down: GpuLinear2d,
    forget: GpuLinear2d,
    gain: GpuLinear2d,
}

impl GpuController {
    fn upload(
        device: &Device,
        shards: &ShardBuffers,
        weights: &Inkling2Weights,
        set: &ControllerLinearSet,
    ) -> Result<Self, ModelError> {
        Ok(Self {
            down: GpuLinear2d::upload(device, shards, weights, &set.down, None)?,
            forget: GpuLinear2d::upload(device, shards, weights, &set.forget, None)?,
            gain: GpuLinear2d::upload(device, shards, weights, &set.gain, None)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode(
        &self,
        encoder: &Encoder<'_>,
        cur: &Buffer,
        msg: &Buffer,
        concat_scratch: &Buffer,
        gate_scratch: &Buffer,
        forget_scratch: &Buffer,
        gain_scratch: &Buffer,
        scratch: &DualActivationScratch<'_>,
        out: &Buffer,
        batch: usize,
        hidden_size: usize,
        rank: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        if rank <= MAX_LOOP_CTRL_RANK {
            if let (
                GpuLinear2d::Bf16 { weight: wd, .. },
                GpuLinear2d::Bf16 { weight: wf, .. },
                GpuLinear2d::Bf16 { weight: wg, .. },
            ) = (&self.down, &self.forget, &self.gain)
            {
                return encode_loop_controllers_bf16_batched_with_f16_down(
                    encoder,
                    cur,
                    msg,
                    concat_scratch,
                    gate_scratch,
                    wd,
                    wf,
                    wg,
                    out,
                    batch,
                    hidden_size,
                    rank,
                    1,
                    true,
                    eps,
                    scratch.allow_f16_prefill,
                );
            }
        }
        encode_loop_rms_concat(encoder, cur, msg, concat_scratch, batch, hidden_size, eps)?;
        self.down.encode_with_scratch(
            encoder,
            batch,
            concat_scratch,
            gate_scratch,
            Some(scratch),
        )?;
        if rank <= MAX_LOOP_CTRL_RANK {
            match (&self.forget, &self.gain) {
                (GpuLinear2d::Bf16 { weight: wf, .. }, GpuLinear2d::Bf16 { weight: wg, .. }) => {
                    return encode_loop_controller_mix(
                        encoder,
                        cur,
                        msg,
                        gate_scratch,
                        wf,
                        wg,
                        out,
                        batch,
                        hidden_size,
                        rank,
                        true,
                    );
                }
                (GpuLinear2d::F32 { weight: wf, .. }, GpuLinear2d::F32 { weight: wg, .. })
                    if batch <= 16 =>
                {
                    return encode_loop_controller_mix(
                        encoder,
                        cur,
                        msg,
                        gate_scratch,
                        wf,
                        wg,
                        out,
                        batch,
                        hidden_size,
                        rank,
                        false,
                    );
                }
                _ => {}
            }
        }
        // Share one activation conversion across `forget` and `gain` when both read `gate_scratch`.
        let dev = encoder.device();
        let mut gate_sc = scratch.reset_ready();
        if self.forget.uses_f16_tensor(dev, batch, &gate_sc)
            || self.gain.uses_f16_tensor(dev, batch, &gate_sc)
        {
            gate_sc.ensure_half_act(encoder, gate_scratch, batch, rank)?;
        }
        if self.forget.uses_bf16_tensor(dev, batch, &gate_sc)
            || self.gain.uses_bf16_tensor(dev, batch, &gate_sc)
        {
            gate_sc.ensure_bf16_act(encoder, gate_scratch, batch, rank)?;
        }
        self.forget.encode_with_scratch(
            encoder,
            batch,
            gate_scratch,
            forget_scratch,
            Some(&gate_sc),
        )?;
        self.gain.encode_with_scratch(
            encoder,
            batch,
            gate_scratch,
            gain_scratch,
            Some(&gate_sc),
        )?;
        encode_loop_controller_apply(
            encoder,
            cur,
            msg,
            forget_scratch,
            gain_scratch,
            out,
            batch * hidden_size,
        )
    }
}

struct GpuBatchedControllers3 {
    w_down: Buffer,
    w_forget: Buffer,
    w_gain: Buffer,
}

struct GpuLayerControllers {
    attn: GpuController,
    k: GpuController,
    v: GpuController,
    mlp: GpuController,
    batched_akv: Option<GpuBatchedControllers3>,
}

impl GpuLayerControllers {
    fn upload(
        device: &Device,
        shards: &ShardBuffers,
        weights: &Inkling2Weights,
        mc: &MappedLayerControllers,
        hidden_size: usize,
        rank: usize,
    ) -> Result<Self, ModelError> {
        let mlp = GpuController::upload(device, shards, weights, &mc.mlp)?;
        if rank > 0 && rank <= MAX_LOOP_CTRL_RANK {
            let two_d = 2 * hidden_size;
            let down_bytes = rank * two_d * 2;
            let fg_bytes = hidden_size * rank * 2;
            if down_bytes.is_multiple_of(256) && fg_bytes.is_multiple_of(256) {
                let sets = [&mc.attn, &mc.k, &mc.v];
                let all_bf16 = sets.iter().all(|s| {
                    matches!(
                        (&s.down, &s.forget, &s.gain),
                        (
                            Linear2d::Dense { weight: wd, shape: sd },
                            Linear2d::Dense { weight: wf, shape: sf },
                            Linear2d::Dense { weight: wg, shape: sg },
                        ) if wd.dtype == Dtype::Bf16
                            && wf.dtype == Dtype::Bf16
                            && wg.dtype == Dtype::Bf16
                            && *sd == (rank, two_d)
                            && *sf == (hidden_size, rank)
                            && *sg == (hidden_size, rank)
                    )
                });
                if all_bf16 {
                    let mut wd_all = Vec::with_capacity(3 * down_bytes);
                    let mut wf_all = Vec::with_capacity(3 * fg_bytes);
                    let mut wg_all = Vec::with_capacity(3 * fg_bytes);
                    for s in sets {
                        let (
                            Linear2d::Dense { weight: wd, .. },
                            Linear2d::Dense { weight: wf, .. },
                            Linear2d::Dense { weight: wg, .. },
                        ) = (&s.down, &s.forget, &s.gain)
                        else {
                            unreachable!()
                        };
                        wd_all.extend_from_slice(&weights.read_slice(wd, 0, down_bytes)?);
                        wf_all.extend_from_slice(&weights.read_slice(wf, 0, fg_bytes)?);
                        wg_all.extend_from_slice(&weights.read_slice(wg, 0, fg_bytes)?);
                    }
                    let w_down = device.buffer_from_bytes(&wd_all)?;
                    let w_forget = device.buffer_from_bytes(&wf_all)?;
                    let w_gain = device.buffer_from_bytes(&wg_all)?;
                    let slice_ctrl = |idx: usize| -> Result<GpuController, ModelError> {
                        Ok(GpuController {
                            down: GpuLinear2d::Bf16 {
                                weight: w_down.byte_slice(idx * down_bytes, down_bytes)?,
                                out_features: rank,
                                in_features: two_d,
                            },
                            forget: GpuLinear2d::Bf16 {
                                weight: w_forget.byte_slice(idx * fg_bytes, fg_bytes)?,
                                out_features: hidden_size,
                                in_features: rank,
                            },
                            gain: GpuLinear2d::Bf16 {
                                weight: w_gain.byte_slice(idx * fg_bytes, fg_bytes)?,
                                out_features: hidden_size,
                                in_features: rank,
                            },
                        })
                    };
                    return Ok(Self {
                        attn: slice_ctrl(0)?,
                        k: slice_ctrl(1)?,
                        v: slice_ctrl(2)?,
                        mlp,
                        batched_akv: Some(GpuBatchedControllers3 {
                            w_down,
                            w_forget,
                            w_gain,
                        }),
                    });
                }
            }
        }
        Ok(Self {
            attn: GpuController::upload(device, shards, weights, &mc.attn)?,
            k: GpuController::upload(device, shards, weights, &mc.k)?,
            v: GpuController::upload(device, shards, weights, &mc.v)?,
            mlp,
            batched_akv: None,
        })
    }
}

enum GpuLayerNorm {
    Local(Buffer),
    Global {
        q: Buffer,
        k: Buffer,
        v: Buffer,
        qkv_packed: Option<Buffer>,
    },
}

struct GpuLayer {
    norm: GpuLayerNorm,
    attn_query: Option<Buffer>,
    mlp_query: Buffer,
    wq: GpuLinear2d,
    wk: GpuLinear2d,
    wv: GpuLinear2d,
    wr: GpuLinear2d,
    wsink: GpuLinear2d,
    wgate: GpuLinear2d,
    wqrg_fused: Option<GpuLinear2d>,
    wqrgkv_fused: Option<GpuLinear2d>,
    wo: GpuLinear2d,
    q_l2_clip: Buffer,
    rel_l2_clip: Buffer,
    rel_logits_proj: Buffer,
    rel_logits_proj_t: Option<Buffer>,
    k_sconv_static: Buffer,
    v_sconv_static: Buffer,
    kv_sconv_dyn_proj: Option<(GpuLinear2d, GpuLinear2d)>,
    attn_sconv: Buffer,
    mlp_sconv: Buffer,
    controllers: Option<GpuLayerControllers>,
    mlp_norm: Buffer,
    router_gate: GpuLinear2d,
    router_bias: Option<Buffer>,
    experts: GpuExpertsBackend,
}

#[derive(Debug, Clone, Copy)]
struct ShortConvRingTracker {
    channels: usize,
    ring_slots: usize,
    spec_capacity: usize,
    step_count: usize,
}

impl ShortConvRingTracker {
    fn new(
        channels: usize,
        kernel_size: usize,
        spec_capacity: usize,
    ) -> Result<Self, ShortConvError> {
        if channels == 0 {
            return Err(ShortConvError::ZeroDimension("channels"));
        }
        if kernel_size == 0 {
            return Err(ShortConvError::InvalidKernelSize(0));
        }
        let ring_slots = (kernel_size - 1)
            .checked_add(spec_capacity)
            .and_then(|s| s.checked_add(1))
            .ok_or(ShortConvError::SizeOverflow)?;
        let _ = ring_slots
            .checked_mul(channels)
            .ok_or(ShortConvError::SizeOverflow)?;
        Ok(Self {
            channels,
            ring_slots,
            spec_capacity,
            step_count: 0,
        })
    }

    fn rewind_keep(
        &mut self,
        snapshot_step: usize,
        keep_accepted: usize,
    ) -> Result<(), ShortConvError> {
        let target = snapshot_step
            .checked_add(keep_accepted)
            .ok_or(ShortConvError::SizeOverflow)?;
        if target > self.step_count {
            return Err(ShortConvError::InvalidRewind {
                snapshot_step,
                keep_accepted,
                current_step: self.step_count,
                spec_capacity: self.spec_capacity,
            });
        }
        let stepped_since_snap = self.step_count - snapshot_step;
        if stepped_since_snap > self.spec_capacity {
            return Err(ShortConvError::InvalidRewind {
                snapshot_step,
                keep_accepted,
                current_step: self.step_count,
                spec_capacity: self.spec_capacity,
            });
        }
        self.step_count = target;
        Ok(())
    }
}

/// Dual-tier paged KV pool sizing and storage format parameters for [`Inkling2Model`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Inkling2KvConfig {
    /// Storage precision of both Global and Local SWA KV page pools (`KvFormat::Bf16` by default).
    pub kv_format: KvFormat,
    /// Tokens per physical KV page (`32` by default).
    pub page_size: usize,
    /// Maximum context length per sequence (`8192` by default).
    pub context_limit: usize,
    /// Maximum concurrent sequences scheduled (`1` by default).
    pub max_concurrency: usize,
    /// Optional explicit capacity override for the Global KV `KvPagePool`.
    pub global_pages: Option<usize>,
    /// Optional explicit capacity override for the Local SWA `KvPagePool`.
    pub local_pages: Option<usize>,
    /// Hot prefix-cache byte budget used to reserve extra shared pool pages.
    pub prefix_hot_bytes: u64,
}

impl Default for Inkling2KvConfig {
    fn default() -> Self {
        Self {
            kv_format: KvFormat::Bf16,
            page_size: DEFAULT_KV_PAGE_SIZE,
            context_limit: 8192,
            max_concurrency: 1,
            global_pages: None,
            local_pages: None,
            prefix_hot_bytes: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VisitKvTier {
    Global(usize),
    Local(usize),
}

struct VisitGpuState {
    tier: VisitKvTier,
    k_sconv_ring: Buffer,
    k_sconv_meta: ShortConvRingTracker,
    v_sconv_ring: Buffer,
    v_sconv_meta: ShortConvRingTracker,
    attn_sconv_ring: Buffer,
    attn_sconv_meta: ShortConvRingTracker,
    mlp_sconv_ring: Buffer,
    mlp_sconv_meta: ShortConvRingTracker,
}

/// Default GPU logit buffer row capacity (`64` rows covers decode `1..=8`,
/// speculative verify `8..=64`, and `LastRowPerLane` prefill without allocating
/// `1.6 GiB` of unused intermediate prefill logits).
const INITIAL_LOGIT_ROWS_CAPACITY: usize = 64;

/// Minimum `num_queries * splits` slots per query head allocated for split-KV
/// attention scratch (`768` covers `49` prefix+tail splits up to `num_queries = 15`,
/// `29` splits up to `num_queries = 26`, and `15` splits up to `num_queries = 51`).
const ATTN_SPLIT_MAX_SLOTS_PER_HEAD: usize = 768;

#[inline]
fn compute_attn_split_max_slots(max_batch: usize) -> usize {
    ATTN_SPLIT_MAX_SLOTS_PER_HEAD
        .max(max_batch.saturating_mul(4).min(6_144))
        .max(max_batch)
}

/// Compute extra hot-cache global pages from `prefix_hot_bytes`, scaling cleanly
/// with `base_ctx_pages` for long-context (`64K-128K`) prefix caching while
/// keeping short-context (`<= 4K`) pools compact.
fn compute_hot_global_pages(
    num_global_visits: usize,
    hot_bytes: usize,
    slot_bytes: usize,
    base_ctx_pages: usize,
) -> usize {
    if num_global_visits == 0 || hot_bytes == 0 {
        return 0;
    }
    let max_hot_global = if base_ctx_pages >= 2_048 {
        base_ctx_pages.saturating_mul(2)
    } else {
        base_ctx_pages.max(96)
    };
    (hot_bytes / 2 / slot_bytes.max(1)).clamp(8, max_hot_global)
}

/// Magic header (`"IKSC"`, v1) for serialized [`Inkling2ShortConvCheckpoint`] sidecars.
const SCONV_CKPT_MAGIC: [u8; 4] = *b"IKSC";
const SCONV_CKPT_VERSION: u32 = 1;

fn u32_slice_to_bytes(xs: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// Per-session page table for Global (`[0..seq_len)`) KV-producing visits.
struct SessionGlobalKvTable {
    pool: Arc<KvPagePool>,
    pages: Vec<Arc<PhysicalPage>>,
    slot_ids: Vec<u32>,
    page_table_bufs: [Buffer; 2],
    table_cap_pages: [usize; 2],
    dirty: [bool; 2],
}

impl SessionGlobalKvTable {
    fn new(device: &Device, pool: Arc<KvPagePool>) -> Result<Self, GpuError> {
        let cap = 64usize;
        Ok(Self {
            pool,
            pages: Vec::new(),
            slot_ids: Vec::new(),
            page_table_bufs: [device.buffer(cap * 4)?, device.buffer(cap * 4)?],
            table_cap_pages: [cap, cap],
            dirty: [false, false],
        })
    }

    fn page_table_slot(&self, slot: usize) -> &Buffer {
        &self.page_table_bufs[slot & 1]
    }

    fn mark_dirty(&mut self) {
        self.dirty = [true, true];
    }

    fn reset(&mut self) {
        self.pages.clear();
        self.slot_ids.clear();
        self.mark_dirty();
    }

    fn truncate_to_position(&mut self, seq_len: usize) {
        let page_size = self.pool.layout().page_size;
        let keep_pages = seq_len.div_ceil(page_size);
        if self.pages.len() > keep_pages {
            self.pages.truncate(keep_pages);
            self.slot_ids.truncate(keep_pages);
            self.mark_dirty();
        }
    }

    fn sync_page_table(&mut self, device: &Device) -> Result<(), GpuError> {
        self.sync_page_table_slot(device, 0)
    }

    fn sync_page_table_slot(&mut self, device: &Device, slot: usize) -> Result<(), GpuError> {
        let idx = slot & 1;
        let needed_cap = self.slot_ids.len().max(1);
        if needed_cap > self.table_cap_pages[idx] {
            let next_cap = needed_cap.next_power_of_two().max(64);
            self.page_table_bufs[idx] = device.buffer(next_cap * 4)?;
            self.table_cap_pages[idx] = next_cap;
            self.dirty[idx] = true;
        }
        if self.dirty[idx] {
            if self.slot_ids.is_empty() {
                self.page_table_bufs[idx].write_range(0, &[0u8; 4])?;
            } else {
                let raw = u32_slice_to_bytes(&self.slot_ids);
                self.page_table_bufs[idx].write_range(0, &raw)?;
            }
            self.dirty[idx] = false;
        }
        Ok(())
    }

    fn ensure_for_write_slot(
        &mut self,
        device: &Device,
        start_pos: usize,
        rows: usize,
        slot: usize,
    ) -> Result<(), GpuError> {
        let page_size = self.pool.layout().page_size;
        let end_pos = start_pos
            .checked_add(rows)
            .ok_or_else(|| GpuError::Encode("global KV end_pos overflow".into()))?;
        let needed_pages = end_pos.div_ceil(page_size);
        let first_written_page = start_pos / page_size;
        let cow_end = self.pages.len().min(needed_pages);
        for p in first_written_page..cow_end {
            if Arc::strong_count(&self.pages[p]) > 1 {
                let fresh = self.pool.allocate()?;
                fresh.write_bytes(self.pages[p].as_bytes())?;
                self.slot_ids[p] = fresh.slot_id();
                self.pages[p] = Arc::new(fresh);
                self.mark_dirty();
            }
        }
        while self.pages.len() < needed_pages {
            let page = Arc::new(self.pool.allocate()?);
            self.slot_ids.push(page.slot_id());
            self.pages.push(page);
            self.mark_dirty();
        }
        self.sync_page_table_slot(device, slot)
    }

    fn max_pages(&self) -> usize {
        self.slot_ids.len().max(1)
    }
}

/// Per-session O(1)-memory page table for Local SWA (`sliding_window`) KV-producing visits.
///
/// Only pages covering `[seq_len - (window_size + spec_capacity) .. seq_len)` retain live
/// [`Arc<PhysicalPage>`] handles; older prefix pages drop automatically and return their
/// physical slots to `local_kv_pool`'s free list while `slot_ids[0..base_page]` map safely to `0`.
struct SessionLocalSwaKvTable {
    pool: Arc<KvPagePool>,
    window_size: usize,
    retain_tokens: usize,
    base_page: usize,
    pages: VecDeque<Arc<PhysicalPage>>,
    slot_ids: Vec<u32>,
    page_table_bufs: [Buffer; 2],
    table_cap_pages: [usize; 2],
    dirty: [bool; 2],
}

impl SessionLocalSwaKvTable {
    fn new(
        device: &Device,
        pool: Arc<KvPagePool>,
        window_size: usize,
        spec_capacity: usize,
    ) -> Result<Self, GpuError> {
        let cap = 64usize;
        Ok(Self {
            pool,
            window_size,
            retain_tokens: window_size.saturating_add(spec_capacity),
            base_page: 0,
            pages: VecDeque::new(),
            slot_ids: Vec::new(),
            page_table_bufs: [device.buffer(cap * 4)?, device.buffer(cap * 4)?],
            table_cap_pages: [cap, cap],
            dirty: [false, false],
        })
    }

    fn page_table_slot(&self, slot: usize) -> &Buffer {
        &self.page_table_bufs[slot & 1]
    }

    fn mark_dirty(&mut self) {
        self.dirty = [true, true];
    }

    fn total_mapped_pages(&self) -> usize {
        self.base_page + self.pages.len()
    }

    fn reset(&mut self) {
        self.pages.clear();
        self.slot_ids.clear();
        self.base_page = 0;
        self.mark_dirty();
    }

    fn truncate_to_position(&mut self, seq_len: usize) {
        let page_size = self.pool.layout().page_size;
        let keep_pages = seq_len.div_ceil(page_size);
        if keep_pages <= self.base_page {
            self.pages.clear();
            self.base_page = keep_pages;
            self.slot_ids.truncate(keep_pages);
            self.mark_dirty();
        } else {
            let want_live = keep_pages - self.base_page;
            if self.pages.len() > want_live {
                self.pages.truncate(want_live);
                self.slot_ids.truncate(keep_pages);
                self.mark_dirty();
            }
        }
    }

    fn trim_before_token(&mut self, min_live_token: usize) {
        let page_size = self.pool.layout().page_size;
        let floor_page = min_live_token / page_size;
        while self.base_page < floor_page && !self.pages.is_empty() {
            let _dropped = self.pages.pop_front();
            self.slot_ids[self.base_page] = 0;
            self.base_page += 1;
            self.mark_dirty();
        }
    }

    fn sync_page_table(&mut self, device: &Device) -> Result<(), GpuError> {
        self.sync_page_table_slot(device, 0)
    }

    fn sync_page_table_slot(&mut self, device: &Device, slot: usize) -> Result<(), GpuError> {
        let idx = slot & 1;
        let needed_cap = self.slot_ids.len().max(1);
        if needed_cap > self.table_cap_pages[idx] {
            let next_cap = needed_cap.next_power_of_two().max(64);
            self.page_table_bufs[idx] = device.buffer(next_cap * 4)?;
            self.table_cap_pages[idx] = next_cap;
            self.dirty[idx] = true;
        }
        if self.dirty[idx] {
            if self.slot_ids.is_empty() {
                self.page_table_bufs[idx].write_range(0, &[0u8; 4])?;
            } else {
                let raw = u32_slice_to_bytes(&self.slot_ids);
                self.page_table_bufs[idx].write_range(0, &raw)?;
            }
            self.dirty[idx] = false;
        }
        Ok(())
    }

    fn ensure_for_write_slot(
        &mut self,
        device: &Device,
        start_pos: usize,
        rows: usize,
        slot: usize,
    ) -> Result<(), GpuError> {
        let page_size = self.pool.layout().page_size;
        let end_pos = start_pos
            .checked_add(rows)
            .ok_or_else(|| GpuError::Encode("local SWA KV end_pos overflow".into()))?;
        let needed_pages = end_pos.div_ceil(page_size);
        let first_written_page = (start_pos / page_size).max(self.base_page);
        let cow_end = self.total_mapped_pages().min(needed_pages);
        for p in first_written_page..cow_end {
            let dq_idx = p - self.base_page;
            if Arc::strong_count(&self.pages[dq_idx]) > 1 {
                let fresh = self.pool.allocate()?;
                fresh.write_bytes(self.pages[dq_idx].as_bytes())?;
                self.slot_ids[p] = fresh.slot_id();
                self.pages[dq_idx] = Arc::new(fresh);
                self.mark_dirty();
            }
        }
        while self.total_mapped_pages() < needed_pages {
            let page = Arc::new(self.pool.allocate()?);
            self.slot_ids.push(page.slot_id());
            self.pages.push_back(page);
            self.mark_dirty();
        }
        self.sync_page_table_slot(device, slot)
    }

    fn max_pages(&self) -> usize {
        self.slot_ids.len().max(1)
    }
}

/// Compact exact-FP32 causal `ShortConv` checkpoint (`<= 3` lag rows per ring,
/// `< 3.75 MiB` total on `Inkling-2-Mini`) stored alongside zero-copy KV pages in `PrefixCache`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inkling2ShortConvCheckpoint {
    seq_len: usize,
    lags: usize,
    visits: Vec<VisitShortConvLagState>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct VisitShortConvLagState {
    k_bytes: Vec<u8>,
    v_bytes: Vec<u8>,
    attn_bytes: Vec<u8>,
    mlp_bytes: Vec<u8>,
}

impl Inkling2ShortConvCheckpoint {
    /// Sequence position at which this `ShortConv` state was captured.
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Number of causal lag rows (`min(seq_len, kernel_size - 1)`) stored per ring.
    pub const fn lags(&self) -> usize {
        self.lags
    }

    /// Total host memory bytes occupied by all 4 `ShortConv` lag slices across visits.
    pub fn byte_footprint(&self) -> usize {
        self.visits
            .iter()
            .map(|v| v.k_bytes.len() + v.v_bytes.len() + v.attn_bytes.len() + v.mlp_bytes.len())
            .sum()
    }

    /// Serialize this compact `ShortConv` checkpoint into a self-describing byte vector.
    pub fn to_bytes(&self) -> Vec<u8> {
        let payload_bytes = self.byte_footprint() + self.visits.len() * 16 + 24;
        let mut out = Vec::with_capacity(payload_bytes);
        out.extend_from_slice(&SCONV_CKPT_MAGIC);
        out.extend_from_slice(&SCONV_CKPT_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.seq_len as u64).to_le_bytes());
        out.extend_from_slice(&(self.lags as u32).to_le_bytes());
        out.extend_from_slice(&(self.visits.len() as u32).to_le_bytes());
        for v in &self.visits {
            for blob in [&v.k_bytes, &v.v_bytes, &v.attn_bytes, &v.mlp_bytes] {
                out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
                out.extend_from_slice(blob);
            }
        }
        out
    }

    /// Deserialize a [`Self::to_bytes`] payload with strict header and length bounds checks.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ModelError> {
        if bytes.len() < 24 || bytes[..4] != SCONV_CKPT_MAGIC {
            return Err(ModelError::InvalidRollback(
                "invalid Inkling2ShortConvCheckpoint header".into(),
            ));
        }
        let ver = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        if ver != SCONV_CKPT_VERSION {
            return Err(ModelError::InvalidRollback(format!(
                "unsupported Inkling2ShortConvCheckpoint version {ver}"
            )));
        }
        let seq_len = usize::try_from(u64::from_le_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]))
        .map_err(|_| ModelError::InvalidRollback("seq_len overflow".into()))?;
        let lags = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        let visit_count = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;

        let mut cursor = 24usize;
        let mut visits = Vec::with_capacity(visit_count.min(256));
        for _ in 0..visit_count {
            let mut take_blob = |buf: &[u8]| -> Result<Vec<u8>, ModelError> {
                if cursor.saturating_add(4) > buf.len() {
                    return Err(ModelError::InvalidRollback(
                        "truncated ShortConv checkpoint length".into(),
                    ));
                }
                let len = u32::from_le_bytes([
                    buf[cursor],
                    buf[cursor + 1],
                    buf[cursor + 2],
                    buf[cursor + 3],
                ]) as usize;
                cursor += 4;
                if cursor.saturating_add(len) > buf.len() {
                    return Err(ModelError::InvalidRollback(
                        "truncated ShortConv checkpoint payload".into(),
                    ));
                }
                let slice = buf[cursor..cursor + len].to_vec();
                cursor += len;
                Ok(slice)
            };
            let k_bytes = take_blob(bytes)?;
            let v_bytes = take_blob(bytes)?;
            let attn_bytes = take_blob(bytes)?;
            let mlp_bytes = take_blob(bytes)?;
            visits.push(VisitShortConvLagState {
                k_bytes,
                v_bytes,
                attn_bytes,
                mlp_bytes,
            });
        }
        if cursor != bytes.len() {
            return Err(ModelError::InvalidRollback(
                "trailing bytes in Inkling2ShortConvCheckpoint".into(),
            ));
        }
        Ok(Self {
            seq_len,
            lags,
            visits,
        })
    }
}

fn read_sconv_ring_lags(
    ring: &Buffer,
    meta: &ShortConvRingTracker,
    seq_len: usize,
    lags: usize,
) -> Result<Vec<u8>, GpuError> {
    let row_bytes = meta.channels * 4;
    let mut out = Vec::with_capacity(lags * row_bytes);
    // Store lags `1..=lags` in order (`t = seq_len - 1`, `seq_len - 2`, ...).
    for lag in 1..=lags {
        let slot = (seq_len - lag) % meta.ring_slots;
        let part = ring.read_range(slot * row_bytes, row_bytes)?;
        out.extend_from_slice(&part);
    }
    Ok(out)
}

fn write_sconv_ring_lags(
    ring: &mut Buffer,
    meta: &mut ShortConvRingTracker,
    seq_len: usize,
    lags: usize,
    bytes: &[u8],
) -> Result<(), ModelError> {
    let row_bytes = meta.channels * 4;
    if bytes.len() != lags * row_bytes {
        return Err(ModelError::InvalidRollback(format!(
            "ShortConv lag byte mismatch: expected {}, got {}",
            lags * row_bytes,
            bytes.len()
        )));
    }
    if seq_len < lags {
        ring.zero();
    }
    for lag in 1..=lags {
        if seq_len >= lag {
            let slot = (seq_len - lag) % meta.ring_slots;
            let src_off = (lag - 1) * row_bytes;
            ring.write_range(slot * row_bytes, &bytes[src_off..src_off + row_bytes])?;
        }
    }
    meta.step_count = seq_len;
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct VisitGpuSnapshot {
    k_sconv_step: usize,
    v_sconv_step: usize,
    attn_sconv_step: usize,
    mlp_sconv_step: usize,
}

/// Captured GPU session state before speculative verification, enabling zero-copy,
/// zero-replay partial-accept rollback (`accept_k <= W`).
#[derive(Debug, Clone)]
pub struct Inkling2GpuSnapshot {
    seq_len: usize,
    max_draft_tokens: usize,
    swa_window_size: usize,
    visits: Vec<VisitGpuSnapshot>,
}

impl Inkling2GpuSnapshot {
    /// Sequence length at the moment the snapshot was captured.
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }
}

/// Mutable per-sequence paged GPU KV tables (`Global` + O(1) `Local` SWA) and `ShortConv`
/// rings across all virtual visits of [`Inkling2Model`].
pub struct Inkling2GpuSession {
    seq_len: usize,
    swa_config: SwaWindowConfig,
    kv_dim: usize,
    sconv_max_lags: usize,
    checkpoint_holdback_tokens: usize,
    global_kv: SessionGlobalKvTable,
    local_kv: SessionLocalSwaKvTable,
    sconv_arena: Option<Buffer>,
    visits: Vec<VisitGpuState>,
}

impl Inkling2GpuSession {
    /// Committed logical sequence length.
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Number of Global KV pages currently mapped in this session (`ceil_div(seq_len, page_size)`).
    pub fn global_page_count(&self) -> usize {
        self.global_kv.pages.len()
    }

    /// Number of Local SWA KV pages currently retained in this session (`O(window_size / page_size)`).
    pub fn local_live_page_count(&self) -> usize {
        self.local_kv.pages.len()
    }

    /// Base logical page index of the retained Local SWA window (`>= 0`).
    pub const fn local_base_page(&self) -> usize {
        self.local_kv.base_page
    }

    /// Temporarily retain an extra `holdback_tokens` of SWA history across the next
    /// prefill chunk so intra-chunk Radix checkpoints can export their trailing SWA
    /// pages zero-copy before [`Self::reclaim_expired_swa_pages`] returns non-cached pages.
    pub fn set_checkpoint_holdback_tokens(&mut self, holdback_tokens: usize) {
        self.checkpoint_holdback_tokens = holdback_tokens;
    }

    /// Clear any temporary checkpoint holdback and immediately return Local SWA pages
    /// older than `seq_len - (window_size + spec_capacity)` to `local_kv_pool`.
    pub fn reclaim_expired_swa_pages(&mut self) {
        self.checkpoint_holdback_tokens = 0;
        let min_live = self.seq_len.saturating_sub(self.local_kv.retain_tokens);
        self.local_kv.trim_before_token(min_live);
    }

    /// Export zero-copy Global KV page handles covering `[0 .. num_pages * page_size)`.
    pub fn export_global_pages(
        &self,
        num_pages: usize,
    ) -> Result<Vec<Arc<PhysicalPage>>, ModelError> {
        if num_pages > self.global_kv.pages.len() {
            return Err(ModelError::InvalidRollback(format!(
                "requested {num_pages} global pages, session has {}",
                self.global_kv.pages.len()
            )));
        }
        Ok(self.global_kv.pages[..num_pages].to_vec())
    }

    /// Export zero-copy Local SWA page handles covering the active window at `seq_len`,
    /// returning `(window_start_page, pages)` where `window_start_page + pages.len() == ceil_div(seq_len, page_size)`.
    pub fn export_local_window_pages(
        &self,
        seq_len: usize,
    ) -> Result<(usize, Vec<Arc<PhysicalPage>>), ModelError> {
        let page_size = self.local_kv.pool.layout().page_size;
        let end_page = seq_len.div_ceil(page_size);
        if end_page > self.local_kv.total_mapped_pages() {
            return Err(ModelError::InvalidRollback(format!(
                "requested local window end_page {end_page} exceeds mapped pages {}",
                self.local_kv.total_mapped_pages()
            )));
        }
        let win_start_tok = seq_len.saturating_sub(self.local_kv.window_size);
        let start_page = (win_start_tok / page_size).min(end_page);
        if start_page < self.local_kv.base_page {
            return Err(ModelError::InvalidRollback(format!(
                "requested local window start_page {start_page} was already reclaimed (base_page={})",
                self.local_kv.base_page
            )));
        }
        let dq_lo = start_page - self.local_kv.base_page;
        let dq_hi = end_page - self.local_kv.base_page;
        let pages: Vec<Arc<PhysicalPage>> =
            self.local_kv.pages.range(dq_lo..dq_hi).cloned().collect();
        Ok((start_page, pages))
    }

    /// Capture a compact exact-FP32 [`Inkling2ShortConvCheckpoint`] (`< 3.75 MiB`) at `self.seq_len`.
    pub fn shortconv_checkpoint(&self) -> Result<Inkling2ShortConvCheckpoint, ModelError> {
        let lags = self.seq_len.min(self.sconv_max_lags);
        let mut visits = Vec::with_capacity(self.visits.len());
        for v in &self.visits {
            visits.push(VisitShortConvLagState {
                k_bytes: read_sconv_ring_lags(
                    &v.k_sconv_ring,
                    &v.k_sconv_meta,
                    self.seq_len,
                    lags,
                )?,
                v_bytes: read_sconv_ring_lags(
                    &v.v_sconv_ring,
                    &v.v_sconv_meta,
                    self.seq_len,
                    lags,
                )?,
                attn_bytes: read_sconv_ring_lags(
                    &v.attn_sconv_ring,
                    &v.attn_sconv_meta,
                    self.seq_len,
                    lags,
                )?,
                mlp_bytes: read_sconv_ring_lags(
                    &v.mlp_sconv_ring,
                    &v.mlp_sconv_meta,
                    self.seq_len,
                    lags,
                )?,
            });
        }
        Ok(Inkling2ShortConvCheckpoint {
            seq_len: self.seq_len,
            lags,
            visits,
        })
    }

    /// Zero-copy attach shared `global_pages` and trailing `local_pages` from the Radix Tree
    /// and restore the compact `ShortConv` lag state at `seq_len`.
    pub fn restore_paged_prefix(
        &mut self,
        model: &Inkling2Model,
        seq_len: usize,
        global_pages: &[Arc<PhysicalPage>],
        local_base_page: usize,
        local_pages: &[Arc<PhysicalPage>],
        shortconv: &Inkling2ShortConvCheckpoint,
    ) -> Result<(), ModelError> {
        if shortconv.seq_len != seq_len || shortconv.visits.len() != self.visits.len() {
            return Err(ModelError::InvalidRollback(
                "ShortConv checkpoint incompatible with session or restore depth".into(),
            ));
        }
        let page_size = self.global_kv.pool.layout().page_size;
        let expected_pages = seq_len.div_ceil(page_size);
        if global_pages.len() != expected_pages {
            return Err(ModelError::InvalidRollback(format!(
                "global page count mismatch: expected {expected_pages} for {seq_len} tokens, got {}",
                global_pages.len()
            )));
        }
        if local_base_page.saturating_add(local_pages.len()) != expected_pages {
            return Err(ModelError::InvalidRollback(format!(
                "local window pages ({local_base_page} + {}) do not end at {expected_pages}",
                local_pages.len()
            )));
        }
        let req_win_floor_page = seq_len.saturating_sub(self.local_kv.window_size) / page_size;
        if seq_len > 0 && local_base_page > req_win_floor_page {
            return Err(ModelError::InvalidRollback(format!(
                "local window base_page ({local_base_page}) misses required SWA floor ({req_win_floor_page})"
            )));
        }
        if self.num_global_visits_active() {
            for p in global_pages {
                if !p.belongs_to(&self.global_kv.pool) {
                    return Err(ModelError::InvalidRollback(
                        "global page belongs to a different KvPagePool".into(),
                    ));
                }
            }
        }
        if self.num_local_visits_active() {
            for p in local_pages {
                if !p.belongs_to(&self.local_kv.pool) {
                    return Err(ModelError::InvalidRollback(
                        "local page belongs to a different KvPagePool".into(),
                    ));
                }
            }
        }

        for (visit, sc) in self.visits.iter_mut().zip(shortconv.visits.iter()) {
            write_sconv_ring_lags(
                &mut visit.k_sconv_ring,
                &mut visit.k_sconv_meta,
                seq_len,
                shortconv.lags,
                &sc.k_bytes,
            )?;
            write_sconv_ring_lags(
                &mut visit.v_sconv_ring,
                &mut visit.v_sconv_meta,
                seq_len,
                shortconv.lags,
                &sc.v_bytes,
            )?;
            write_sconv_ring_lags(
                &mut visit.attn_sconv_ring,
                &mut visit.attn_sconv_meta,
                seq_len,
                shortconv.lags,
                &sc.attn_bytes,
            )?;
            write_sconv_ring_lags(
                &mut visit.mlp_sconv_ring,
                &mut visit.mlp_sconv_meta,
                seq_len,
                shortconv.lags,
                &sc.mlp_bytes,
            )?;
        }

        self.global_kv.pages.clear();
        self.global_kv.slot_ids.clear();
        for p in global_pages {
            self.global_kv.slot_ids.push(p.slot_id());
            self.global_kv.pages.push(Arc::clone(p));
        }
        self.global_kv.mark_dirty();
        self.global_kv.sync_page_table(&model.device)?;

        self.local_kv.pages.clear();
        self.local_kv.slot_ids.clear();
        self.local_kv.slot_ids.resize(local_base_page, 0);
        self.local_kv.base_page = local_base_page;
        for p in local_pages {
            self.local_kv.slot_ids.push(p.slot_id());
            self.local_kv.pages.push_back(Arc::clone(p));
        }
        self.local_kv.mark_dirty();
        self.local_kv.sync_page_table(&model.device)?;

        self.seq_len = seq_len;
        self.checkpoint_holdback_tokens = 0;
        Ok(())
    }

    fn num_global_visits_active(&self) -> bool {
        self.visits
            .iter()
            .any(|v| matches!(v.tier, VisitKvTier::Global(_)))
    }

    fn num_local_visits_active(&self) -> bool {
        self.visits
            .iter()
            .any(|v| matches!(v.tier, VisitKvTier::Local(_)))
    }

    /// Clear all GPU KV page tables (returning unshared pages to `KvPagePool`s)
    /// and zero `ShortConv` rings back to position `0`.
    pub fn reset(&mut self) {
        self.seq_len = 0;
        self.checkpoint_holdback_tokens = 0;
        self.global_kv.reset();
        self.local_kv.reset();
        for visit in &mut self.visits {
            visit.k_sconv_meta.step_count = 0;
            visit.v_sconv_meta.step_count = 0;
            visit.attn_sconv_meta.step_count = 0;
            visit.mlp_sconv_meta.step_count = 0;
            if self.sconv_arena.is_none() {
                visit.k_sconv_ring.zero();
                visit.v_sconv_ring.zero();
                visit.attn_sconv_ring.zero();
                visit.mlp_sconv_ring.zero();
            }
        }
        if let Some(arena) = &mut self.sconv_arena {
            arena.zero();
        }
    }

    /// Clear all GPU state back to position `0` and shrink any grown `page_table` buffers.
    pub fn reset_and_shrink(&mut self, model: &Inkling2Model) -> Result<(), ModelError> {
        self.reset();
        for s in 0..2 {
            if self.global_kv.table_cap_pages[s] > 64 {
                self.global_kv.page_table_bufs[s] = model.device.buffer(64 * 4)?;
                self.global_kv.table_cap_pages[s] = 64;
            }
            if self.local_kv.table_cap_pages[s] > 64 {
                self.local_kv.page_table_bufs[s] = model.device.buffer(64 * 4)?;
                self.local_kv.table_cap_pages[s] = 64;
            }
        }
        Ok(())
    }

    /// Active `ShortConv` lag count (`kernel_size - 1`).
    pub const fn sconv_max_lags(&self) -> usize {
        self.sconv_max_lags
    }

    /// Ring slot capacity per `ShortConv` state buffer (`>= kernel_size`).
    pub fn sconv_ring_slots(&self) -> usize {
        self.visits.first().map_or(0, |v| v.k_sconv_meta.ring_slots)
    }

    /// Capture an O(1) zero-KV-copy speculative snapshot across all virtual visits.
    pub fn snapshot(&self) -> Inkling2GpuSnapshot {
        self.snapshot_for_draft(usize::MAX)
    }

    /// Rewind the trailing `drop_rows` tokens (`1..=seq_len`) in O(1) without token replay.
    pub fn rewind_tail(&mut self, drop_rows: usize) -> Result<(), ModelError> {
        if drop_rows == 0 {
            return Ok(());
        }
        let base_len = self.seq_len.checked_sub(drop_rows).ok_or_else(|| {
            ModelError::InvalidRollback(format!(
                "cannot rewind {drop_rows} tail tokens from session length {}",
                self.seq_len
            ))
        })?;
        let mut visits = Vec::with_capacity(self.visits.len());
        for v in &self.visits {
            let k_sconv_step = v
                .k_sconv_meta
                .step_count
                .checked_sub(drop_rows)
                .ok_or_else(|| {
                    ModelError::InvalidRollback("k_sconv_step underflow in rewind_tail".into())
                })?;
            let v_sconv_step = v
                .v_sconv_meta
                .step_count
                .checked_sub(drop_rows)
                .ok_or_else(|| {
                    ModelError::InvalidRollback("v_sconv_step underflow in rewind_tail".into())
                })?;
            let attn_sconv_step = v
                .attn_sconv_meta
                .step_count
                .checked_sub(drop_rows)
                .ok_or_else(|| {
                    ModelError::InvalidRollback("attn_sconv_step underflow in rewind_tail".into())
                })?;
            let mlp_sconv_step = v
                .mlp_sconv_meta
                .step_count
                .checked_sub(drop_rows)
                .ok_or_else(|| {
                    ModelError::InvalidRollback("mlp_sconv_step underflow in rewind_tail".into())
                })?;
            visits.push(VisitGpuSnapshot {
                k_sconv_step,
                v_sconv_step,
                attn_sconv_step,
                mlp_sconv_step,
            });
        }
        let snap = Inkling2GpuSnapshot {
            seq_len: base_len,
            max_draft_tokens: drop_rows,
            swa_window_size: self.swa_config.window_size,
            visits,
        };
        self.rewind_keep(&snap, 0)
    }

    /// Whether this session packs all `ShortConv` rings into a single contiguous GPU arena,
    /// enabling encoder-only deferred tree compaction inside a single Metal command buffer.
    pub fn has_sconv_arena(&self) -> bool {
        self.sconv_arena.is_some()
    }

    /// Capture an O(1) zero-KV-copy bounded-window speculative snapshot across all virtual visits.
    pub fn snapshot_for_draft(&self, max_draft_tokens: usize) -> Inkling2GpuSnapshot {
        let visits = self
            .visits
            .iter()
            .map(|v| VisitGpuSnapshot {
                k_sconv_step: v.k_sconv_meta.step_count,
                v_sconv_step: v.v_sconv_meta.step_count,
                attn_sconv_step: v.attn_sconv_meta.step_count,
                mlp_sconv_step: v.mlp_sconv_meta.step_count,
            })
            .collect();
        Inkling2GpuSnapshot {
            seq_len: self.seq_len,
            max_draft_tokens,
            swa_window_size: self.swa_config.window_size,
            visits,
        }
    }

    /// Rewind completely back to `snapshot.seq_len()` with zero token replay.
    pub fn rewind(&mut self, snapshot: &Inkling2GpuSnapshot) -> Result<(), ModelError> {
        self.rewind_keep(snapshot, 0)
    }

    /// Rewind rejected speculative tail while keeping `keep_accepted` verified
    /// draft tokens (`target_len = snapshot.seq_len() + keep_accepted`) with zero replay
    /// and zero KV byte copies.
    pub fn rewind_keep(
        &mut self,
        snapshot: &Inkling2GpuSnapshot,
        keep_accepted: usize,
    ) -> Result<(), ModelError> {
        if snapshot.visits.len() != self.visits.len() {
            return Err(ModelError::InvalidRollback(
                "snapshot visit count does not match GPU session".into(),
            ));
        }
        if snapshot.swa_window_size != self.swa_config.window_size {
            return Err(SwaError::IncompatibleSnapshot.into());
        }
        let target_len = snapshot
            .seq_len
            .checked_add(keep_accepted)
            .ok_or_else(|| ModelError::InvalidRollback("target length overflow".into()))?;
        if target_len > self.seq_len {
            return Err(ModelError::InvalidRollback(format!(
                "target length {target_len} exceeds current session length {}",
                self.seq_len
            )));
        }
        let drafted = self.seq_len - snapshot.seq_len;
        if snapshot.max_draft_tokens < self.swa_config.window_size
            && snapshot.max_draft_tokens > 0
            && drafted > snapshot.max_draft_tokens
        {
            return Err(SwaError::InvalidRewind {
                snapshot_len: snapshot.seq_len,
                keep_accepted,
                current_len: self.seq_len,
                window_size: snapshot.max_draft_tokens,
            }
            .into());
        }
        let page_size = self.local_kv.pool.layout().page_size;
        let needed_floor_page = target_len.saturating_sub(self.local_kv.window_size) / page_size;
        if target_len > 0
            && self.num_local_visits_active()
            && needed_floor_page < self.local_kv.base_page
        {
            return Err(SwaError::InvalidRewind {
                snapshot_len: snapshot.seq_len,
                keep_accepted,
                current_len: self.seq_len,
                window_size: self.swa_config.window_size,
            }
            .into());
        }

        for (visit, snap) in self.visits.iter().zip(snapshot.visits.iter()) {
            let mut tmp = visit.k_sconv_meta;
            tmp.rewind_keep(snap.k_sconv_step, keep_accepted)?;
        }

        for (visit, snap) in self.visits.iter_mut().zip(snapshot.visits.iter()) {
            visit
                .k_sconv_meta
                .rewind_keep(snap.k_sconv_step, keep_accepted)?;
            visit
                .v_sconv_meta
                .rewind_keep(snap.v_sconv_step, keep_accepted)?;
            visit
                .attn_sconv_meta
                .rewind_keep(snap.attn_sconv_step, keep_accepted)?;
            visit
                .mlp_sconv_meta
                .rewind_keep(snap.mlp_sconv_step, keep_accepted)?;
        }

        self.global_kv.truncate_to_position(target_len);
        self.local_kv.truncate_to_position(target_len);
        self.seq_len = target_len;
        Ok(())
    }

    /// Capture a complete host-backed snapshot of this session (logical `Local` SWA
    /// window rows, `Global` KV rows, optional `Int8` scales, and `ShortConv` rings)
    /// for standalone snapshot/restore tests.
    pub fn full_snapshot(&self) -> Result<Inkling2FullSnapshot, ModelError> {
        let g_layout = self.global_kv.pool.layout();
        let l_layout = self.local_kv.pool.layout();
        let g_row_bytes = g_layout.kv_heads * g_layout.format.k_row_bytes(g_layout.head_dim);
        let l_row_bytes = l_layout.kv_heads * l_layout.format.k_row_bytes(l_layout.head_dim);
        let g_sc_bytes = if g_layout.format == KvFormat::Int8 {
            g_layout.kv_heads * 4
        } else {
            0
        };
        let l_sc_bytes = if l_layout.format == KvFormat::Int8 {
            l_layout.kv_heads * 4
        } else {
            0
        };
        let mut visits = Vec::with_capacity(self.visits.len());
        for v in &self.visits {
            let kv = match v.tier {
                VisitKvTier::Local(ord) => {
                    let active_slots = self.seq_len.min(self.swa_config.window_size);
                    let start_tok = self.seq_len - active_slots;
                    let mut k_bytes = vec![0u8; active_slots * l_row_bytes];
                    let mut v_bytes = vec![0u8; active_slots * l_row_bytes];
                    let mut k_scale_bytes = vec![0u8; active_slots * l_sc_bytes];
                    let mut v_scale_bytes = vec![0u8; active_slots * l_sc_bytes];
                    for i in 0..active_slots {
                        let kp = start_tok + i;
                        let p_idx = kp / l_layout.page_size;
                        let in_p = kp % l_layout.page_size;
                        let dq_idx =
                            p_idx.checked_sub(self.local_kv.base_page).ok_or_else(|| {
                                ModelError::InvalidRollback(
                                    "SWA page missing in full_snapshot".into(),
                                )
                            })?;
                        let page = self.local_kv.pages.get(dq_idx).ok_or_else(|| {
                            ModelError::InvalidRollback(
                                "SWA page out of bounds in full_snapshot".into(),
                            )
                        })?;
                        let raw = page.as_bytes();
                        let k_off = l_layout.k_offset(ord) as usize + in_p * l_row_bytes;
                        let v_off = l_layout.v_offset(ord) as usize + in_p * l_row_bytes;
                        let dst_slot = kp % self.swa_config.window_size;
                        let dst_off = dst_slot * l_row_bytes;
                        k_bytes[dst_off..dst_off + l_row_bytes]
                            .copy_from_slice(&raw[k_off..k_off + l_row_bytes]);
                        v_bytes[dst_off..dst_off + l_row_bytes]
                            .copy_from_slice(&raw[v_off..v_off + l_row_bytes]);
                        if l_sc_bytes > 0 {
                            let ks_off = l_layout.k_scale_offset(ord) as usize + in_p * l_sc_bytes;
                            let vs_off = l_layout.v_scale_offset(ord) as usize + in_p * l_sc_bytes;
                            let sc_dst = dst_slot * l_sc_bytes;
                            k_scale_bytes[sc_dst..sc_dst + l_sc_bytes]
                                .copy_from_slice(&raw[ks_off..ks_off + l_sc_bytes]);
                            v_scale_bytes[sc_dst..sc_dst + l_sc_bytes]
                                .copy_from_slice(&raw[vs_off..vs_off + l_sc_bytes]);
                        }
                    }
                    VisitFullKvSnapshot::Local {
                        format: l_layout.format,
                        config: self.swa_config,
                        kv_dim: self.kv_dim,
                        logical_len: self.seq_len,
                        k_bytes,
                        v_bytes,
                        k_scale_bytes,
                        v_scale_bytes,
                    }
                }
                VisitKvTier::Global(ord) => {
                    let mut k_bytes = Vec::with_capacity(self.seq_len * g_row_bytes);
                    let mut v_bytes = Vec::with_capacity(self.seq_len * g_row_bytes);
                    let mut k_scale_bytes = Vec::with_capacity(self.seq_len * g_sc_bytes);
                    let mut v_scale_bytes = Vec::with_capacity(self.seq_len * g_sc_bytes);
                    for kp in 0..self.seq_len {
                        let p_idx = kp / g_layout.page_size;
                        let in_p = kp % g_layout.page_size;
                        let page = self.global_kv.pages.get(p_idx).ok_or_else(|| {
                            ModelError::InvalidRollback(
                                "global page missing in full_snapshot".into(),
                            )
                        })?;
                        let raw = page.as_bytes();
                        let k_off = g_layout.k_offset(ord) as usize + in_p * g_row_bytes;
                        let v_off = g_layout.v_offset(ord) as usize + in_p * g_row_bytes;
                        k_bytes.extend_from_slice(&raw[k_off..k_off + g_row_bytes]);
                        v_bytes.extend_from_slice(&raw[v_off..v_off + g_row_bytes]);
                        if g_sc_bytes > 0 {
                            let ks_off = g_layout.k_scale_offset(ord) as usize + in_p * g_sc_bytes;
                            let vs_off = g_layout.v_scale_offset(ord) as usize + in_p * g_sc_bytes;
                            k_scale_bytes.extend_from_slice(&raw[ks_off..ks_off + g_sc_bytes]);
                            v_scale_bytes.extend_from_slice(&raw[vs_off..vs_off + g_sc_bytes]);
                        }
                    }
                    VisitFullKvSnapshot::Global {
                        format: g_layout.format,
                        kv_dim: self.kv_dim,
                        len: self.seq_len,
                        k_bytes,
                        v_bytes,
                        k_scale_bytes,
                        v_scale_bytes,
                    }
                }
            };
            visits.push(VisitFullSnapshot {
                kv,
                k_sconv_step: v.k_sconv_meta.step_count,
                k_sconv_bytes: v.k_sconv_ring.read_bytes(),
                v_sconv_step: v.v_sconv_meta.step_count,
                v_sconv_bytes: v.v_sconv_ring.read_bytes(),
                attn_sconv_step: v.attn_sconv_meta.step_count,
                attn_sconv_bytes: v.attn_sconv_ring.read_bytes(),
                mlp_sconv_step: v.mlp_sconv_meta.step_count,
                mlp_sconv_bytes: v.mlp_sconv_ring.read_bytes(),
            });
        }
        Ok(Inkling2FullSnapshot {
            seq_len: self.seq_len,
            visits,
        })
    }

    /// Restore this GPU session to `snapshot` across all virtual visits.
    pub fn restore_full(
        &mut self,
        model: &Inkling2Model,
        snapshot: &Inkling2FullSnapshot,
    ) -> Result<(), ModelError> {
        if snapshot.visits.len() != self.visits.len() {
            return Err(ModelError::InvalidRollback(
                "full snapshot visit count does not match GPU session".into(),
            ));
        }
        let g_layout = self.global_kv.pool.layout();
        let l_layout = self.local_kv.pool.layout();
        for (visit, snap) in self.visits.iter().zip(snapshot.visits.iter()) {
            match (visit.tier, &snap.kv) {
                (
                    VisitKvTier::Local(_),
                    VisitFullKvSnapshot::Local {
                        format: snap_fmt,
                        config: snap_cfg,
                        kv_dim: snap_dim,
                        logical_len: snap_len,
                        ..
                    },
                ) => {
                    if l_layout.format != *snap_fmt
                        || self.swa_config != *snap_cfg
                        || self.kv_dim != *snap_dim
                        || *snap_len != snapshot.seq_len
                    {
                        return Err(SwaError::IncompatibleSnapshot.into());
                    }
                }
                (
                    VisitKvTier::Global(_),
                    VisitFullKvSnapshot::Global {
                        format: snap_fmt,
                        kv_dim: snap_dim,
                        len: snap_len,
                        ..
                    },
                ) => {
                    if g_layout.format != *snap_fmt
                        || self.kv_dim != *snap_dim
                        || *snap_len != snapshot.seq_len
                    {
                        return Err(ModelError::InvalidRollback(
                            "global KV snapshot format, dimension, or length mismatch".into(),
                        ));
                    }
                }
                _ => {
                    return Err(ModelError::InvalidRollback(
                        "mismatched local/global visit KV kind in full snapshot".into(),
                    ));
                }
            }
            if snap.k_sconv_bytes.len() != visit.k_sconv_ring.len()
                || snap.v_sconv_bytes.len() != visit.v_sconv_ring.len()
                || snap.attn_sconv_bytes.len() != visit.attn_sconv_ring.len()
                || snap.mlp_sconv_bytes.len() != visit.mlp_sconv_ring.len()
            {
                return Err(ModelError::InvalidRollback(
                    "ShortConv ring byte length mismatch in full snapshot".into(),
                ));
            }
        }

        self.reset();
        let seq_len = snapshot.seq_len;
        let g_row_bytes = g_layout.kv_heads * g_layout.format.k_row_bytes(g_layout.head_dim);
        let l_row_bytes = l_layout.kv_heads * l_layout.format.k_row_bytes(l_layout.head_dim);
        let g_sc_bytes = if g_layout.format == KvFormat::Int8 {
            g_layout.kv_heads * 4
        } else {
            0
        };
        let l_sc_bytes = if l_layout.format == KvFormat::Int8 {
            l_layout.kv_heads * 4
        } else {
            0
        };
        let end_page = seq_len.div_ceil(g_layout.page_size);

        if seq_len > 0 && self.num_global_visits_active() {
            self.global_kv
                .ensure_for_write_slot(&model.device, 0, seq_len, 0)?;
            for p in &self.global_kv.pages {
                p.zero();
            }
        }
        let l_base_page = seq_len.saturating_sub(self.swa_config.window_size) / l_layout.page_size;
        if seq_len > 0 && self.num_local_visits_active() {
            self.local_kv.base_page = l_base_page;
            self.local_kv.slot_ids.resize(l_base_page, 0);
            for _ in l_base_page..end_page {
                let page = Arc::new(self.local_kv.pool.allocate()?);
                page.zero();
                self.local_kv.slot_ids.push(page.slot_id());
                self.local_kv.pages.push_back(page);
            }
            self.local_kv.mark_dirty();
            self.local_kv.sync_page_table(&model.device)?;
        }

        for (visit, snap) in self.visits.iter_mut().zip(snapshot.visits.iter()) {
            match (visit.tier, &snap.kv) {
                (
                    VisitKvTier::Local(ord),
                    VisitFullKvSnapshot::Local {
                        k_bytes,
                        v_bytes,
                        k_scale_bytes,
                        v_scale_bytes,
                        ..
                    },
                ) => {
                    let active_slots = seq_len.min(self.swa_config.window_size);
                    let start_tok = seq_len - active_slots;
                    for i in 0..active_slots {
                        let kp = start_tok + i;
                        let src_slot = kp % self.swa_config.window_size;
                        let src_off = src_slot * l_row_bytes;
                        let p_idx = kp / l_layout.page_size;
                        let in_p = kp % l_layout.page_size;
                        let page = &self.local_kv.pages[p_idx - l_base_page];
                        let k_dst = l_layout.k_offset(ord) as usize + in_p * l_row_bytes;
                        let v_dst = l_layout.v_offset(ord) as usize + in_p * l_row_bytes;
                        page.write_range(k_dst, &k_bytes[src_off..src_off + l_row_bytes])?;
                        page.write_range(v_dst, &v_bytes[src_off..src_off + l_row_bytes])?;
                        if l_sc_bytes > 0 {
                            let sc_off = src_slot * l_sc_bytes;
                            let ks_dst = l_layout.k_scale_offset(ord) as usize + in_p * l_sc_bytes;
                            let vs_dst = l_layout.v_scale_offset(ord) as usize + in_p * l_sc_bytes;
                            page.write_range(ks_dst, &k_scale_bytes[sc_off..sc_off + l_sc_bytes])?;
                            page.write_range(vs_dst, &v_scale_bytes[sc_off..sc_off + l_sc_bytes])?;
                        }
                    }
                }
                (
                    VisitKvTier::Global(ord),
                    VisitFullKvSnapshot::Global {
                        k_bytes,
                        v_bytes,
                        k_scale_bytes,
                        v_scale_bytes,
                        ..
                    },
                ) => {
                    for kp in 0..seq_len {
                        let src_off = kp * g_row_bytes;
                        let p_idx = kp / g_layout.page_size;
                        let in_p = kp % g_layout.page_size;
                        let page = &self.global_kv.pages[p_idx];
                        let k_dst = g_layout.k_offset(ord) as usize + in_p * g_row_bytes;
                        let v_dst = g_layout.v_offset(ord) as usize + in_p * g_row_bytes;
                        page.write_range(k_dst, &k_bytes[src_off..src_off + g_row_bytes])?;
                        page.write_range(v_dst, &v_bytes[src_off..src_off + g_row_bytes])?;
                        if g_sc_bytes > 0 {
                            let sc_off = kp * g_sc_bytes;
                            let ks_dst = g_layout.k_scale_offset(ord) as usize + in_p * g_sc_bytes;
                            let vs_dst = g_layout.v_scale_offset(ord) as usize + in_p * g_sc_bytes;
                            page.write_range(ks_dst, &k_scale_bytes[sc_off..sc_off + g_sc_bytes])?;
                            page.write_range(vs_dst, &v_scale_bytes[sc_off..sc_off + g_sc_bytes])?;
                        }
                    }
                }
                _ => unreachable!(),
            }
            visit.k_sconv_ring.write_bytes(&snap.k_sconv_bytes)?;
            visit.v_sconv_ring.write_bytes(&snap.v_sconv_bytes)?;
            visit.attn_sconv_ring.write_bytes(&snap.attn_sconv_bytes)?;
            visit.mlp_sconv_ring.write_bytes(&snap.mlp_sconv_bytes)?;
            visit.k_sconv_meta.step_count = snap.k_sconv_step;
            visit.v_sconv_meta.step_count = snap.v_sconv_step;
            visit.attn_sconv_meta.step_count = snap.attn_sconv_step;
            visit.mlp_sconv_meta.step_count = snap.mlp_sconv_step;
        }
        self.seq_len = seq_len;
        Ok(())
    }
}

#[derive(Debug, Clone)]
enum VisitFullKvSnapshot {
    Local {
        format: KvFormat,
        config: SwaWindowConfig,
        kv_dim: usize,
        logical_len: usize,
        k_bytes: Vec<u8>,
        v_bytes: Vec<u8>,
        k_scale_bytes: Vec<u8>,
        v_scale_bytes: Vec<u8>,
    },
    Global {
        format: KvFormat,
        kv_dim: usize,
        len: usize,
        k_bytes: Vec<u8>,
        v_bytes: Vec<u8>,
        k_scale_bytes: Vec<u8>,
        v_scale_bytes: Vec<u8>,
    },
}

#[derive(Debug, Clone)]
struct VisitFullSnapshot {
    kv: VisitFullKvSnapshot,
    k_sconv_step: usize,
    k_sconv_bytes: Vec<u8>,
    v_sconv_step: usize,
    v_sconv_bytes: Vec<u8>,
    attn_sconv_step: usize,
    attn_sconv_bytes: Vec<u8>,
    mlp_sconv_step: usize,
    mlp_sconv_bytes: Vec<u8>,
}

/// Complete prefix-cache snapshot of an [`Inkling2GpuSession`] across all virtual visits.
#[derive(Debug, Clone)]
pub struct Inkling2FullSnapshot {
    seq_len: usize,
    visits: Vec<VisitFullSnapshot>,
}

impl Inkling2FullSnapshot {
    /// Committed sequence length captured by this snapshot.
    pub const fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Host heap byte footprint of all captured KV and ShortConv buffers.
    pub fn byte_footprint(&self) -> usize {
        self.visits
            .iter()
            .map(|v| {
                let kv_bytes = match &v.kv {
                    VisitFullKvSnapshot::Local {
                        k_bytes,
                        v_bytes,
                        k_scale_bytes,
                        v_scale_bytes,
                        ..
                    }
                    | VisitFullKvSnapshot::Global {
                        k_bytes,
                        v_bytes,
                        k_scale_bytes,
                        v_scale_bytes,
                        ..
                    } => k_bytes.len() + v_bytes.len() + k_scale_bytes.len() + v_scale_bytes.len(),
                };
                kv_bytes
                    + v.k_sconv_bytes.len()
                    + v.v_sconv_bytes.len()
                    + v.attn_sconv_bytes.len()
                    + v.mlp_sconv_bytes.len()
            })
            .sum()
    }
}

/// Borrowed handle to `Inkling2Model`'s GPU token embedding table and `lm_head`,
/// enabling `DFlash2` draft models to share vocabulary weights without duplication.
#[derive(Clone, Copy)]
pub struct Inkling2VocabRef<'a> {
    device: &'a Device,
    embed: &'a GpuEmbed,
    embed_norm: &'a Buffer,
    rms_norm_eps: f32,
    lm_head: &'a GpuLinear2d,
    x_half: &'a Buffer,
}

impl fmt::Debug for Inkling2VocabRef<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Inkling2VocabRef {{ vocab_size: {}, head_vocab_size: {}, hidden_size: {} }}",
            self.vocab_size(),
            self.head_vocab_size(),
            self.hidden_size()
        )
    }
}

impl<'a> Inkling2VocabRef<'a> {
    /// Shared Metal [`Device`].
    pub fn device(&self) -> &'a Device {
        self.device
    }

    /// Full embedding vocabulary size (`vocab_size`, e.g. `201024`).
    pub fn vocab_size(&self) -> usize {
        self.embed.vocab_size()
    }

    /// Active unembedding head row count (`effective_vocab_size`, e.g. `200058`).
    pub fn head_vocab_size(&self) -> usize {
        self.lm_head.out_features()
    }

    /// Model hidden dimension (`hidden_size`, e.g. `2304`).
    pub fn hidden_size(&self) -> usize {
        self.embed.hidden_size()
    }

    /// Encode normalized token embedding (`[batch]` `u32` -> `[batch, hidden_size]` `f32`).
    pub fn encode_embed(
        &self,
        encoder: &Encoder<'_>,
        batch: usize,
        tokens: &Buffer,
        out: &Buffer,
    ) -> Result<(), GpuError> {
        self.embed.encode(encoder, batch, tokens, out)?;
        encode_rmsnorm(
            encoder,
            out,
            self.embed_norm,
            out,
            self.embed.hidden_size(),
            batch,
            self.rms_norm_eps,
        )
    }

    /// Encode unembedding projection (`[rows, hidden_size]` `f32` -> `[rows, head_vocab_size]` `f32`).
    pub fn encode_head(
        &self,
        encoder: &Encoder<'_>,
        rows: usize,
        input: &Buffer,
        out: &Buffer,
    ) -> Result<(), GpuError> {
        let q6_small_m = rows >= 2
            && matches!(
                self.lm_head,
                GpuLinear2d::Affine {
                    bits: QuantBits::Q6,
                    out_features,
                    ..
                } if *out_features >= 64
            )
            && encoder.device().supports_q6_tensor_matmul();
        let can_use_half = (rows > 8 || q6_small_m)
            && self.x_half.len()
                >= q4_tensor_padded_rows(rows).saturating_mul(self.hidden_size()) * 2;
        let scratch = can_use_half.then(|| {
            DualActivationScratch::fresh(
                self.x_half,
                self.x_half,
                self.x_half,
                self.x_half,
                ActivationFormat::Bf16,
            )
        });
        self.lm_head
            .encode_with_scratch(encoder, rows, input, out, scratch.as_ref())
    }
}

/// Configured virtual-visit hidden-state capture buffers for speculative drafting.
pub struct Inkling2CapturePlan {
    visit_ids: Vec<usize>,
    max_rows: usize,
    hidden_size: usize,
    row_offset: usize,
    enabled: bool,
    slots: Vec<Buffer>,
}

impl fmt::Debug for Inkling2CapturePlan {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "Inkling2CapturePlan {{ visit_ids: {:?}, max_rows: {}, hidden_size: {} }}",
            self.visit_ids, self.max_rows, self.hidden_size
        )
    }
}

impl Inkling2CapturePlan {
    /// Virtual visit IDs (`0..total_visits` post-visit residual, `total_visits` post-final-norm).
    pub fn visit_ids(&self) -> &[usize] {
        &self.visit_ids
    }

    /// Maximum rows currently allocated per slot buffer.
    pub const fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// Hidden width per captured row (`hidden_size`).
    pub const fn width(&self) -> usize {
        self.hidden_size
    }

    /// Device capture slot buffers (`[max_rows, hidden_size]` `f32` each).
    pub fn slots(&self) -> &[Buffer] {
        &self.slots
    }

    /// Total GPU buffer bytes occupied by these capture slots.
    pub fn resident_bytes(&self) -> usize {
        self.slots.iter().map(Buffer::len).sum()
    }
}

/// Reusable single-layer-width activation & MoE workspace supporting Virtual-Layer-First
/// prefill (`[T, D]`) and decode (`[1..=16, D]`).
struct ForwardWorkspace {
    max_batch: usize,
    max_blocks: usize,
    logit_rows_cap: usize,
    token_ids: Buffer,
    token_ids_alt: Buffer,
    cur: Buffer,
    prelude_cur: Buffer,
    bank_out: Buffer,
    residual: Buffer,
    attn_res_blocks: Buffer,
    bank_blocks: Buffer,
    attn_in_buf: Buffer,
    attn_res_scratch: Buffer,
    msg_buf: Buffer,
    x_half: Buffer,
    x_half_qkv: Buffer,
    x_bf16: Buffer,
    x_i8_codes: Buffer,
    x_i8_scales: Buffer,
    ctrl_concat: Buffer,
    ctrl_gate: Buffer,
    ctrl_out_3: Buffer,
    ctrl_forget: Buffer,
    ctrl_gain: Buffer,
    ctrl_tmp: Buffer,
    norm_qkv: Buffer,
    norm_q: Buffer,
    norm_k: Buffer,
    norm_v: Buffer,
    qkv_fused: Buffer,
    q_proj: Buffer,
    k_raw: Buffer,
    v_raw: Buffer,
    r_raw: Buffer,
    sinks: Buffer,
    gate_a: Buffer,
    k_dyn: Buffer,
    v_dyn: Buffer,
    k_conv: Buffer,
    v_conv: Buffer,
    attn_out: Buffer,
    attn_split_v: Buffer,
    attn_split_ml: Buffer,
    attn_split_max_slots: usize,
    bf16_prequant_k_i8: Option<Buffer>,
    bf16_prequant_k_scale: Option<Buffer>,
    o_proj: Buffer,
    a_sconv: Buffer,
    mlp_in: Buffer,
    mlp_normed: Buffer,
    router_logits: Buffer,
    moe_out: Buffer,
    h_norm: Buffer,
    logits_raw: Buffer,
    sconv_ckpt_stage: Buffer,
    tree_sconv_slots: Buffer,
    tree_attn_meta: Buffer,
    moe: MoeGroupedWorkspace,
    moe_tensor: Option<MoeTensorPrefillScratch>,
}

impl ForwardWorkspace {
    fn estimated_bytes(
        device: &Device,
        config: &Inkling2Config,
        max_batch: usize,
        logit_rows_cap: usize,
    ) -> usize {
        let t = &config.text;
        let d = t.hidden_size;
        let q_dim = t.q_dim();
        let kv_dim = t.kv_dim();
        let r_dim = t.r_dim();
        let dyn_dim = (t.num_key_value_heads * t.sconv_kernel_size).max(1);
        let rank = t.loop_config.gate_rank.max(1);
        let v_eff = t.effective_vocab_size();
        let step = t.n_layers_per_attn_res_block.max(1);
        let max_blocks = (t.num_hidden_layers.div_ceil(step) + 2).clamp(1, MAX_ATTN_RES_STATES - 1);
        let logit_rows_cap = logit_rows_cap.max(INITIAL_LOGIT_ROWS_CAPACITY);
        let bd = max_batch.saturating_mul(d);
        let max_in_f = (2 * d).max(q_dim).div_ceil(64) * 64;
        let padded_rows = q4_tensor_padded_rows(max_batch);
        let attn_split_max_slots = compute_attn_split_max_slots(max_batch);
        let max_assign = max_batch.saturating_mul(t.num_experts_per_tok);

        let f32_elems = bd.saturating_mul(16 + 2 * max_blocks)
            + 64 * ATTN_RES_SPLIT_SCRATCH_FLOATS_PER_ROW
            + 3 * max_batch * 2 * d
            + 3 * max_batch * rank
            + max_batch
                * (3 * q_dim + 2 * r_dim + 4 * kv_dim + 2 * dyn_dim + t.num_attention_heads)
            + attn_split_max_slots * (q_dim + t.num_attention_heads * 2)
            + max_batch * t.n_routed_experts
            + logit_rows_cap * v_eff
            + max_assign * (t.intermediate_size + d + 3);
        let mut bytes = f32_elems.saturating_mul(4);
        bytes = bytes
            .saturating_add(2 * max_batch * 4)
            .saturating_add(padded_rows * max_in_f * 4)
            .saturating_add(3 * padded_rows * d * 2)
            .saturating_add(w4a8_codes_bytes(max_batch, max_in_f).max(64))
            .saturating_add(w4a8_scales_bytes(max_batch, max_in_f).max(64))
            .saturating_add(MAX_BATCHED_STATE_LANES * MAX_SHORTCONV_BATCHED_ROWS * 16)
            .saturating_add(MAX_BATCHED_STATE_LANES * MAX_SHORTCONV_BATCHED_ROWS * 8);
        if device.supports_moe_tensor_gemm() {
            let tensor_assign = max_assign + 128;
            bytes = bytes
                .saturating_add(tensor_assign * d * 2)
                .saturating_add(tensor_assign * t.intermediate_size * 2)
                .saturating_add(w4a8_codes_bytes(max_batch, d))
                .saturating_add(w4a8_scales_bytes(max_batch, d))
                .saturating_add(w4a8_codes_bytes(max_assign, t.intermediate_size))
                .saturating_add(w4a8_scales_bytes(max_assign, t.intermediate_size));
        }
        bytes
    }

    fn allocate(
        device: &Device,
        config: &Inkling2Config,
        max_batch: usize,
        logit_rows_cap: usize,
    ) -> Result<Self, ModelError> {
        let t = &config.text;
        let d = t.hidden_size;
        let q_dim = t.q_dim();
        let kv_dim = t.kv_dim();
        let r_dim = t.r_dim();
        let dyn_dim = (t.num_key_value_heads * t.sconv_kernel_size).max(1);
        let rank = t.loop_config.gate_rank;
        let v_eff = t.effective_vocab_size();
        let step = t.n_layers_per_attn_res_block.max(1);
        let max_blocks = (t.num_hidden_layers.div_ceil(step) + 2).min(MAX_ATTN_RES_STATES - 1);
        let logit_rows_cap = logit_rows_cap.max(INITIAL_LOGIT_ROWS_CAPACITY);

        let f32_buf = |elems: usize| -> Result<Buffer, GpuError> { device.buffer(elems * 4) };
        let bd = max_batch * d;
        let max_in_f = (2 * d).max(q_dim).div_ceil(64) * 64;
        let padded_rows = q4_tensor_padded_rows(max_batch);
        let attn_split_max_slots = compute_attn_split_max_slots(max_batch);

        let moe_tensor = if device.supports_moe_tensor_gemm() {
            Some(MoeTensorPrefillScratch::allocate_with_inter(
                device,
                max_batch,
                t.num_experts_per_tok,
                d,
                t.intermediate_size,
            )?)
        } else {
            None
        };

        Ok(Self {
            max_batch,
            max_blocks,
            logit_rows_cap,
            token_ids: device.buffer(max_batch * 4)?,
            token_ids_alt: device.buffer(max_batch * 4)?,
            cur: f32_buf(bd)?,
            prelude_cur: f32_buf(bd)?,
            bank_out: f32_buf(bd)?,
            residual: f32_buf(bd)?,
            attn_res_blocks: f32_buf(max_blocks.max(1) * bd)?,
            bank_blocks: f32_buf(max_blocks.max(1) * bd)?,
            attn_in_buf: f32_buf(3 * bd)?,
            attn_res_scratch: f32_buf(64 * ATTN_RES_SPLIT_SCRATCH_FLOATS_PER_ROW)?,
            msg_buf: f32_buf(4 * bd)?,
            x_half: device.buffer(padded_rows * max_in_f * 2)?,
            x_half_qkv: device.buffer(3 * padded_rows * d * 2)?,
            x_bf16: device.buffer(padded_rows * max_in_f * 2)?,
            x_i8_codes: device.buffer(w4a8_codes_bytes(max_batch, max_in_f).max(64))?,
            x_i8_scales: device.buffer(w4a8_scales_bytes(max_batch, max_in_f).max(64))?,
            ctrl_concat: f32_buf(3 * max_batch * 2 * d)?,
            ctrl_gate: f32_buf(3 * max_batch * rank.max(1))?,
            ctrl_out_3: f32_buf(3 * bd)?,
            ctrl_forget: f32_buf(bd)?,
            ctrl_gain: f32_buf(bd)?,
            ctrl_tmp: f32_buf(bd)?,
            norm_qkv: f32_buf(3 * bd)?,
            norm_q: f32_buf(bd)?,
            norm_k: f32_buf(bd)?,
            norm_v: f32_buf(bd)?,
            qkv_fused: f32_buf(max_batch * (2 * q_dim + r_dim + 2 * kv_dim))?,
            q_proj: f32_buf(max_batch * q_dim)?,
            k_raw: f32_buf(max_batch * kv_dim)?,
            v_raw: f32_buf(max_batch * kv_dim)?,
            r_raw: f32_buf(max_batch * r_dim)?,
            sinks: f32_buf(max_batch * t.num_attention_heads)?,
            gate_a: f32_buf(max_batch * q_dim)?,
            k_dyn: f32_buf(max_batch * dyn_dim)?,
            v_dyn: f32_buf(max_batch * dyn_dim)?,
            k_conv: f32_buf(max_batch * kv_dim)?,
            v_conv: f32_buf(max_batch * kv_dim)?,
            attn_out: f32_buf(max_batch * q_dim)?,
            attn_split_v: f32_buf(attn_split_max_slots * q_dim)?,
            attn_split_ml: f32_buf(attn_split_max_slots * t.num_attention_heads * 2)?,
            attn_split_max_slots,
            bf16_prequant_k_i8: None,
            bf16_prequant_k_scale: None,
            o_proj: f32_buf(bd)?,
            a_sconv: f32_buf(bd)?,
            mlp_in: f32_buf(bd)?,
            mlp_normed: f32_buf(bd)?,
            router_logits: f32_buf(max_batch * t.n_routed_experts)?,
            moe_out: f32_buf(bd)?,
            h_norm: f32_buf(bd)?,
            logits_raw: f32_buf(logit_rows_cap * v_eff)?,
            sconv_ckpt_stage: device.buffer(4)?,
            tree_sconv_slots: device
                .buffer(MAX_BATCHED_STATE_LANES * MAX_SHORTCONV_BATCHED_ROWS * 16)?,
            tree_attn_meta: device
                .buffer(MAX_BATCHED_STATE_LANES * MAX_SHORTCONV_BATCHED_ROWS * 8)?,
            moe: MoeGroupedWorkspace::allocate(
                device,
                max_batch,
                t.n_routed_experts,
                t.num_experts_per_tok,
                d,
                t.intermediate_size,
            )?,
            moe_tensor,
        })
    }

    fn ensure_logit_rows(
        &mut self,
        device: &Device,
        v_eff: usize,
        rows: usize,
    ) -> Result<(), GpuError> {
        if rows > self.logit_rows_cap {
            let next_cap = rows.next_power_of_two().max(INITIAL_LOGIT_ROWS_CAPACITY);
            self.logits_raw = device.buffer(next_cap * v_eff * 4)?;
            self.logit_rows_cap = next_cap;
        }
        Ok(())
    }

    fn ensure_sconv_ckpt_stage(
        &mut self,
        device: &Device,
        needed_bytes: usize,
    ) -> Result<(), GpuError> {
        let cap = needed_bytes.max(4);
        if cap > self.sconv_ckpt_stage.len() {
            self.sconv_ckpt_stage = device.buffer(cap)?;
        }
        Ok(())
    }

    fn ensure_bf16_prequant_k(
        &mut self,
        device: &Device,
        prefix_pages: usize,
        num_kv_heads: usize,
    ) -> Result<(), GpuError> {
        if prefix_pages < 256 || num_kv_heads == 0 {
            return Ok(());
        }
        let kv_i8_bytes = prefix_pages * 2 * 32 * num_kv_heads * 128;
        let kv_sc_bytes = prefix_pages * 32 * num_kv_heads * 8;
        if self
            .bf16_prequant_k_i8
            .as_ref()
            .is_none_or(|b| b.len() < kv_i8_bytes)
        {
            let cap_pages = prefix_pages.next_power_of_two().max(512);
            self.bf16_prequant_k_i8 = Some(device.buffer(cap_pages * 2 * 32 * num_kv_heads * 128)?);
            self.bf16_prequant_k_scale = Some(device.buffer(cap_pages * 32 * num_kv_heads * 8)?);
        } else if self
            .bf16_prequant_k_scale
            .as_ref()
            .is_none_or(|b| b.len() < kv_sc_bytes)
        {
            let cap_pages = prefix_pages.next_power_of_two().max(512);
            self.bf16_prequant_k_scale = Some(device.buffer(cap_pages * 32 * num_kv_heads * 8)?);
        }
        Ok(())
    }

    fn token_ids_slot(&self, slot: usize) -> &Buffer {
        if slot & 1 == 0 {
            &self.token_ids
        } else {
            &self.token_ids_alt
        }
    }

    fn token_ids_slot_mut(&mut self, slot: usize) -> &mut Buffer {
        if slot & 1 == 0 {
            &mut self.token_ids
        } else {
            &mut self.token_ids_alt
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LogitMode {
    None,
    AllRows,
    LastRowPerLane,
    LastKPerLane(usize),
}

struct IntraChunkSconvStage<'a> {
    rel_depths: &'a [usize],
    max_lags: usize,
    visit_stride_floats: usize,
    ckpt_stride_floats: usize,
    buf: &'a Buffer,
}

/// One contiguous slice of pre-projected visual features injected into a prefill
/// chunk's post-`embed_norm` hidden states (`ws.cur[dst_row_offset..dst_row_offset + rows]`).
#[derive(Clone, Copy)]
pub struct Inkling2VisualOverride<'a> {
    /// Starting token index within the current prefill slice.
    pub dst_row_offset: usize,
    /// Pre-projected GPU FP32 features `[total_merged, hidden_size]`.
    pub features: &'a Buffer,
    /// Starting row within `features`.
    pub src_row_offset: usize,
    /// Number of consecutive rows to inject.
    pub rows: usize,
}

/// Input specification for one active sequence lane in a batched [`Inkling2Model`] forward pass.
pub struct Inkling2BatchLane<'a> {
    /// Isolated per-sequence GPU KV, SWA ring, and ShortConv state.
    pub session: &'a mut Inkling2GpuSession,
    /// Contiguous token slice (`>= 1` tokens) executed for this lane.
    pub tokens: &'a [u32],
}

/// Input specification for one active causal-tree lane in [`Inkling2Model::forward_trees_with`].
pub struct Inkling2TreeLane<'a> {
    /// Isolated per-sequence GPU KV, SWA ring, and ShortConv state.
    pub session: &'a mut Inkling2GpuSession,
    /// Topological tree token slice (`tokens[0]` is root anchor, `1 <= tokens.len() <= 16`).
    pub tokens: &'a [u32],
    /// Topological parent row index (`parent[0] = -1`, `0 <= parent[r] < r` for `r > 0`).
    pub parent: &'a [i32],
}

/// A committed-but-not-yet-waited GPU forward pass returned by
/// [`Inkling2Model::forward_lanes_slot_deferred`],
/// [`Inkling2Model::forward_single_lane_from_token_buf_deferred`], or
/// [`Inkling2Model::forward_lanes_from_token_bufs_deferred`].
pub struct Inkling2DeferredForward {
    commit: DeferredCommit,
    lane_rows: Vec<usize>,
}

/// Accepted-branch compaction descriptor for [`Inkling2Model::compact_accepted_trees`].
pub struct Inkling2TreeCompaction<'a> {
    /// Session that just executed [`Inkling2Model::forward_trees_with`].
    pub session: &'a mut Inkling2GpuSession,
    /// Pre-verify snapshot captured immediately before [`Inkling2Model::forward_trees_with`].
    pub snapshot: &'a Inkling2GpuSnapshot,
    /// Strictly increasing accepted tree row indices starting at `0` (`1 <= len <= 16`).
    pub accepted_rows: &'a [usize],
    /// Starting row offset of this lane in [`Inkling2CapturePlan`] slots (`0` for single-lane).
    pub capture_row_offset: usize,
}

/// Optional deferred tree compaction descriptor attached to one lane of
/// [`Inkling2Model::forward_tree_batched_from_gpu_tree_with`].
#[derive(Clone, Copy)]
pub struct Inkling2GpuTreeCompaction<'a> {
    /// Pre-verify snapshot captured immediately before the previous verify pass.
    pub snapshot: &'a Inkling2GpuSnapshot,
    /// Strictly increasing accepted tree row indices starting at `0` (`1 <= len <= 16`).
    pub accepted_rows: &'a [usize],
    /// Starting row offset of this lane in [`Inkling2CapturePlan`] slots (`0` for single-lane).
    pub capture_row_offset: usize,
}

/// Input specification for one active lane in
/// [`Inkling2Model::forward_tree_batched_from_gpu_tree_with`].
pub struct Inkling2GpuTreeLane<'a> {
    /// Isolated per-sequence GPU KV, SWA ring, and ShortConv state.
    pub session: &'a mut Inkling2GpuSession,
    /// Fixed pre-draft verification width reserved for this lane (`1..=16`).
    pub width: usize,
    /// Optional previous-round non-contiguous compaction fused onto the same encoder
    /// before `before_verify` and target verification execute.
    pub pending_compaction: Option<Inkling2GpuTreeCompaction<'a>>,
}

/// Borrowed GPU buffers populated by `draft_select_tree_gpu` and consumed directly
/// on GPU by [`Inkling2Model::forward_tree_batched_from_gpu_tree_with`].
#[derive(Clone, Copy)]
pub struct Inkling2GpuTreeBuffers<'a> {
    pub verify_tokens: &'a Buffer,
    pub verify_parent: &'a Buffer,
    pub verify_depths: &'a Buffer,
    pub verify_anc_masks: &'a Buffer,
    pub verify_width: &'a Buffer,
}

struct LaneExecSpec<'a> {
    session: &'a Inkling2GpuSession,
    row_offset: usize,
    rows: usize,
    start_pos: usize,
    page_table_slot: usize,
}

#[derive(Clone, Copy)]
enum InklingTokenInput<'a> {
    WorkspaceSlot(usize),
    GpuBufs(&'a [Buffer]),
}

/// Options controlling KV pool sizing, precompiled kernels, identity hashing,
/// and UMA MoE expert residency when opening an [`Inkling2Model`].
#[derive(Debug, Clone, Copy)]
pub struct Inkling2OpenOptions<'a> {
    /// Dual-tier Global + Local SWA paged KV pool configuration.
    pub kv_config: Inkling2KvConfig,
    /// Extra Metal kernel names to compile alongside [`required_loop_ops_kernels`].
    pub extra_kernels: &'a [&'static str],
    /// Whether to compute the deterministic `weight_identity` SHA-256 digest.
    pub compute_identity: bool,
    /// MoE routed-expert UMA residency policy (`Auto` by default).
    pub residency_policy: ExpertResidencyPolicy,
    /// Additional UMA bytes reserved for speculative drafters or runtime headroom.
    pub extra_reserve_bytes: usize,
    /// Optional [`ExpertResidencyPolicy::Auto`]-only expert pool byte cap.
    pub auto_expert_pool_cap_bytes: Option<usize>,
    /// Optional [`ExpertHotsetProfile`] (v2 `sorted_mass`) for concave marginal-miss-bytes
    /// slot allocation across MoE layers.
    pub hotset_profile: Option<&'a ExpertHotsetProfile>,
    #[cfg(all(test, feature = "device-tests"))]
    force_pread_transport: bool,
}

impl Default for Inkling2OpenOptions<'_> {
    fn default() -> Self {
        Self {
            kv_config: Inkling2KvConfig::default(),
            extra_kernels: &[],
            compute_identity: false,
            residency_policy: ExpertResidencyPolicy::Auto,
            extra_reserve_bytes: 0,
            auto_expert_pool_cap_bytes: None,
            hotset_profile: None,
            #[cfg(all(test, feature = "device-tests"))]
            force_pread_transport: false,
        }
    }
}

impl<'a> Inkling2OpenOptions<'a> {
    /// Construct default open options (`Auto` residency, default KV sizing).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the dual-tier paged KV pool sizing configuration.
    pub const fn with_kv_config(mut self, kv_config: Inkling2KvConfig) -> Self {
        self.kv_config = kv_config;
        self
    }

    /// Set extra Metal kernel names to precompile on device open.
    pub const fn with_extra_kernels(mut self, extra_kernels: &'a [&'static str]) -> Self {
        self.extra_kernels = extra_kernels;
        self
    }

    /// Enable or disable deterministic `weight_identity` digest computation.
    pub const fn with_compute_identity(mut self, compute_identity: bool) -> Self {
        self.compute_identity = compute_identity;
        self
    }

    /// Set the MoE routed-expert UMA residency policy.
    pub const fn with_residency_policy(mut self, residency_policy: ExpertResidencyPolicy) -> Self {
        self.residency_policy = residency_policy;
        self
    }

    /// Reserve additional UMA bytes (e.g. for an attached speculative drafter).
    pub const fn with_extra_reserve_bytes(mut self, extra_reserve_bytes: usize) -> Self {
        self.extra_reserve_bytes = extra_reserve_bytes;
        self
    }

    /// Set an optional [`ExpertResidencyPolicy::Auto`]-only expert pool byte cap.
    pub const fn with_auto_expert_pool_cap_bytes(mut self, cap_bytes: Option<usize>) -> Self {
        self.auto_expert_pool_cap_bytes = cap_bytes;
        self
    }

    /// Attach an optional [`ExpertHotsetProfile`] (v2 `sorted_mass`) for concave
    /// marginal-miss-bytes slot allocation across MoE layers.
    pub const fn with_hotset_profile(
        mut self,
        hotset_profile: Option<&'a ExpertHotsetProfile>,
    ) -> Self {
        self.hotset_profile = hotset_profile;
        self
    }

    #[cfg(all(test, feature = "device-tests"))]
    const fn with_pread_transport(mut self, force_pread_transport: bool) -> Self {
        self.force_pread_transport = force_pread_transport;
        self
    }
}

/// Metal GPU model executor for `Inkling2Loop` (`Inkling-2-Mini`).
pub struct Inkling2Model {
    device: Device,
    config: Inkling2Config,
    kv_config: Inkling2KvConfig,
    activation_format: ActivationFormat,
    residency_plan: UmaResidencyPlan,
    schedule: LoopSchedule,
    swa_config: SwaWindowConfig,
    router_config: MoeRouterConfig,
    moe_activation: MoeActivationKind,
    visit_tiers: Vec<VisitKvTier>,
    num_global_visits: usize,
    num_local_visits: usize,
    global_kv_pool: Arc<KvPagePool>,
    local_kv_pool: Arc<KvPagePool>,
    embed: GpuEmbed,
    embed_norm: Buffer,
    final_norm: Buffer,
    lm_head: GpuLinear2d,
    output_query: Buffer,
    core_msg_queries: Vec<Buffer>,
    layers: Vec<GpuLayer>,
    moe_stream: Option<RefCell<Inkling2MoeStreamState>>,
    vision: Option<Inkling2VisionTower>,
    workspace: ForwardWorkspace,
    capture: Option<Inkling2CapturePlan>,
    #[cfg(test)]
    test_gemv_max_tokens: Option<usize>,
}

fn tree_lag_slot(
    row: usize,
    lag: usize,
    parent: &[i32],
    start_step: usize,
    ring_slots: usize,
) -> u32 {
    let mut cur = row as isize;
    let mut rem = lag;
    while rem > 0 && cur >= 0 {
        cur = parent[cur as usize] as isize;
        rem -= 1;
    }
    if cur >= 0 {
        ((start_step + cur as usize) % ring_slots) as u32
    } else {
        let hist_back = rem + 1;
        if start_step >= hist_back {
            ((start_step - hist_back) % ring_slots) as u32
        } else {
            u32::MAX
        }
    }
}

fn compact_sconv_ring_host(
    ring: &mut Buffer,
    meta: &ShortConvRingTracker,
    base_step: usize,
    accepted_rows: &[usize],
) -> Result<(), GpuError> {
    let row_bytes = meta.channels * 4;
    let mut staged = Vec::with_capacity(accepted_rows.len().saturating_sub(1));
    for &src_row in &accepted_rows[1..] {
        let src_slot = (base_step + src_row) % meta.ring_slots;
        staged.push(ring.read_range(src_slot * row_bytes, row_bytes)?);
    }
    for (idx, bytes) in staged.into_iter().enumerate() {
        let dst_slot = (base_step + idx + 1) % meta.ring_slots;
        ring.write_range(dst_slot * row_bytes, &bytes)?;
    }
    Ok(())
}

impl Inkling2Model {
    /// Execute one shared Virtual-Layer-First GPU forward pass across `lanes` (`1..=8`
    /// independent branching [`DraftTree`](https://docs.rs) verification trees, `1 <= lane.tokens.len() <= 16`),
    /// applying exact per-node causal-tree masks across `ShortConv` and paged relative-position
    /// attention, and invoke `after_logits(encoder, logits)` on the same open Metal command buffer.
    pub fn forward_trees_with<F>(
        &mut self,
        lanes: &mut [Inkling2TreeLane<'_>],
        after_logits: F,
    ) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        if lanes.is_empty() {
            return Err(ModelError::EmptyInput);
        }
        if lanes.len() > MAX_BATCHED_STATE_LANES {
            return Err(ModelError::InvalidRollback(format!(
                "forward_trees_with supports at most {MAX_BATCHED_STATE_LANES} lanes, got {}",
                lanes.len()
            )));
        }
        let t = &self.config.text;
        let gqa_ratio = t
            .num_attention_heads
            .checked_div(t.num_key_value_heads)
            .unwrap_or(0);
        if t.head_dim != 128 || !(1..=4).contains(&gqa_ratio) || t.sconv_kernel_size > 4 {
            return Err(ModelError::InvalidRollback(format!(
                "forward_trees_with requires head_dim=128, 1<=GQA<=4, sconv_kernel_size<=4 (got hd={}, gqa={gqa_ratio}, k={})",
                t.head_dim, t.sconv_kernel_size
            )));
        }
        let total_visits = self.schedule.total_virtual_layers()?;
        let vocab_size = t.vocab_size;
        let k_sc = t.sconv_kernel_size;

        let mut total_rows = 0usize;
        for lane in lanes.iter() {
            let w = lane.tokens.len();
            if w == 0 {
                return Err(ModelError::EmptyInput);
            }
            if w > MAX_SHORTCONV_BATCHED_ROWS {
                return Err(ModelError::InvalidRollback(format!(
                    "tree lane width {w} exceeds MAX_SHORTCONV_BATCHED_ROWS ({MAX_SHORTCONV_BATCHED_ROWS})"
                )));
            }
            if lane.parent.len() != w || lane.parent[0] != -1 {
                return Err(ModelError::InvalidRollback(
                    "tree lane parent slice must match tokens length with parent[0] == -1".into(),
                ));
            }
            for (r, &p) in lane.parent.iter().enumerate().skip(1) {
                if p < 0 || (p as usize) >= r {
                    return Err(ModelError::InvalidRollback(format!(
                        "invalid topological parent[{r}] = {p} in tree lane"
                    )));
                }
            }
            if lane.session.visits.len() != total_visits {
                return Err(ModelError::InvalidRollback(
                    "session visit count does not match model schedule".into(),
                ));
            }
            if !Arc::ptr_eq(&lane.session.global_kv.pool, &self.global_kv_pool)
                || !Arc::ptr_eq(&lane.session.local_kv.pool, &self.local_kv_pool)
            {
                return Err(ModelError::InvalidRollback(
                    "session KV page pools belong to a different Inkling2Model instance".into(),
                ));
            }
            if let Some(v0) = lane.session.visits.first() {
                let min_slots = k_sc.saturating_sub(1).saturating_add(w);
                if v0.k_sconv_meta.ring_slots < min_slots || v0.k_sconv_meta.spec_capacity < w {
                    return Err(ModelError::InvalidRollback(format!(
                        "session ShortConv spec_capacity ({}) too small for tree width {w}",
                        v0.k_sconv_meta.spec_capacity
                    )));
                }
            }
            for &tok in lane.tokens {
                if (tok as usize) >= vocab_size {
                    return Err(ModelError::TokenOutOfVocabulary {
                        token: tok,
                        vocab_size,
                    });
                }
            }
            total_rows = total_rows.checked_add(w).ok_or(SwaError::SizeOverflow)?;
        }

        self.ensure_workspace_capacity(total_rows, total_rows)?;
        for lane in lanes.iter_mut() {
            self.ensure_session_kv_for_write(lane.session, lane.tokens.len())?;
        }

        let any_branching = lanes
            .iter()
            .any(|l| l.parent.iter().enumerate().any(|(r, &p)| p != r as i32 - 1));
        let mut flat_tokens = Vec::with_capacity(total_rows);
        if any_branching {
            let mut sconv_slots_u32 = vec![0u32; lanes.len() * MAX_SHORTCONV_BATCHED_ROWS * 4];
            let mut attn_meta_u32 = vec![0u32; lanes.len() * MAX_SHORTCONV_BATCHED_ROWS * 2];

            for (li, lane) in lanes.iter().enumerate() {
                flat_tokens.extend_from_slice(lane.tokens);
                let w = lane.tokens.len();
                let start_step = lane.session.seq_len;
                let ring_slots = lane
                    .session
                    .visits
                    .first()
                    .map_or(MAX_SHORTCONV_BATCHED_ROWS + 4, |v| {
                        v.k_sconv_meta.ring_slots
                    });
                let mut depths = [0u32; MAX_SHORTCONV_BATCHED_ROWS];
                let mut masks = [0u32; MAX_SHORTCONV_BATCHED_ROWS];
                depths[0] = 0;
                masks[0] = 1;
                for r in 1..w {
                    let p = lane.parent[r] as usize;
                    depths[r] = depths[p] + 1;
                    masks[r] = masks[p] | (1u32 << r);
                }
                for r in 0..w {
                    let sc_base = (li * MAX_SHORTCONV_BATCHED_ROWS + r) * 4;
                    sconv_slots_u32[sc_base] =
                        tree_lag_slot(r, 1, lane.parent, start_step, ring_slots);
                    sconv_slots_u32[sc_base + 1] =
                        tree_lag_slot(r, 2, lane.parent, start_step, ring_slots);
                    sconv_slots_u32[sc_base + 2] =
                        tree_lag_slot(r, 3, lane.parent, start_step, ring_slots);
                    sconv_slots_u32[sc_base + 3] = ((start_step + r) % ring_slots) as u32;

                    let am_base = (li * MAX_SHORTCONV_BATCHED_ROWS + r) * 2;
                    attn_meta_u32[am_base] = depths[r];
                    attn_meta_u32[am_base + 1] = masks[r];
                }
            }
            self.workspace
                .tree_sconv_slots
                .write_u32(&sconv_slots_u32)?;
            self.workspace.tree_attn_meta.write_u32(&attn_meta_u32)?;
        } else {
            for lane in lanes.iter() {
                flat_tokens.extend_from_slice(lane.tokens);
            }
        }
        self.workspace.token_ids.write_u32(&flat_tokens)?;

        let _guard = self.device.active_work_guard();
        {
            let mut specs = Vec::with_capacity(lanes.len());
            let mut row_off = 0usize;
            for lane in lanes.iter() {
                let rows = lane.tokens.len();
                specs.push(LaneExecSpec {
                    session: lane.session,
                    row_offset: row_off,
                    rows,
                    start_pos: lane.session.seq_len,
                    page_table_slot: 0,
                });
                row_off += rows;
            }
            let mut enc = if self.is_fully_promoted_resident() {
                self.device.encode()?
            } else {
                self.device.encode_plain()?
            };
            let encode_res = (|| -> Result<(), ModelError> {
                self.encode_forward_graph(
                    &mut enc,
                    &specs,
                    InklingTokenInput::WorkspaceSlot(0),
                    &[],
                    total_rows,
                    LogitMode::AllRows,
                    None,
                    any_branching,
                )?;
                let logits = self.logits_buffer_rows(total_rows.max(1))?;
                after_logits(&enc, &logits)?;
                Ok(())
            })();
            if let Err(err) = encode_res {
                if enc.finish().is_ok() {
                    self.release_moe_pins_after_drain();
                } else {
                    self.poison_moe_stream();
                }
                return Err(err);
            }
            if let Err(err) = enc.finish() {
                self.poison_moe_stream();
                return Err(err.into());
            }
            self.advance_moe_completed_epochs();

            for lane in lanes.iter_mut() {
                let rows = lane.tokens.len();
                for visit in &mut lane.session.visits {
                    visit.k_sconv_meta.step_count += rows;
                    visit.v_sconv_meta.step_count += rows;
                    visit.attn_sconv_meta.step_count += rows;
                    visit.mlp_sconv_meta.step_count += rows;
                }
                lane.session.seq_len += rows;
                let retain = lane
                    .session
                    .local_kv
                    .retain_tokens
                    .saturating_add(lane.session.checkpoint_holdback_tokens);
                let min_live = lane.session.seq_len.saturating_sub(retain);
                lane.session.local_kv.trim_before_token(min_live);
            }
            Ok(())
        }
    }

    /// Execute a full 1-sync/round speculative tree verification step in ONE Metal command
    /// buffer with zero host readback between drafting and target verification:
    ///
    /// 1. Fuses any per-lane `pending_compaction` (KV pages, `ShortConv` arena, capture slots),
    /// 2. Invokes `before_verify(enc, vocab_ref, capture_plan)` on the same open `Encoder`
    ///    (for DFlash2 deferred context commits, drafter forward, `select_tree_scores`, and
    ///    `encode_draft_select_tree`),
    /// 3. Packs `gpu_tree` outputs directly into `ws.token_ids`, `ws.tree_attn_meta`, and
    ///    `ws.tree_sconv_slots` via `pack_relpos_gpu_tree_inputs`,
    /// 4. Executes the Virtual-Layer-First target tree forward pass (`encode_forward_graph`),
    /// 5. Invokes `after_logits(enc, logits)` on the same open `Encoder` (for GPU rejection
    ///    sampling or greedy argmax), and
    /// 6. Performs ONE single `enc.finish()` sync, returning the per-lane pre-verify snapshots
    ///    anchored at each lane's logical start position.
    pub fn forward_tree_batched_from_gpu_tree_with<FB, FA>(
        &mut self,
        lanes: &mut [Inkling2GpuTreeLane<'_>],
        gpu_tree: Inkling2GpuTreeBuffers<'_>,
        before_verify: FB,
        after_logits: FA,
    ) -> Result<Vec<Inkling2GpuSnapshot>, ModelError>
    where
        FB: FnOnce(
            &Encoder<'_>,
            Inkling2VocabRef<'_>,
            Option<&Inkling2CapturePlan>,
        ) -> Result<(), GpuError>,
        FA: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        if lanes.is_empty() {
            return Err(ModelError::EmptyInput);
        }
        if lanes.len() > MAX_BATCHED_STATE_LANES {
            return Err(ModelError::InvalidRollback(format!(
                "forward_tree_batched_from_gpu_tree_with supports at most {MAX_BATCHED_STATE_LANES} lanes, got {}",
                lanes.len()
            )));
        }
        if !self.device.supports_pack_relpos_gpu_tree_inputs() {
            return Err(ModelError::Gpu(GpuError::Encode(
                "pack_relpos_gpu_tree_inputs kernel is not loaded on this device".into(),
            )));
        }
        let t = &self.config.text;
        let gqa_ratio = t
            .num_attention_heads
            .checked_div(t.num_key_value_heads)
            .unwrap_or(0);
        if t.head_dim != 128 || !(1..=4).contains(&gqa_ratio) || t.sconv_kernel_size > 4 {
            return Err(ModelError::InvalidRollback(format!(
                "forward_tree_batched_from_gpu_tree_with requires head_dim=128, 1<=GQA<=4, sconv_kernel_size<=4 (got hd={}, gqa={gqa_ratio}, k={})",
                t.head_dim, t.sconv_kernel_size
            )));
        }
        let total_visits = self.schedule.total_virtual_layers()?;
        let k_sc = t.sconv_kernel_size;

        let mut total_rows = 0usize;
        let mut start_positions = Vec::with_capacity(lanes.len());
        let mut snapshots = Vec::with_capacity(lanes.len());
        let mut pack_lanes = Vec::with_capacity(lanes.len());

        for lane in lanes.iter() {
            let w = lane.width;
            if w == 0 {
                return Err(ModelError::EmptyInput);
            }
            if w > DRAFT_SELECT_MAX_WIDTH {
                return Err(ModelError::InvalidRollback(format!(
                    "GPU tree lane width {w} exceeds DRAFT_SELECT_MAX_WIDTH ({DRAFT_SELECT_MAX_WIDTH})"
                )));
            }
            if lane.session.visits.len() != total_visits {
                return Err(ModelError::InvalidRollback(
                    "session visit count does not match model schedule".into(),
                ));
            }
            if !Arc::ptr_eq(&lane.session.global_kv.pool, &self.global_kv_pool)
                || !Arc::ptr_eq(&lane.session.local_kv.pool, &self.local_kv_pool)
            {
                return Err(ModelError::InvalidRollback(
                    "session KV page pools belong to a different Inkling2Model instance".into(),
                ));
            }
            let (start_pos, snap) = if let Some(ptc) = lane.pending_compaction {
                if ptc.accepted_rows.is_empty()
                    || ptc.accepted_rows.len() > MAX_SHORTCONV_BATCHED_ROWS
                    || ptc.accepted_rows[0] != 0
                    || ptc.accepted_rows.windows(2).any(|pair| pair[0] >= pair[1])
                {
                    return Err(ModelError::InvalidRollback(format!(
                        "fused compaction requires strictly increasing accepted_rows[0]==0 (<= {MAX_SHORTCONV_BATCHED_ROWS}), got {:?}",
                        ptc.accepted_rows
                    )));
                }
                if ptc.snapshot.visits.len() != total_visits {
                    return Err(ModelError::InvalidRollback(
                        "compaction snapshot visit count mismatch".into(),
                    ));
                }
                let drafted = lane
                    .session
                    .seq_len
                    .checked_sub(ptc.snapshot.seq_len)
                    .ok_or_else(|| {
                        ModelError::InvalidRollback(
                            "compaction snapshot seq_len exceeds session seq_len".into(),
                        )
                    })?;
                let max_row = *ptc.accepted_rows.last().unwrap_or(&0);
                if max_row >= drafted {
                    return Err(ModelError::InvalidRollback(format!(
                        "accepted tree row {max_row} >= verified width {drafted}"
                    )));
                }
                let is_non_contig = ptc.accepted_rows.iter().enumerate().any(|(i, &r)| r != i);
                if is_non_contig && !lane.session.has_sconv_arena() {
                    return Err(ModelError::InvalidRollback(
                        "fused single-CB tree compaction requires session sconv_arena".into(),
                    ));
                }
                if let Some((v0, s0)) = lane.session.visits.first().zip(ptc.snapshot.visits.first())
                {
                    let mut probe = v0.k_sconv_meta;
                    probe.rewind_keep(s0.k_sconv_step, ptc.accepted_rows.len())?;
                }
                let keep = ptc.accepted_rows.len();
                let logical_pos = ptc
                    .snapshot
                    .seq_len
                    .checked_add(keep)
                    .ok_or(SwaError::SizeOverflow)?;
                let next_snap = Inkling2GpuSnapshot {
                    seq_len: logical_pos,
                    max_draft_tokens: w,
                    swa_window_size: lane.session.swa_config.window_size,
                    visits: ptc
                        .snapshot
                        .visits
                        .iter()
                        .map(|v| VisitGpuSnapshot {
                            k_sconv_step: v.k_sconv_step + keep,
                            v_sconv_step: v.v_sconv_step + keep,
                            attn_sconv_step: v.attn_sconv_step + keep,
                            mlp_sconv_step: v.mlp_sconv_step + keep,
                        })
                        .collect(),
                };
                (logical_pos, next_snap)
            } else {
                (lane.session.seq_len, lane.session.snapshot_for_draft(w))
            };

            let ring_slots = if let Some(v0) = lane.session.visits.first() {
                let min_slots = k_sc.saturating_sub(1).saturating_add(w);
                if v0.k_sconv_meta.ring_slots < min_slots || v0.k_sconv_meta.spec_capacity < w {
                    return Err(ModelError::InvalidRollback(format!(
                        "session ShortConv spec_capacity ({}) too small for GPU tree width {w}",
                        v0.k_sconv_meta.spec_capacity
                    )));
                }
                v0.k_sconv_meta.ring_slots
            } else {
                MAX_SHORTCONV_BATCHED_ROWS + 4
            };

            pack_lanes.push(RelPosGpuTreePackLane {
                fixed_width: w,
                row_offset: total_rows,
                start_step: start_pos,
                ring_slots,
            });
            start_positions.push(start_pos);
            snapshots.push(snap);
            total_rows = total_rows.checked_add(w).ok_or(SwaError::SizeOverflow)?;
        }

        self.ensure_workspace_capacity(total_rows, total_rows)?;
        for (lane, &start_pos) in lanes.iter_mut().zip(start_positions.iter()) {
            self.ensure_session_kv_for_write_at_slot(lane.session, start_pos, lane.width, 0)?;
        }

        let _guard = self.device.active_work_guard();
        {
            let mut specs = Vec::with_capacity(lanes.len());
            let mut comp_items: Vec<(&Inkling2GpuSession, &Inkling2GpuSnapshot, &[usize], usize)> =
                Vec::new();
            let mut row_off = 0usize;
            for (lane, &start_pos) in lanes.iter().zip(start_positions.iter()) {
                if let Some(ptc) = lane.pending_compaction {
                    comp_items.push((
                        &*lane.session,
                        ptc.snapshot,
                        ptc.accepted_rows,
                        ptc.capture_row_offset,
                    ));
                }
                specs.push(LaneExecSpec {
                    session: lane.session,
                    row_offset: row_off,
                    rows: lane.width,
                    start_pos,
                    page_table_slot: 0,
                });
                row_off += lane.width;
            }
            // Two-part overlapped submission on the serial Metal queue:
            // Part 1 encodes previous-round compaction, drafter forward, and GPU tree
            // selection and commits immediately (`finish_deferred`) so the GPU starts
            // executing Part 1 while this thread encodes Part 2 (target verify + GPU
            // rejection sampling) in parallel, hiding CPU command-encoding latency.
            let part1_enc = if self.is_fully_promoted_resident() {
                self.device.encode()?
            } else {
                self.device.encode_plain()?
            };
            let part1_res = (|| -> Result<(), ModelError> {
                if !comp_items.is_empty() {
                    let _ = self.encode_compact_accepted_trees_ref(&part1_enc, &comp_items)?;
                }
                before_verify(&part1_enc, self.vocabulary_ref(), self.capture.as_ref())?;
                Ok(())
            })();
            if let Err(err) = part1_res {
                if part1_enc.finish().is_ok() {
                    self.release_moe_pins_after_drain();
                } else {
                    self.poison_moe_stream();
                }
                return Err(err);
            }
            let part1_commit = match part1_enc.finish_deferred() {
                Ok(handle) => handle,
                Err(err) => {
                    self.poison_moe_stream();
                    return Err(err.into());
                }
            };

            let mut enc = if self.is_fully_promoted_resident() {
                self.device.encode()?
            } else {
                self.device.encode_plain()?
            };
            let encode_res = (|| -> Result<(), ModelError> {
                encode_pack_relpos_gpu_tree_inputs(
                    &enc,
                    &pack_lanes,
                    RelPosGpuTreePackBuffers {
                        verify_tokens: gpu_tree.verify_tokens,
                        verify_parent: gpu_tree.verify_parent,
                        verify_depths: gpu_tree.verify_depths,
                        verify_anc_masks: gpu_tree.verify_anc_masks,
                        verify_width: gpu_tree.verify_width,
                        token_ids: &self.workspace.token_ids,
                        tree_attn_meta: &self.workspace.tree_attn_meta,
                        tree_sconv_slots: &self.workspace.tree_sconv_slots,
                    },
                )?;
                self.encode_forward_graph(
                    &mut enc,
                    &specs,
                    InklingTokenInput::WorkspaceSlot(0),
                    &[],
                    total_rows,
                    LogitMode::AllRows,
                    None,
                    true,
                )?;
                let logits = self.logits_buffer_rows(total_rows.max(1))?;
                after_logits(&enc, &logits)?;
                Ok(())
            })();
            if let Err(err) = encode_res {
                let part2_ok = enc.finish().is_ok();
                let part1_ok = part1_commit.wait().is_ok();
                if part2_ok && part1_ok {
                    self.release_moe_pins_after_drain();
                } else {
                    self.poison_moe_stream();
                }
                return Err(err);
            }
            if let Err(err) = enc.finish() {
                let _ = part1_commit.wait();
                self.poison_moe_stream();
                return Err(err.into());
            }
            if let Err(err) = part1_commit.wait() {
                self.poison_moe_stream();
                return Err(err.into());
            }
            self.advance_moe_completed_epochs();

            for (lane, snap) in lanes.iter_mut().zip(snapshots.iter()) {
                let old_seq_len = lane.session.seq_len;
                let rows = lane.width;
                let new_seq_len = snap.seq_len + rows;
                for (visit, sv) in lane.session.visits.iter_mut().zip(snap.visits.iter()) {
                    visit.k_sconv_meta.step_count = sv.k_sconv_step + rows;
                    visit.v_sconv_meta.step_count = sv.v_sconv_step + rows;
                    visit.attn_sconv_meta.step_count = sv.attn_sconv_step + rows;
                    visit.mlp_sconv_meta.step_count = sv.mlp_sconv_step + rows;
                }
                lane.session.seq_len = new_seq_len;
                if new_seq_len < old_seq_len {
                    lane.session.global_kv.truncate_to_position(new_seq_len);
                    lane.session.local_kv.truncate_to_position(new_seq_len);
                }
                let retain = lane
                    .session
                    .local_kv
                    .retain_tokens
                    .saturating_add(lane.session.checkpoint_holdback_tokens);
                let min_live = lane.session.seq_len.saturating_sub(retain);
                lane.session.local_kv.trim_before_token(min_live);
            }
            Ok(snapshots)
        }
    }

    fn encode_compact_accepted_trees_ref(
        &self,
        enc: &Encoder<'_>,
        lanes: &[(&Inkling2GpuSession, &Inkling2GpuSnapshot, &[usize], usize)],
    ) -> Result<bool, ModelError> {
        let total_visits = self.schedule.total_virtual_layers()?;
        let mut any_non_contiguous = false;
        for &(session, snapshot, accepted_rows, _) in lanes.iter() {
            if accepted_rows.is_empty()
                || accepted_rows.len() > MAX_SHORTCONV_BATCHED_ROWS
                || accepted_rows[0] != 0
                || accepted_rows.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(ModelError::InvalidRollback(format!(
                    "compact_accepted_trees requires strictly increasing accepted_rows[0]==0 (<= {MAX_SHORTCONV_BATCHED_ROWS}), got {accepted_rows:?}"
                )));
            }
            if session.visits.len() != total_visits || snapshot.visits.len() != total_visits {
                return Err(ModelError::InvalidRollback(
                    "session or snapshot visit count mismatch in compact_accepted_trees".into(),
                ));
            }
            if !Arc::ptr_eq(&session.global_kv.pool, &self.global_kv_pool)
                || !Arc::ptr_eq(&session.local_kv.pool, &self.local_kv_pool)
            {
                return Err(ModelError::InvalidRollback(
                    "session KV pools belong to a different Inkling2Model instance".into(),
                ));
            }
            let drafted = session
                .seq_len
                .checked_sub(snapshot.seq_len)
                .ok_or_else(|| {
                    ModelError::InvalidRollback(
                        "snapshot seq_len exceeds session seq_len in compact_accepted_trees".into(),
                    )
                })?;
            let max_row = *accepted_rows.last().unwrap_or(&0);
            if max_row >= drafted {
                return Err(ModelError::InvalidRollback(format!(
                    "accepted tree row {max_row} >= verified width {drafted}"
                )));
            }
            if let Some((v0, s0)) = session.visits.first().zip(snapshot.visits.first()) {
                let mut probe = v0.k_sconv_meta;
                probe.rewind_keep(s0.k_sconv_step, accepted_rows.len())?;
            }
            if accepted_rows.iter().enumerate().any(|(i, &r)| r != i) {
                any_non_contiguous = true;
            }
        }
        if !any_non_contiguous {
            return Ok(false);
        }

        for &(session, snapshot, accepted_rows, _) in lanes.iter() {
            if accepted_rows.iter().enumerate().all(|(i, &r)| r == i) {
                continue;
            }
            let base_pos = snapshot.seq_len;
            if self.num_global_visits > 0 {
                encode_kv_compact_tree_paged(
                    enc,
                    self.global_kv_pool.layout(),
                    self.global_kv_pool.buffer(),
                    session.global_kv.page_table_slot(0),
                    base_pos,
                    accepted_rows,
                )?;
            }
            if self.num_local_visits > 0 {
                encode_kv_compact_tree_paged(
                    enc,
                    self.local_kv_pool.layout(),
                    self.local_kv_pool.buffer(),
                    session.local_kv.page_table_slot(0),
                    base_pos,
                    accepted_rows,
                )?;
            }
            if let Some(arena) = &session.sconv_arena {
                let ring_slots = session
                    .visits
                    .first()
                    .map_or(1, |v| v.k_sconv_meta.ring_slots);
                encode_shortconv_compact_tree(
                    enc,
                    arena,
                    2 * total_visits,
                    session.kv_dim,
                    2 * total_visits,
                    self.config.text.hidden_size,
                    ring_slots,
                    base_pos,
                    accepted_rows,
                )?;
            }
        }
        if let Some(cap) = self.capture.as_ref().filter(|c| c.enabled) {
            let d = cap.hidden_size;
            for slot in &cap.slots {
                let mut stage_row = 0usize;
                for &(_, _, accepted_rows, capture_row_offset) in lanes.iter() {
                    if accepted_rows.iter().enumerate().all(|(i, &r)| r == i) {
                        continue;
                    }
                    let tail = accepted_rows.len() - 1;
                    if capture_row_offset.saturating_add(*accepted_rows.last().unwrap_or(&0) + 1)
                        <= cap.max_rows
                        && stage_row + tail <= 3 * self.workspace.max_batch
                    {
                        for (k_idx, &src_r) in accepted_rows[1..].iter().enumerate() {
                            let src = slot.f32_rows(capture_row_offset + src_r, 1, d)?;
                            let dst =
                                self.workspace
                                    .attn_in_buf
                                    .f32_rows(stage_row + k_idx, 1, d)?;
                            encode_copy_f32(enc, &src, &dst, d)?;
                        }
                        stage_row += tail;
                    }
                }
                if stage_row > 0 {
                    enc.buffer_barrier(&self.workspace.attn_in_buf);
                    enc.buffer_barrier(slot);
                    let mut stage_cursor = 0usize;
                    for &(_, _, accepted_rows, capture_row_offset) in lanes.iter() {
                        if accepted_rows.iter().enumerate().all(|(i, &r)| r == i) {
                            continue;
                        }
                        let tail = accepted_rows.len() - 1;
                        if capture_row_offset
                            .saturating_add(*accepted_rows.last().unwrap_or(&0) + 1)
                            <= cap.max_rows
                            && stage_cursor + tail <= 3 * self.workspace.max_batch
                        {
                            let src = self.workspace.attn_in_buf.f32_rows(stage_cursor, tail, d)?;
                            let dst = slot.f32_rows(capture_row_offset + 1, tail, d)?;
                            encode_copy_f32(enc, &src, &dst, tail * d)?;
                            stage_cursor += tail;
                        }
                    }
                    enc.buffer_barrier(slot);
                }
            }
        }
        Ok(true)
    }

    /// Validate `lanes` and encode accepted-tree KV page (`Global` + `Local` SWA),
    /// `ShortConv` arena, and capture-slot compactions onto an caller-supplied `enc`
    /// without closing the command buffer (enabling fusion with the next drafter pass).
    ///
    /// Call [`Self::finish_compact_accepted_trees`] after `enc.finish()` succeeds to
    /// advance/rewind CPU session metadata.
    pub fn encode_compact_accepted_trees(
        &self,
        enc: &Encoder<'_>,
        lanes: &[Inkling2TreeCompaction<'_>],
    ) -> Result<bool, ModelError> {
        let refs: Vec<(&Inkling2GpuSession, &Inkling2GpuSnapshot, &[usize], usize)> = lanes
            .iter()
            .map(|item| {
                (
                    &*item.session,
                    item.snapshot,
                    item.accepted_rows,
                    item.capture_row_offset,
                )
            })
            .collect();
        self.encode_compact_accepted_trees_ref(enc, &refs)
    }

    /// Finalize host fallback ring compaction (when `sconv_arena` is unaligned) and rewind
    /// each session to `snapshot.seq_len() + accepted_rows.len()` after GPU compaction finishes.
    pub fn finish_compact_accepted_trees(
        &self,
        lanes: &mut [Inkling2TreeCompaction<'_>],
        had_non_contiguous: bool,
    ) -> Result<(), ModelError> {
        if had_non_contiguous {
            for item in lanes.iter_mut() {
                if item.session.sconv_arena.is_none()
                    && item.accepted_rows.iter().enumerate().any(|(i, &r)| r != i)
                {
                    let base_pos = item.snapshot.seq_len;
                    for visit in &mut item.session.visits {
                        compact_sconv_ring_host(
                            &mut visit.k_sconv_ring,
                            &visit.k_sconv_meta,
                            base_pos,
                            item.accepted_rows,
                        )?;
                        compact_sconv_ring_host(
                            &mut visit.v_sconv_ring,
                            &visit.v_sconv_meta,
                            base_pos,
                            item.accepted_rows,
                        )?;
                        compact_sconv_ring_host(
                            &mut visit.attn_sconv_ring,
                            &visit.attn_sconv_meta,
                            base_pos,
                            item.accepted_rows,
                        )?;
                        compact_sconv_ring_host(
                            &mut visit.mlp_sconv_ring,
                            &visit.mlp_sconv_meta,
                            base_pos,
                            item.accepted_rows,
                        )?;
                    }
                }
            }
        }
        for item in lanes.iter_mut() {
            item.session
                .rewind_keep(item.snapshot, item.accepted_rows.len())?;
        }
        Ok(())
    }

    /// Compact accepted tree KV pages (`Global` + `Local` SWA) and all `ShortConv` rings
    /// across `lanes` in a single Metal command buffer (zero GPU launches when every lane's
    /// accepted path is already a contiguous prefix `0..K`), then rewind each session to
    /// `snapshot.seq_len() + accepted_rows.len()`.
    pub fn compact_accepted_trees(
        &self,
        lanes: &mut [Inkling2TreeCompaction<'_>],
    ) -> Result<(), ModelError> {
        let any_non_contiguous = lanes
            .iter()
            .any(|item| item.accepted_rows.iter().enumerate().any(|(i, &r)| r != i));
        if any_non_contiguous {
            let _guard = self.device.active_work_guard();
            let enc = self.device.encode()?;
            let encode_res = self.encode_compact_accepted_trees(&enc, lanes);
            if let Err(err) = encode_res {
                let _ = enc.finish();
                return Err(err);
            }
            enc.finish()?;
        } else {
            // Still run validation on all lanes when contiguous:
            let enc = self.device.encode_plain()?;
            let res = self.encode_compact_accepted_trees(&enc, lanes);
            let _ = enc.finish();
            res?;
        }
        self.finish_compact_accepted_trees(lanes, any_non_contiguous)
    }

    /// Single-session convenience wrapper around [`Self::compact_accepted_trees`].
    pub fn compact_accepted_tree(
        &self,
        session: &mut Inkling2GpuSession,
        snapshot: &Inkling2GpuSnapshot,
        accepted_rows: &[usize],
    ) -> Result<(), ModelError> {
        let mut single = [Inkling2TreeCompaction {
            session,
            snapshot,
            accepted_rows,
            capture_row_offset: 0,
        }];
        self.compact_accepted_trees(&mut single)
    }
}

impl Inkling2Model {
    /// Open `config.json` and safetensors shards from `directory` onto the default Metal GPU.
    pub fn open(directory: impl AsRef<Path>) -> Result<Self, ModelError> {
        let (model, _) = Self::open_with_kernels(directory, &[], false)?;
        Ok(model)
    }

    /// Open `directory` onto the default Metal GPU, precompiling `extra_kernels`
    /// alongside [`required_loop_ops_kernels`] and optionally computing `weight_identity`.
    pub fn open_with_kernels(
        directory: impl AsRef<Path>,
        extra_kernels: &[&'static str],
        compute_identity: bool,
    ) -> Result<(Self, Option<String>), ModelError> {
        Self::open_with_kv_and_kernels(
            directory,
            Inkling2KvConfig::default(),
            extra_kernels,
            compute_identity,
        )
    }

    /// Open `directory` onto the default Metal GPU with explicit [`Inkling2KvConfig`]
    /// dual-pool sizing (`Global` + `Local` SWA `KvPagePool`s).
    pub fn open_with_kv_and_kernels(
        directory: impl AsRef<Path>,
        kv_config: Inkling2KvConfig,
        extra_kernels: &[&'static str],
        compute_identity: bool,
    ) -> Result<(Self, Option<String>), ModelError> {
        Self::open_with_options(
            directory,
            Inkling2OpenOptions::new()
                .with_kv_config(kv_config)
                .with_extra_kernels(extra_kernels)
                .with_compute_identity(compute_identity),
        )
    }

    /// Open `directory` onto the default Metal GPU with explicit [`Inkling2KvConfig`]
    /// and [`ExpertResidencyPolicy`].
    pub fn open_with_residency(
        directory: impl AsRef<Path>,
        kv_config: Inkling2KvConfig,
        residency_policy: ExpertResidencyPolicy,
        extra_kernels: &[&'static str],
        compute_identity: bool,
    ) -> Result<(Self, Option<String>), ModelError> {
        Self::open_with_options(
            directory,
            Inkling2OpenOptions::new()
                .with_kv_config(kv_config)
                .with_residency_policy(residency_policy)
                .with_extra_kernels(extra_kernels)
                .with_compute_identity(compute_identity),
        )
    }

    /// Open `directory` onto the default Metal GPU using [`Inkling2OpenOptions`].
    pub fn open_with_options(
        directory: impl AsRef<Path>,
        options: Inkling2OpenOptions<'_>,
    ) -> Result<(Self, Option<String>), ModelError> {
        if options.kv_config.kv_format == KvFormat::HqK4V3 {
            return Err(ModelError::Gpu(GpuError::Encode(
                "inkling2 does not support KvFormat::HqK4V3; use bf16, int8, or fp32".into(),
            )));
        }
        let dir = directory.as_ref();
        let config = Inkling2Config::from_path(&dir.join("config.json"))?;
        let weights = Inkling2Weights::open(dir)?;
        let identity = if options.compute_identity {
            Some(weights.weight_identity()?)
        } else {
            None
        };
        let mut kernels = required_loop_ops_kernels();
        for &k in EXTRA_SMALL_M_KERNELS {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        for &k in RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        for &k in metal::metallib::MOE_SPLIT_GROUPED_KERNELS {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        let has_vision_weights = match &config.vision {
            Some(vis_cfg) => weights.map_vision(vis_cfg)?.is_some(),
            None => false,
        };
        if has_vision_weights {
            for &k in INKLING_VISION_KERNELS {
                if !kernels.contains(&k) {
                    kernels.push(k);
                }
            }
        }
        for &k in options.extra_kernels {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        let device = Device::open(&kernels)?;
        let model = Self::from_weights_with_residency_impl(
            device,
            config,
            &weights,
            options.kv_config,
            options.residency_policy,
            options.extra_reserve_bytes,
            options.auto_expert_pool_cap_bytes,
            options.hotset_profile,
            #[cfg(all(test, feature = "device-tests"))]
            options.force_pread_transport,
        )?;
        Ok((model, identity))
    }

    /// Upload a validated [`Inkling2Weights`] checkpoint (`Q4`/`Q5`/`Q6`/`Q8`/`BF16`/`F32`)
    /// onto `device` with default dual-pool KV sizing.
    pub fn from_weights(
        device: Device,
        config: Inkling2Config,
        weights: &Inkling2Weights,
    ) -> Result<Self, ModelError> {
        Self::from_weights_with_kv(device, config, weights, Inkling2KvConfig::default())
    }

    /// Upload a validated [`Inkling2Weights`] checkpoint onto `device` with explicit
    /// [`Inkling2KvConfig`] dual-tier (`Global` + O(1) `Local` SWA) `KvPagePool` sizing.
    pub fn from_weights_with_kv(
        device: Device,
        config: Inkling2Config,
        weights: &Inkling2Weights,
        kv_config: Inkling2KvConfig,
    ) -> Result<Self, ModelError> {
        Self::from_weights_with_residency(
            device,
            config,
            weights,
            kv_config,
            ExpertResidencyPolicy::Auto,
            0,
        )
    }

    /// Upload a validated [`Inkling2Weights`] checkpoint onto `device` with explicit
    /// [`Inkling2KvConfig`], [`ExpertResidencyPolicy`], and optional extra UMA reserve bytes.
    pub fn from_weights_with_residency(
        device: Device,
        config: Inkling2Config,
        weights: &Inkling2Weights,
        kv_config: Inkling2KvConfig,
        residency_policy: ExpertResidencyPolicy,
        extra_reserve_bytes: usize,
    ) -> Result<Self, ModelError> {
        Self::from_weights_with_residency_impl(
            device,
            config,
            weights,
            kv_config,
            residency_policy,
            extra_reserve_bytes,
            None,
            None,
            #[cfg(all(test, feature = "device-tests"))]
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_weights_with_residency_impl(
        device: Device,
        config: Inkling2Config,
        weights: &Inkling2Weights,
        mut kv_config: Inkling2KvConfig,
        residency_policy: ExpertResidencyPolicy,
        extra_reserve_bytes: usize,
        auto_expert_pool_cap_bytes: Option<usize>,
        hotset_profile: Option<&ExpertHotsetProfile>,
        #[cfg(all(test, feature = "device-tests"))] force_pread_transport: bool,
    ) -> Result<Self, ModelError> {
        let schedule = config.loop_schedule()?;
        let swa_config = config.swa_window_config()?;
        let router_config = config.moe_router_config()?;
        let moe_activation = match config.moe_activation() {
            MoeActivation::SwiGlu => MoeActivationKind::SwiGlu,
            MoeActivation::Situ {
                gate_softcap,
                up_softcap,
            } => MoeActivationKind::Situ {
                gate_softcap,
                up_softcap,
            },
        };

        let total_visits = schedule.total_virtual_layers()?;
        let mut visit_tiers = Vec::with_capacity(total_visits);
        let mut num_global_visits = 0usize;
        let mut num_local_visits = 0usize;
        for v in 0..total_visits {
            let phys = schedule.physical_layer(v)?;
            if config.text.is_local_layer(phys) {
                visit_tiers.push(VisitKvTier::Local(num_local_visits));
                num_local_visits += 1;
            } else {
                visit_tiers.push(VisitKvTier::Global(num_global_visits));
                num_global_visits += 1;
            }
        }

        kv_config.page_size = kv_config.page_size.max(1);
        kv_config.context_limit = kv_config.context_limit.max(kv_config.page_size);
        kv_config.max_concurrency = kv_config.max_concurrency.max(1);
        let page_size = kv_config.page_size;

        let global_layout = KvPoolLayout::new(
            kv_config.kv_format,
            num_global_visits.max(1),
            page_size,
            config.text.num_key_value_heads,
            config.text.head_dim,
        )?;
        let local_layout = KvPoolLayout::new(
            kv_config.kv_format,
            num_local_visits.max(1),
            page_size,
            config.text.num_key_value_heads,
            config.text.head_dim,
        )?;

        let conc = kv_config.max_concurrency;
        let base_ctx_pages = kv_config.context_limit.div_ceil(page_size).max(4);
        let hot_bytes = usize::try_from(kv_config.prefix_hot_bytes).unwrap_or(usize::MAX);
        let per_lane_global = base_ctx_pages.min(96);
        let hot_global_pages = compute_hot_global_pages(
            num_global_visits,
            hot_bytes,
            global_layout.slot_bytes(),
            base_ctx_pages,
        );
        let max_hot_local = base_ctx_pages.clamp(1024, 2048);
        let hot_local_pages = if num_local_visits == 0 || hot_bytes == 0 {
            0
        } else {
            (hot_bytes / 2 / local_layout.slot_bytes().max(1)).clamp(16, max_hot_local)
        };

        let global_pages = kv_config.global_pages.unwrap_or_else(|| {
            if num_global_visits == 0 {
                1
            } else {
                base_ctx_pages
                    .max(conc.saturating_mul(per_lane_global))
                    .saturating_add(hot_global_pages)
            }
        });
        let window_pages = config
            .text
            .sliding_window_size
            .min(kv_config.context_limit)
            .div_ceil(page_size)
            .max(2);
        let spec_pages = SCONV_TREE_SPEC_CAPACITY
            .max(DEFAULT_SPEC_CAPACITY)
            .div_ceil(page_size)
            + 1;
        let cold_chunk_pages = 1152usize.min(kv_config.context_limit).div_ceil(page_size);
        let local_pages = kv_config.local_pages.unwrap_or_else(|| {
            if num_local_visits == 0 {
                1
            } else {
                conc.saturating_mul(window_pages + spec_pages)
                    .saturating_add(cold_chunk_pages)
                    .saturating_add(hot_local_pages)
            }
        });

        let mapped = weights.map_architecture(&config)?;
        let disk_index = weights.build_expert_disk_index()?;
        if disk_index.len() != mapped.layers.len() {
            return Err(WeightsError::ShapeDisagreement {
                key: "mlp.experts".to_string(),
                reason: format!(
                    "expert disk index count ({}) disagrees with mapped layer count ({})",
                    disk_index.len(),
                    mapped.layers.len()
                ),
            }
            .into());
        }

        let initial_ws_batch = if config.text.hidden_size >= 512 {
            1088usize.min(kv_config.context_limit.max(MAX_MOE_INDIRECT_GEMV_TOKENS))
        } else {
            MAX_MOE_INDIRECT_GEMV_TOKENS
        };
        let kv_reserve_bytes = global_pages
            .max(1)
            .saturating_mul(global_layout.slot_bytes())
            .saturating_add(local_pages.max(1).saturating_mul(local_layout.slot_bytes()));
        let ws_reserve_bytes = ForwardWorkspace::estimated_bytes(
            &device,
            &config,
            initial_ws_batch,
            INITIAL_LOGIT_ROWS_CAPACITY,
        );
        let fixed_non_expert_bytes = weights
            .non_expert_weight_bytes_from_index(&disk_index)?
            .saturating_add(kv_reserve_bytes)
            .saturating_add(ws_reserve_bytes)
            .saturating_add(extra_reserve_bytes);

        let k_stage = router_config.top_k;
        let max_split_expert_bytes =
            Inkling2Weights::max_split_expert_staging_bytes_from_index(&disk_index);
        let shared_staging_bytes = if max_split_expert_bytes > 0 {
            MoeSplitStagingBuffer::required_bytes(k_stage, max_split_expert_bytes)?
        } else {
            0
        };

        let visit_weights = visit_weights_from_schedule(&schedule);
        let mut layer_specs = Vec::with_capacity(disk_index.len());
        let mut layer_precisions = Vec::with_capacity(disk_index.len());
        for (l, idx) in disk_index.iter().enumerate() {
            let prec = slot_precision_for_layer(idx)?;
            layer_precisions.push(prec);
            layer_specs.push(LayerExpertSpec {
                num_experts: idx.num_experts,
                top_k: router_config.top_k,
                bytes_per_expert: idx.bytes_per_expert,
                visit_weight: visit_weights.get(l).copied().unwrap_or(1).max(1),
            });
        }

        let recommended_max_working_set_bytes = device.recommended_max_working_set_bytes();
        let total_uma_bytes = metal::os::total_memory_bytes().unwrap_or_else(|| {
            (recommended_max_working_set_bytes / 3)
                .saturating_mul(4)
                .max(recommended_max_working_set_bytes)
        });
        let residency_inputs = ContextFirstResidencyInputs::new(
            recommended_max_working_set_bytes,
            total_uma_bytes,
            fixed_non_expert_bytes,
            shared_staging_bytes,
            layer_specs,
            residency_policy,
        )
        .with_auto_expert_pool_cap_bytes(auto_expert_pool_cap_bytes)
        .with_hotset_profile(hotset_profile);
        let residency_plan = plan_moe_residency_context_first(&residency_inputs)?;

        let global_kv_pool = KvPagePool::new(&device, global_layout, global_pages.max(1))?;
        let local_kv_pool = KvPagePool::new(&device, local_layout, local_pages.max(1))?;

        let shards = if residency_plan.is_streamed() {
            ShardBuffers { shards: Vec::new() }
        } else {
            ShardBuffers::from_weights(&device, weights)
        };
        let t = &config.text;
        let d = t.hidden_size;
        let q_dim = t.q_dim();
        let kv_dim = t.kv_dim();
        let r_dim = t.r_dim();
        let k_sc = t.sconv_kernel_size;
        let core_len = t.loop_config.core_end - t.loop_config.core_start;
        let v_eff = t.effective_vocab_size();

        let embed = GpuEmbed::upload(&device, &shards, weights, &mapped.embed)?;
        let embed_norm = upload_f32_tensor(&device, &shards, weights, &mapped.embed_norm)?;
        let final_norm = upload_f32_tensor(&device, &shards, weights, &mapped.final_norm)?;
        let lm_head = GpuLinear2d::upload(&device, &shards, weights, &mapped.lm_head, Some(v_eff))?;
        let output_query = upload_f32_tensor(&device, &shards, weights, &mapped.output_query)?;

        let core_msg_vecs = mapped
            .cross_pass_queries
            .load_per_core_layer(weights, core_len, d)?;
        let mut core_msg_queries = Vec::with_capacity(core_len);
        for mq in &core_msg_vecs {
            core_msg_queries.push(device.buffer_from_bytes(&f32_slice_to_bytes(mq))?);
        }

        let mut layers = Vec::with_capacity(mapped.layers.len());
        for (l, ml) in mapped.layers.iter().enumerate() {
            let norm = match &ml.norm {
                LayerInputNorm::Local(m) => {
                    GpuLayerNorm::Local(upload_f32_tensor(&device, &shards, weights, m)?)
                }
                LayerInputNorm::Global { q, k, v } => {
                    let qv = weights.read_f32(q)?;
                    let kv = weights.read_f32(k)?;
                    let vv = weights.read_f32(v)?;
                    let row_b = d * 4;
                    if qv.len() == d && kv.len() == d && vv.len() == d && row_b.is_multiple_of(256)
                    {
                        let mut all = Vec::with_capacity(3 * d);
                        all.extend_from_slice(&qv);
                        all.extend_from_slice(&kv);
                        all.extend_from_slice(&vv);
                        let packed = device.buffer_from_bytes(&f32_slice_to_bytes(&all))?;
                        GpuLayerNorm::Global {
                            q: packed.byte_slice(0, row_b)?,
                            k: packed.byte_slice(row_b, row_b)?,
                            v: packed.byte_slice(2 * row_b, row_b)?,
                            qkv_packed: Some(packed),
                        }
                    } else {
                        GpuLayerNorm::Global {
                            q: device.buffer_from_bytes(&f32_slice_to_bytes(&qv))?,
                            k: device.buffer_from_bytes(&f32_slice_to_bytes(&kv))?,
                            v: device.buffer_from_bytes(&f32_slice_to_bytes(&vv))?,
                            qkv_packed: None,
                        }
                    }
                }
            };

            let attn_query = match &ml.attn_query {
                Some(m) => Some(upload_f32_tensor(&device, &shards, weights, m)?),
                None => None,
            };
            let mlp_query = upload_f32_tensor(&device, &shards, weights, &ml.mlp_query)?;

            let (k_static_vec, v_static_vec) = ml.kv_sconv.load_static_kv(weights, kv_dim, k_sc)?;
            let k_sconv_static = device.buffer_from_bytes(&f32_slice_to_bytes(&k_static_vec))?;
            let v_sconv_static = device.buffer_from_bytes(&f32_slice_to_bytes(&v_static_vec))?;
            let kv_sconv_dyn_proj = match &ml.kv_sconv {
                LayerKvShortConv::Local { .. } => None,
                LayerKvShortConv::Global { k_proj, v_proj, .. } => Some((
                    GpuLinear2d::upload(&device, &shards, weights, k_proj, None)?,
                    GpuLinear2d::upload(&device, &shards, weights, v_proj, None)?,
                )),
            };

            let controllers = match &ml.controllers {
                Some(mc) => Some(GpuLayerControllers::upload(
                    &device,
                    &shards,
                    weights,
                    mc,
                    d,
                    t.loop_config.gate_rank,
                )?),
                None => None,
            };

            let (wq, wk, wv, wr, wgate, wqrg_fused, wqrgkv_fused) =
                GpuLinear2d::upload_stacked_qrgkv(
                    &device, &shards, weights, &ml.wq, &ml.wr, &ml.wgate, &ml.wk, &ml.wv,
                )?;

            let experts = if residency_plan.is_streamed() {
                let prec = layer_precisions[l];
                GpuExpertsBackend::Streamed {
                    pool_layer_idx: l,
                    is_affine: matches!(prec, MoeSlotPrecision::Affine { .. }),
                    both_q4: matches!(prec, MoeSlotPrecision::Affine { bits: 4, .. }),
                }
            } else {
                GpuExpertsBackend::Resident {
                    w13: Box::new(GpuExperts3d::upload(
                        &device,
                        &shards,
                        weights,
                        &ml.experts_w13,
                        false,
                    )?),
                    w2: Box::new(GpuExperts3d::upload(
                        &device,
                        &shards,
                        weights,
                        &ml.experts_w2,
                        true,
                    )?),
                }
            };

            layers.push(GpuLayer {
                norm,
                attn_query,
                mlp_query,
                wq,
                wk,
                wv,
                wr,
                wsink: GpuLinear2d::upload(&device, &shards, weights, &ml.wsink, None)?,
                wgate,
                wqrg_fused,
                wqrgkv_fused,
                wo: GpuLinear2d::upload(&device, &shards, weights, &ml.wo, None)?,
                q_l2_clip: upload_f32_broadcast_scale(
                    &device,
                    weights,
                    &ml.q_l2_clip,
                    q_dim,
                    t.head_dim,
                )?,
                rel_l2_clip: upload_f32_broadcast_scale(
                    &device,
                    weights,
                    &ml.rel_l2_clip,
                    r_dim,
                    t.d_rel,
                )?,
                rel_logits_proj: upload_f32_tensor(&device, &shards, weights, &ml.rel_logits_proj)?,
                rel_logits_proj_t: if t.d_rel == 16 && t.rel_extent > 0 {
                    let vals = weights.read_f32(&ml.rel_logits_proj)?;
                    if vals.len() == 16 * t.rel_extent {
                        let mut transposed_bf16 = vec![0u8; vals.len() * 2];
                        for dist in 0..t.rel_extent {
                            for d_idx in 0..16 {
                                let bits = vals[d_idx * t.rel_extent + dist].to_bits();
                                let bf16 = ((bits.wrapping_add(0x7FFFu32 + ((bits >> 16) & 1u32)))
                                    >> 16) as u16;
                                let off = (dist * 16 + d_idx) * 2;
                                transposed_bf16[off..off + 2].copy_from_slice(&bf16.to_le_bytes());
                            }
                        }
                        Some(device.buffer_from_bytes(&transposed_bf16)?)
                    } else {
                        None
                    }
                } else {
                    None
                },
                k_sconv_static,
                v_sconv_static,
                kv_sconv_dyn_proj,
                attn_sconv: upload_f32_tensor(&device, &shards, weights, &ml.attn_sconv)?,
                mlp_sconv: upload_f32_tensor(&device, &shards, weights, &ml.mlp_sconv)?,
                controllers,
                mlp_norm: upload_f32_tensor(&device, &shards, weights, &ml.mlp_norm)?,
                router_gate: GpuLinear2d::upload(&device, &shards, weights, &ml.router_gate, None)?,
                router_bias: match &ml.router_bias {
                    Some(b) => Some(upload_f32_tensor(&device, &shards, weights, b)?),
                    None => None,
                },
                experts,
            });
        }

        let moe_stream = if residency_plan.is_streamed() {
            #[cfg(all(test, feature = "device-tests"))]
            let transport = if force_pread_transport {
                AnyIoTransport::Pread(PreadTransport::open(weights.shard_paths())?)
            } else {
                AnyIoTransport::open_auto(&device, weights.shard_paths())?
            };
            #[cfg(not(all(test, feature = "device-tests")))]
            let transport = AnyIoTransport::open_auto(&device, weights.shard_paths())?;
            let is_pread = matches!(transport, AnyIoTransport::Pread(_));
            let mut layer_pools = Vec::with_capacity(disk_index.len());
            let mut caches = Vec::with_capacity(disk_index.len());
            for (l, idx) in disk_index.iter().enumerate() {
                let slots = residency_plan.layer_slots[l];
                layer_pools.push(MoeLayerSlotPool::allocate(
                    &device,
                    slots,
                    layer_precisions[l],
                )?);
                caches.push(MoeLayerCache::new(idx.num_experts, slots)?);
            }
            let split_staging = if max_split_expert_bytes > 0 {
                Some(MoeSplitStagingBuffer::allocate_bytes(
                    &device,
                    k_stage,
                    max_split_expert_bytes,
                )?)
            } else {
                None
            };
            let pool = MoeSlotPool::new(&device, layer_pools, split_staging)?;
            let stream_ws =
                MoeStreamWorkspace::allocate(&device, initial_ws_batch, t.num_experts_per_tok, d)?;
            let promoted_resident = vec![false; disk_index.len()];
            Some(RefCell::new(Inkling2MoeStreamState {
                disk_index,
                transport,
                is_pread,
                pool,
                caches,
                promoted_resident,
                stream_ws,
                topk_scratch: Vec::with_capacity(initial_ws_batch * t.num_experts_per_tok),
                lookahead_topk_scratch: Vec::new(),
                pread_interleave_scratch: Vec::new(),
                pending_prefetch: None,
                lookahead_enabled: prefill_lookahead_enabled(),
                gpu_wave_ewma_secs: 0.001,
                poisoned: false,
                #[cfg(test)]
                fault_countdown: None,
            }))
        } else {
            None
        };

        let vision = match &config.vision {
            Some(vis_cfg) => match weights.map_vision(vis_cfg)? {
                Some(mapped_vis) => Some(Inkling2VisionTower::upload(
                    &device,
                    vis_cfg.clone(),
                    weights,
                    &mapped_vis,
                )?),
                None => None,
            },
            None => None,
        };

        let workspace = ForwardWorkspace::allocate(
            &device,
            &config,
            initial_ws_batch,
            INITIAL_LOGIT_ROWS_CAPACITY,
        )?;

        Ok(Self {
            device,
            config,
            kv_config,
            activation_format: ActivationFormat::Bf16,
            residency_plan,
            schedule,
            swa_config,
            router_config,
            moe_activation,
            visit_tiers,
            num_global_visits,
            num_local_visits,
            global_kv_pool,
            local_kv_pool,
            embed,
            embed_norm,
            final_norm,
            lm_head,
            output_query,
            core_msg_queries,
            layers,
            moe_stream,
            vision,
            workspace,
            capture: None,
            #[cfg(test)]
            test_gemv_max_tokens: None,
        })
    }

    /// Resolved MoE routed-expert UMA residency mode (`FullResident` or `Streamed`).
    pub const fn expert_residency_mode(&self) -> ExpertResidencyMode {
        self.residency_plan.mode
    }

    /// Resolved startup UMA residency plan for this model's routed experts.
    pub const fn residency_plan(&self) -> &UmaResidencyPlan {
        &self.residency_plan
    }

    /// Whether routed MoE experts are streamed on demand through `MoeSlotPool`.
    pub fn is_expert_streamed(&self) -> bool {
        self.moe_stream.is_some()
    }

    /// Whether every MoE layer is either eagerly `FullResident` or has completed
    /// verified Identity-Slot in-place `FullResident` promotion.
    pub fn is_fully_promoted_resident(&self) -> bool {
        match &self.moe_stream {
            None => true,
            Some(cell) => {
                let st = cell.borrow();
                !st.poisoned && st.promoted_resident.iter().all(|&p| p)
            }
        }
    }

    /// Total cold expert bytes read from NVMe/storage by the streaming transport
    /// (`0` when eagerly resident or before any expert miss is faulted).
    pub fn stream_bytes_read(&self) -> u64 {
        self.moe_stream
            .as_ref()
            .map_or(0, |cell| cell.borrow().transport.total_bytes_read())
    }

    /// Streamed MoE hotset geometry `(num_moe_layers, num_experts)`, or `None`
    /// when all routed experts are `FullResident`.
    pub fn expert_hotset_geometry(&self) -> Option<(usize, usize)> {
        let stream_ref = self.moe_stream.as_ref()?;
        let st = stream_ref.borrow();
        let num_layers = st.caches.len();
        let num_experts = st.caches.first().map_or(0, MoeLayerCache::num_experts);
        (num_layers > 0 && num_experts > 0).then_some((num_layers, num_experts))
    }

    /// Total routed tokens observed across streamed MoE caches (normalized by
    /// per-layer virtual visit count on looped schedules), or `0` when `FullResident`.
    pub fn expert_hotset_routed_tokens(&self) -> u64 {
        let Some(stream_ref) = self.moe_stream.as_ref() else {
            return 0;
        };
        let st = stream_ref.borrow();
        st.caches
            .iter()
            .enumerate()
            .map(|(layer_idx, cache)| {
                let visits = self
                    .schedule
                    .layer_visit_count(layer_idx)
                    .unwrap_or(1)
                    .max(1) as u64;
                cache.routed_tokens() / visits
            })
            .max()
            .unwrap_or(0)
    }

    /// Export a persisted [`ExpertHotsetProfile`] v2 snapshot (with `sorted_mass`)
    /// when streamed and at least `min_tokens` routed tokens have been observed.
    pub fn export_expert_hotset(
        &self,
        weights_digest: &str,
        min_tokens: u64,
    ) -> Option<ExpertHotsetProfile> {
        if !self.is_expert_streamed() || self.expert_hotset_routed_tokens() < min_tokens {
            return None;
        }
        let st = self.moe_stream.as_ref()?.borrow();
        let top_ks = vec![self.router_config.top_k; st.caches.len()];
        Some(ExpertHotsetProfile::from_caches_with_top_k(
            weights_digest,
            &st.caches,
            &top_ks,
        ))
    }

    /// Prewarm free `Probation` slots in `MoeSlotPool` from a validated
    /// [`ExpertHotsetProfile`] (v1 or v2), sorting per-layer reads ascending by
    /// safetensors shard/file offset for sequential NVMe I/O.
    ///
    /// Returns the total number of experts successfully loaded across all layers.
    /// Returns `0` immediately when `FullResident`. Rolls back any failing layer's
    /// cache state cleanly so `MoeLayerCache` never references uninitialized GPU slots.
    pub fn prewarm_expert_hotset(&mut self, profile: &ExpertHotsetProfile) -> usize {
        let Some(stream_ref) = self.moe_stream.as_ref() else {
            return 0;
        };
        let mut st = stream_ref.borrow_mut();
        if st.poisoned
            || !(1..=EXPERT_HOTSET_VERSION).contains(&profile.version)
            || profile.num_layers != st.caches.len()
        {
            return 0;
        }
        st.advance_all_completed_epochs();

        let mut total_prewarmed = 0usize;
        for layer_hotset in &profile.layers {
            let pool_layer_idx = layer_hotset.layer;
            if pool_layer_idx >= st.caches.len() || pool_layer_idx >= st.disk_index.len() {
                continue;
            }
            let num_experts = st.caches[pool_layer_idx].num_experts();
            let slot_count = st.caches[pool_layer_idx].slot_count();
            let free_slots = slot_count.saturating_sub(st.caches[pool_layer_idx].resident_count());
            if free_slots == 0 {
                continue;
            }

            let mut candidates: Vec<u32> = Vec::with_capacity(free_slots);
            for &eid in &layer_hotset.hot_experts {
                if (eid as usize) >= num_experts
                    || st.caches[pool_layer_idx].slot_of(eid).is_some()
                    || candidates.contains(&eid)
                {
                    continue;
                }
                candidates.push(eid);
                if candidates.len() >= free_slots {
                    break;
                }
            }
            if candidates.is_empty() {
                continue;
            }

            let saved_cache = st.caches[pool_layer_idx].clone();
            let mut claimed: Vec<(u32, u32)> = Vec::with_capacity(candidates.len());
            // Seed in reverse rank order so the hottest experts hold the newest
            // Probation timestamps if partial eviction occurs before first hit.
            for &eid in candidates.iter().rev() {
                match st.caches[pool_layer_idx].seed_probation(eid) {
                    Ok(Some(slot)) => claimed.push((eid, slot)),
                    Ok(None) => {
                        if st.caches[pool_layer_idx].resident_count() >= slot_count {
                            break;
                        }
                    }
                    Err(_) => continue,
                }
            }
            if claimed.is_empty() {
                continue;
            }

            {
                let layer_meta = &st.disk_index[pool_layer_idx];
                claimed
                    .sort_by_key(|&(eid, _)| expert_primary_disk_offset(layer_meta, eid as usize));
            }

            let Ok(mut enc) = self.device.encode_plain() else {
                st.caches[pool_layer_idx] = saved_cache;
                break;
            };
            let mut split_staging_in_flight = false;
            let mut last_interleave_epoch = 0u64;
            let load_res = load_wave_misses_into_pool(
                &self.device,
                &mut enc,
                &mut st,
                pool_layer_idx,
                &claimed,
                0,
                0,
                &mut split_staging_in_flight,
                &mut last_interleave_epoch,
            );
            let finish_res = enc.finish();
            match (load_res, finish_res) {
                (Ok(()), Ok(())) => {
                    st.try_promote_layer(&self.device, pool_layer_idx);
                    total_prewarmed += claimed.len();
                }
                (Err(err), Ok(())) => {
                    metal::log_warn!(
                        metal::log::LogDomain::Metal,
                        model = crate::MODEL_TYPE,
                        "expert-hotset prewarm failed on layer {pool_layer_idx} ({err}); rolling back layer slots"
                    );
                    st.caches[pool_layer_idx] = saved_cache;
                }
                (load_r, Err(gpu_err)) => {
                    metal::log_warn!(
                        metal::log::LogDomain::Metal,
                        model = crate::MODEL_TYPE,
                        "expert-hotset prewarm GPU drain failed on layer {pool_layer_idx} (load={load_r:?}, gpu={gpu_err}); rolling back layer slots"
                    );
                    st.caches[pool_layer_idx] = saved_cache;
                    st.mark_poisoned();
                    break;
                }
            }
        }
        total_prewarmed
    }

    /// Dual-tier paged KV pool sizing configuration.
    pub const fn kv_config(&self) -> Inkling2KvConfig {
        self.kv_config
    }

    /// Storage precision of the Global and Local SWA `KvPagePool`s.
    pub const fn kv_format(&self) -> KvFormat {
        self.kv_config.kv_format
    }

    /// Active intermediate activation precision (`ActivationFormat::Bf16` by default).
    pub const fn activation_format(&self) -> ActivationFormat {
        self.activation_format
    }

    /// Update the intermediate activation precision (`Bf16` strict non-W4A8 vs `Int8`/`Auto` W4A8).
    pub fn set_activation_format(&mut self, activation_format: ActivationFormat) {
        self.activation_format = activation_format;
    }

    /// Consuming builder update for intermediate activation precision.
    pub const fn with_activation_format(mut self, activation_format: ActivationFormat) -> Self {
        self.activation_format = activation_format;
        self
    }

    /// Tokens per physical KV page (`32` by default).
    pub const fn page_size(&self) -> usize {
        self.kv_config.page_size
    }

    /// Number of Global KV-producing virtual visits (`8` on `Inkling-2-Mini`).
    pub const fn num_global_visits(&self) -> usize {
        self.num_global_visits
    }

    /// Number of Local SWA KV-producing virtual visits (`40` on `Inkling-2-Mini`).
    pub const fn num_local_visits(&self) -> usize {
        self.num_local_visits
    }

    /// Shared Global KV `KvPagePool` (`[0..seq_len)`).
    pub fn global_kv_pool(&self) -> &Arc<KvPagePool> {
        &self.global_kv_pool
    }

    /// Shared Local SWA `KvPagePool` (`sliding_window` trailing pages).
    pub fn local_kv_pool(&self) -> &Arc<KvPagePool> {
        &self.local_kv_pool
    }

    /// Shrink transient activation scratch back down to `max_batch` rows if larger.
    pub fn trim_workspace(&mut self, max_batch: usize) -> Result<(), ModelError> {
        let target = max_batch.max(MAX_MOE_INDIRECT_GEMV_TOKENS);
        if self.workspace.max_batch > target {
            self.workspace = ForwardWorkspace::allocate(
                &self.device,
                &self.config,
                target,
                INITIAL_LOGIT_ROWS_CAPACITY,
            )?;
        }
        if let Some(stream) = &self.moe_stream {
            let mut st = stream.borrow_mut();
            if st.stream_ws.max_tokens() > target {
                st.stream_ws = MoeStreamWorkspace::allocate(
                    &self.device,
                    target,
                    self.config.text.num_experts_per_tok,
                    self.config.text.hidden_size,
                )?;
            }
        }
        Ok(())
    }

    /// Whether this loaded model includes the multimodal `inkling2_vision` encoder.
    pub const fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Borrow the loaded vision configuration when vision weights are present.
    pub fn vision_config(&self) -> Option<&Inkling2VisionConfig> {
        self.vision.as_ref().map(Inkling2VisionTower::config)
    }

    /// Encode one [`PreparedInklingImage`] into a GPU FP32 `[merged_tokens, hidden_size]`
    /// feature buffer ready for [`Self::prefill_visual_state_only`].
    pub fn encode_image(&mut self, image: &PreparedInklingImage) -> Result<Buffer, ModelError> {
        let tower = self.vision.as_mut().ok_or_else(|| {
            ModelError::Vision(VisionError::InvalidInput(
                "this model has no vision tower loaded".to_string(),
            ))
        })?;
        Ok(tower.encode_image(&self.device, image)?)
    }

    /// Total GPU buffer bytes occupied by uploaded static model weights (using bounded
    /// `MoeSlotPool` + shared split-staging bytes when `Streamed`).
    pub fn resident_weight_bytes(&self) -> usize {
        let mut total = self.embed.resident_bytes()
            + self.embed_norm.len()
            + self.final_norm.len()
            + self.lm_head.resident_bytes()
            + self.output_query.len();
        for mq in &self.core_msg_queries {
            total += mq.len();
        }
        for l in &self.layers {
            total += match &l.norm {
                GpuLayerNorm::Local(b) => b.len(),
                GpuLayerNorm::Global { q, k, v, .. } => q.len() + k.len() + v.len(),
            };
            if let Some(aq) = &l.attn_query {
                total += aq.len();
            }
            total += l.mlp_query.len()
                + l.wq.resident_bytes()
                + l.wk.resident_bytes()
                + l.wv.resident_bytes()
                + l.wr.resident_bytes()
                + l.wsink.resident_bytes()
                + l.wgate.resident_bytes()
                + l.wo.resident_bytes()
                + l.q_l2_clip.len()
                + l.rel_l2_clip.len()
                + l.rel_logits_proj.len()
                + l.rel_logits_proj_t.as_ref().map_or(0, |b| b.len())
                + l.k_sconv_static.len()
                + l.v_sconv_static.len()
                + l.attn_sconv.len()
                + l.mlp_sconv.len()
                + l.mlp_norm.len()
                + l.router_gate.resident_bytes()
                + l.experts.resident_bytes();
            if let Some((kp, vp)) = &l.kv_sconv_dyn_proj {
                total += kp.resident_bytes() + vp.resident_bytes();
            }
            if let Some(rb) = &l.router_bias {
                total += rb.len();
            }
            if let Some(c) = &l.controllers {
                for ctrl in [&c.attn, &c.k, &c.v, &c.mlp] {
                    total += ctrl.down.resident_bytes()
                        + ctrl.forget.resident_bytes()
                        + ctrl.gain.resident_bytes();
                }
            }
        }
        if let Some(stream) = &self.moe_stream {
            total += stream.borrow().pool.resident_bytes();
        }
        if let Some(v) = &self.vision {
            total += v.resident_weight_bytes();
        }
        total
    }

    /// Borrow the model's GPU token embedding table and `lm_head` for `DFlash2`.
    pub fn vocabulary_ref(&self) -> Inkling2VocabRef<'_> {
        Inkling2VocabRef {
            device: &self.device,
            embed: &self.embed,
            embed_norm: &self.embed_norm,
            rms_norm_eps: self.config.text.rms_norm_eps,
            lm_head: &self.lm_head,
            x_half: &self.workspace.x_half,
        }
    }

    /// Arm GPU hidden-state capture at the specified virtual visit indices (`0..total_visits`
    /// captures the residual stream `ws.cur` entering `visit_id`, matching the DFlash
    /// layer-capture convention; `total_visits` captures post-final-norm `ws.h_norm`).
    pub fn configure_capture(
        &mut self,
        visit_ids: &[usize],
        initial_max_rows: usize,
    ) -> Result<(), ModelError> {
        let total_visits = self.schedule.total_virtual_layers()?;
        if visit_ids.is_empty() {
            return Err(ModelError::InvalidRollback(
                "capture visit_ids must be non-empty".into(),
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for &id in visit_ids {
            if id > total_visits {
                return Err(ModelError::InvalidRollback(format!(
                    "capture visit_id {id} exceeds total_virtual_layers {total_visits}"
                )));
            }
            if !seen.insert(id) {
                return Err(ModelError::InvalidRollback(format!(
                    "duplicate capture visit_id {id}"
                )));
            }
        }
        let max_rows = initial_max_rows.max(MAX_MOE_INDIRECT_GEMV_TOKENS);
        let d = self.config.text.hidden_size;
        let bytes = max_rows
            .checked_mul(d)
            .and_then(|n| n.checked_mul(4))
            .ok_or(SwaError::SizeOverflow)?;
        let mut slots = Vec::with_capacity(visit_ids.len());
        for _ in visit_ids {
            slots.push(self.device.buffer(bytes)?);
        }
        self.capture = Some(Inkling2CapturePlan {
            visit_ids: visit_ids.to_vec(),
            max_rows,
            hidden_size: d,
            row_offset: 0,
            enabled: true,
            slots,
        });
        Ok(())
    }

    /// Arm GPU hidden-state capture backed by caller-provided slot buffers
    /// (allowing zero-copy sharing with `dflash2` multi-lane batched commit).
    pub fn configure_external_capture_slots(
        &mut self,
        visit_ids: &[usize],
        max_rows: usize,
        slots: Vec<Buffer>,
    ) -> Result<(), ModelError> {
        let total_visits = self.schedule.total_virtual_layers()?;
        if visit_ids.is_empty() || slots.len() != visit_ids.len() {
            return Err(ModelError::InvalidRollback(
                "external capture visit_ids and slots must be non-empty and match in length".into(),
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        for &id in visit_ids {
            if id > total_visits || !seen.insert(id) {
                return Err(ModelError::InvalidRollback(format!(
                    "invalid or duplicate capture visit_id {id} (total_virtual_layers={total_visits})"
                )));
            }
        }
        let d = self.config.text.hidden_size;
        let needed_bytes = max_rows
            .checked_mul(d)
            .and_then(|n| n.checked_mul(4))
            .ok_or(SwaError::SizeOverflow)?;
        for s in &slots {
            if s.len() < needed_bytes {
                return Err(ModelError::InvalidRollback(
                    "external capture slot buffer smaller than max_rows * hidden_size * 4".into(),
                ));
            }
        }
        self.capture = Some(Inkling2CapturePlan {
            visit_ids: visit_ids.to_vec(),
            max_rows,
            hidden_size: d,
            row_offset: 0,
            enabled: true,
            slots,
        });
        Ok(())
    }

    /// Disable hidden-state capture and release capture buffers.
    pub fn clear_capture(&mut self) {
        self.capture = None;
    }

    /// Temporarily enable or pause hidden-state capture copies without reallocating buffers.
    pub fn set_capture_enabled(&mut self, enabled: bool) {
        if let Some(cap) = &mut self.capture {
            cap.enabled = enabled;
        }
    }

    /// Set the destination row offset in [`Inkling2CapturePlan`] slot buffers (`0` by default).
    pub fn set_capture_row_offset(&mut self, row_offset: usize) {
        if let Some(cap) = &mut self.capture {
            cap.row_offset = row_offset;
        }
    }

    /// Ensure [`Inkling2CapturePlan`] slot buffers can hold at least `min_rows` without reallocating later.
    pub fn ensure_capture_rows(&mut self, min_rows: usize) -> Result<(), ModelError> {
        if let Some(cap) = &mut self.capture {
            if min_rows > cap.max_rows {
                let next_rows = if min_rows <= 512 {
                    min_rows
                        .next_power_of_two()
                        .max(MAX_MOE_INDIRECT_GEMV_TOKENS)
                } else {
                    min_rows.div_ceil(128) * 128
                };
                let bytes = next_rows
                    .checked_mul(cap.hidden_size)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or(SwaError::SizeOverflow)?;
                let mut new_slots = Vec::with_capacity(cap.visit_ids.len());
                for _ in &cap.visit_ids {
                    new_slots.push(self.device.buffer(bytes)?);
                }
                cap.slots = new_slots;
                cap.max_rows = next_rows;
            }
        }
        Ok(())
    }

    /// Whether this model's geometry supports GPU causal-tree verification
    /// ([`Self::forward_trees_with`]: `head_dim == 128`, `1 <= GQA <= 4`, `sconv_kernel_size <= 4`).
    pub fn supports_tree_verify(&self) -> bool {
        let t = &self.config.text;
        let gqa = t
            .num_attention_heads
            .checked_div(t.num_key_value_heads)
            .unwrap_or(0);
        t.head_dim == 128 && (1..=4).contains(&gqa) && t.sconv_kernel_size <= 4
    }

    /// Borrow the active [`Inkling2CapturePlan`], if configured.
    pub fn capture_plan(&self) -> Option<&Inkling2CapturePlan> {
        self.capture.as_ref()
    }

    /// Borrow the model configuration.
    pub fn config(&self) -> &Inkling2Config {
        &self.config
    }

    /// Borrow the underlying Metal [`Device`].
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Virtual-to-physical [`LoopSchedule`].
    pub const fn schedule(&self) -> LoopSchedule {
        self.schedule
    }

    /// Allocate a fresh [`Inkling2GpuSession`] with [`DEFAULT_SPEC_CAPACITY`].
    pub fn new_session(&self) -> Result<Inkling2GpuSession, ModelError> {
        self.new_session_with_spec_capacity(DEFAULT_SPEC_CAPACITY)
    }

    /// Allocate a fresh [`Inkling2GpuSession`] with explicit `ShortConv` speculative capacity.
    pub fn new_session_with_spec_capacity(
        &self,
        spec_capacity: usize,
    ) -> Result<Inkling2GpuSession, ModelError> {
        let total_visits = self.schedule.total_virtual_layers()?;
        let t = &self.config.text;
        let kv_dim = t.kv_dim();
        let d = t.hidden_size;
        let k_sc = t.sconv_kernel_size;

        let global_kv = SessionGlobalKvTable::new(&self.device, Arc::clone(&self.global_kv_pool))?;
        let local_kv = SessionLocalSwaKvTable::new(
            &self.device,
            Arc::clone(&self.local_kv_pool),
            t.sliding_window_size,
            spec_capacity,
        )?;

        let mut visits = Vec::with_capacity(total_visits);
        let probe_k = ShortConvRingTracker::new(kv_dim, k_sc, spec_capacity)?;
        let probe_d = ShortConvRingTracker::new(d, k_sc, spec_capacity)?;
        let kv_ring_bytes = probe_k.ring_slots * kv_dim * 4;
        let d_ring_bytes = probe_d.ring_slots * d * 4;
        let can_pack_arena = total_visits > 0
            && kv_ring_bytes.is_multiple_of(256)
            && d_ring_bytes.is_multiple_of(256);

        let sconv_arena = if can_pack_arena {
            let kv_sec_bytes = 2 * total_visits * kv_ring_bytes;
            let d_sec_bytes = 2 * total_visits * d_ring_bytes;
            let arena = self.device.buffer(kv_sec_bytes + d_sec_bytes)?;
            for (v, &tier) in self.visit_tiers.iter().enumerate().take(total_visits) {
                let k_meta = ShortConvRingTracker::new(kv_dim, k_sc, spec_capacity)?;
                let v_meta = ShortConvRingTracker::new(kv_dim, k_sc, spec_capacity)?;
                let a_meta = ShortConvRingTracker::new(d, k_sc, spec_capacity)?;
                let m_meta = ShortConvRingTracker::new(d, k_sc, spec_capacity)?;
                visits.push(VisitGpuState {
                    tier,
                    k_sconv_ring: arena.byte_slice((2 * v) * kv_ring_bytes, kv_ring_bytes)?,
                    k_sconv_meta: k_meta,
                    v_sconv_ring: arena.byte_slice((2 * v + 1) * kv_ring_bytes, kv_ring_bytes)?,
                    v_sconv_meta: v_meta,
                    attn_sconv_ring: arena
                        .byte_slice(kv_sec_bytes + (2 * v) * d_ring_bytes, d_ring_bytes)?,
                    attn_sconv_meta: a_meta,
                    mlp_sconv_ring: arena
                        .byte_slice(kv_sec_bytes + (2 * v + 1) * d_ring_bytes, d_ring_bytes)?,
                    mlp_sconv_meta: m_meta,
                });
            }
            Some(arena)
        } else {
            for v in 0..total_visits {
                let k_meta = ShortConvRingTracker::new(kv_dim, k_sc, spec_capacity)?;
                let v_meta = ShortConvRingTracker::new(kv_dim, k_sc, spec_capacity)?;
                let a_meta = ShortConvRingTracker::new(d, k_sc, spec_capacity)?;
                let m_meta = ShortConvRingTracker::new(d, k_sc, spec_capacity)?;

                visits.push(VisitGpuState {
                    tier: self.visit_tiers[v],
                    k_sconv_ring: self.device.buffer(k_meta.ring_slots * kv_dim * 4)?,
                    k_sconv_meta: k_meta,
                    v_sconv_ring: self.device.buffer(v_meta.ring_slots * kv_dim * 4)?,
                    v_sconv_meta: v_meta,
                    attn_sconv_ring: self.device.buffer(a_meta.ring_slots * d * 4)?,
                    attn_sconv_meta: a_meta,
                    mlp_sconv_ring: self.device.buffer(m_meta.ring_slots * d * 4)?,
                    mlp_sconv_meta: m_meta,
                });
            }
            None
        };

        Ok(Inkling2GpuSession {
            seq_len: 0,
            swa_config: self.swa_config,
            kv_dim,
            sconv_max_lags: k_sc.saturating_sub(1),
            checkpoint_holdback_tokens: 0,
            global_kv,
            local_kv,
            sconv_arena,
            visits,
        })
    }

    /// Directly measure per-1K-token global KV scan latency (`ms / 1K KV`) at a
    /// narrow (`BQ = 32`, `w_bq32 * gqa <= 32`) and wide (`BQ = 64`, `w_bq64 * gqa > 32`)
    /// tree verification width by dispatching only the global paged attention kernels
    /// (`num_global_visits` visits) against transient pages borrowed from `global_kv_pool`.
    /// Returns `(kv_ms_per_1k_bq32, kv_ms_per_1k_bq64)`.
    ///
    /// Isolating the global attention kernels avoids MoE routing and SWA variance,
    /// finishes in `< 30 ms` at startup, and measures exact hardware bandwidth/compute
    /// scaling across both `KvFormat::Int8` and `KvFormat::Bf16` with zero magic ratios.
    pub fn measure_verify_kv_slopes(&mut self, w_bq32: usize, w_bq64: usize) -> Option<(f64, f64)> {
        if self.num_global_visits == 0 || self.config.text.vocab_size == 0 {
            return None;
        }
        let pool_layout = self.global_kv_pool.layout();
        let page_size = pool_layout.page_size.max(1);
        let gqa_ratio = self
            .config
            .text
            .num_attention_heads
            .checked_div(self.config.text.num_key_value_heads)?;
        if page_size != 32 || self.config.text.head_dim != 128 || !(1..=4).contains(&gqa_ratio) {
            return None;
        }
        let first_global_visit = self
            .visit_tiers
            .iter()
            .position(|&tier| matches!(tier, VisitKvTier::Global(_)))?;
        let phys_idx = self.schedule.physical_layer(first_global_visit).ok()?;
        let short_pages = 32usize; // 1,024 tokens
        let free_pages = self.global_kv_pool.free_pages();
        let avail_delta = free_pages
            .saturating_sub(short_pages + 4)
            .min(free_pages / 2);
        let delta_pages = avail_delta.min(2_048);
        if delta_pages < 256 {
            return None;
        }
        let short_kv = short_pages * page_size;
        let long_kv = (short_pages + delta_pages) * page_size;
        let delta_kv_1k = (long_kv - short_kv) as f64 / 1_000.0;
        let max_w = w_bq32.max(w_bq64).max(16);

        self.ensure_workspace_capacity(max_w, 1).ok()?;
        let t = &self.config.text;
        let mut session = self.new_session_with_spec_capacity(max_w).ok()?;
        session
            .global_kv
            .ensure_for_write_slot(&self.device, 0, long_kv + max_w, 0)
            .ok()?;
        session
            .global_kv
            .sync_page_table_slot(&self.device, 0)
            .ok()?;

        let num_global_visits = self.num_global_visits;
        let log_scale = Some((t.log_scaling_n_floor, t.log_scaling_alpha));
        let layer = &self.layers[phys_idx];
        let ws = &self.workspace;
        let dev = &self.device;
        let pool_buf = self.global_kv_pool.buffer();
        let pt_buf = session.global_kv.page_table_slot(0);
        let max_pages_alloc = session.global_kv.pages.len();

        let time_attn = |target_kv: usize, w: usize| -> Option<f64> {
            let max_pages = (target_kv + w).div_ceil(page_size).min(max_pages_alloc);
            let split_scratch = RelPosAttnSplitScratch {
                partial_v: &ws.attn_split_v,
                partial_ml: &ws.attn_split_ml,
                max_slots_per_head: ws.attn_split_max_slots,
            };
            let launch = RelPosPagedAttentionLaunch {
                num_queries: w,
                num_q_heads: t.num_attention_heads,
                num_kv_heads: t.num_key_value_heads,
                head_dim: t.head_dim,
                start_pos: target_kv,
                window_size: None,
                layout: pool_layout,
                attn_layer: 0,
                pool: pool_buf,
                page_table: pt_buf,
                max_pages,
                q: &ws.q_proj,
                f32_batch_kv: None,
                qk_clip: Some((t.qk_l2_clip_threshold, Some(&layer.q_l2_clip), false)),
                value_rms_norm_eps: None,
                rel_pos: Some(RelPosBiasLaunch {
                    r_queries: &ws.r_raw,
                    rel_proj: &layer.rel_logits_proj,
                    rel_dim: t.d_rel,
                    rel_extent: t.rel_extent,
                    clip_threshold: Some(t.rel_l2_clip_threshold),
                    clip_scale: Some(&layer.rel_l2_clip),
                }),
                sinks: Some(&ws.sinks),
                attn_gate: Some(&ws.gate_a),
                log_scale,
                out: &ws.attn_out,
            };

            let mut samples = [0.0f64; 3];
            for rep in 0..4usize {
                let t0 = std::time::Instant::now();
                let enc = dev.encode().ok()?;
                for _ in 0..num_global_visits {
                    match pool_layout.format {
                        KvFormat::Int8 if enc.supports_relpos_paged_int8_tensor_gqa_split_hd128() => {
                            encode_relpos_paged_int8_tensor_gqa_split_t16_opt(
                                &enc,
                                launch,
                                split_scratch,
                                None,
                                None,
                                layer.rel_logits_proj_t.as_ref(),
                            )
                            .ok()?;
                        }
                        KvFormat::Bf16
                            if dev
                                .max_threads_per_threadgroup(
                                    metal::nn::relpos_prefill::ATTN_RELPOS_PAGED_TENSOR_GQA_SPLIT_HD128_KERNEL,
                                )
                                .is_some() =>
                        {
                            metal::nn::relpos_prefill::encode_relpos_paged_attention_tensor_gqa_split_full_opt(
                                &enc,
                                launch,
                                split_scratch,
                                None,
                                layer.rel_logits_proj_t.as_ref(),
                                None,
                                None,
                            )
                            .ok()?;
                        }
                        _ => return None,
                    }
                }
                enc.finish().ok()?;
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
                if rep > 0 {
                    samples[rep - 1] = elapsed_ms;
                }
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            Some(samples[1])
        };

        let t_short_32 = time_attn(short_kv, w_bq32)?;
        let t_long_32 = time_attn(long_kv, w_bq32)?;
        let t_short_64 = time_attn(short_kv, w_bq64)?;
        let t_long_64 = time_attn(long_kv, w_bq64)?;

        let slope_bq32 = ((t_long_32 - t_short_32) / delta_kv_1k).max(0.005);
        let slope_bq64 = ((t_long_64 - t_short_64) / delta_kv_1k).max(slope_bq32);
        Some((slope_bq32, slope_bq64))
    }

    /// Virtual-Layer-First batched multi-token forward pass across `tokens` that
    /// updates KV/ShortConv state (and optional capture slots) while skipping
    /// `lm_head` and host logit readback.
    pub fn prefill_state_only(
        &mut self,
        session: &mut Inkling2GpuSession,
        tokens: &[u32],
    ) -> Result<(), ModelError> {
        self.run_forward_batch(session, tokens, &[], LogitMode::None)?;
        Ok(())
    }

    /// Multimodal variant of [`Self::prefill_state_only`] that overwrites placeholder
    /// rows in `ws.cur` with pre-projected visual embeddings (after `embed_norm`),
    /// preserving DFlash2 hidden-state capture across all visual and text tokens.
    pub fn prefill_visual_state_only(
        &mut self,
        session: &mut Inkling2GpuSession,
        tokens: &[u32],
        visual_overrides: &[Inkling2VisualOverride<'_>],
    ) -> Result<(), ModelError> {
        self.run_forward_batch(session, tokens, visual_overrides, LogitMode::None)?;
        Ok(())
    }

    /// State-only prefill that additionally captures exact-FP32 [`Inkling2ShortConvCheckpoint`]s
    /// at arbitrary intra-chunk relative offsets `ckpt_rel_depths` (`1..=tokens.len()`)
    /// without splitting the `1024`-row MoE forward pass.
    pub fn prefill_state_only_with_checkpoints(
        &mut self,
        session: &mut Inkling2GpuSession,
        tokens: &[u32],
        visual_overrides: &[Inkling2VisualOverride<'_>],
        ckpt_rel_depths: &[usize],
    ) -> Result<Vec<Inkling2ShortConvCheckpoint>, ModelError> {
        self.run_single_with_checkpoints::<fn(&Encoder<'_>, &Buffer) -> Result<(), GpuError>>(
            session,
            tokens,
            visual_overrides,
            LogitMode::None,
            ckpt_rel_depths,
            None,
        )
    }

    /// Virtual-Layer-First forward pass across `tokens` leaving `[tokens.len(), effective_vocab_size()]`
    /// softcapped FP32 logits in GPU memory without copying them to the host.
    pub fn forward_gpu_logits(
        &mut self,
        session: &mut Inkling2GpuSession,
        tokens: &[u32],
    ) -> Result<Buffer, ModelError> {
        self.run_forward_batch(session, tokens, &[], LogitMode::AllRows)?;
        self.logits_buffer_rows(tokens.len())
    }

    /// Multimodal variant of [`Self::forward_gpu_logits`] injecting `visual_overrides`
    /// after `embed_norm`.
    pub fn forward_visual_gpu_logits(
        &mut self,
        session: &mut Inkling2GpuSession,
        tokens: &[u32],
        visual_overrides: &[Inkling2VisualOverride<'_>],
    ) -> Result<Buffer, ModelError> {
        self.run_forward_batch(session, tokens, visual_overrides, LogitMode::AllRows)?;
        self.logits_buffer_rows(tokens.len())
    }

    /// Multimodal fused-final prefill forward pass that projects ONLY the final token's
    /// unembedding (`[1, effective_vocab_size()]`), saving `511..1023` unused `lm_head` rows.
    pub fn forward_visual_last_logit(
        &mut self,
        session: &mut Inkling2GpuSession,
        tokens: &[u32],
        visual_overrides: &[Inkling2VisualOverride<'_>],
    ) -> Result<Buffer, ModelError> {
        self.run_forward_batch(session, tokens, visual_overrides, LogitMode::LastRowPerLane)?;
        self.logits_buffer_rows(1)
    }

    /// Multimodal fused-final prefill forward pass that projects ONLY the final token's
    /// unembedding (`[1, effective_vocab_size()]`) while also capturing intra-chunk
    /// [`Inkling2ShortConvCheckpoint`]s at `ckpt_rel_depths`.
    pub fn forward_visual_last_logit_with_checkpoints(
        &mut self,
        session: &mut Inkling2GpuSession,
        tokens: &[u32],
        visual_overrides: &[Inkling2VisualOverride<'_>],
        ckpt_rel_depths: &[usize],
    ) -> Result<(Buffer, Vec<Inkling2ShortConvCheckpoint>), ModelError> {
        let ckpts = self
            .run_single_with_checkpoints::<fn(&Encoder<'_>, &Buffer) -> Result<(), GpuError>>(
                session,
                tokens,
                visual_overrides,
                LogitMode::LastRowPerLane,
                ckpt_rel_depths,
                None,
            )?;
        Ok((self.logits_buffer_rows(1)?, ckpts))
    }

    /// Multimodal fused-final prefill forward pass that projects ONLY the final token's
    /// unembedding (`[1, effective_vocab_size()]`), invokes `after_logits(encoder, logits)`
    /// on the same Metal command buffer, and captures intra-chunk
    /// [`Inkling2ShortConvCheckpoint`]s at `ckpt_rel_depths`.
    pub fn forward_visual_last_logit_with_checkpoints_and_sampler<F>(
        &mut self,
        session: &mut Inkling2GpuSession,
        tokens: &[u32],
        visual_overrides: &[Inkling2VisualOverride<'_>],
        ckpt_rel_depths: &[usize],
        after_logits: F,
    ) -> Result<Vec<Inkling2ShortConvCheckpoint>, ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        self.run_single_with_checkpoints(
            session,
            tokens,
            visual_overrides,
            LogitMode::LastRowPerLane,
            ckpt_rel_depths,
            Some(after_logits),
        )
    }

    /// Like [`Self::forward_visual_last_logit_with_checkpoints_and_sampler`], projecting the
    /// last `last_k` rows (`[last_k, effective_vocab_size()]`) so trailing chat-framing tokens
    /// can be self-speculated inside the final prefill pass without an extra model forward.
    pub fn forward_visual_last_k_logits_with_checkpoints_and_sampler<F>(
        &mut self,
        session: &mut Inkling2GpuSession,
        tokens: &[u32],
        visual_overrides: &[Inkling2VisualOverride<'_>],
        ckpt_rel_depths: &[usize],
        last_k: usize,
        after_logits: F,
    ) -> Result<Vec<Inkling2ShortConvCheckpoint>, ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        self.run_single_with_checkpoints(
            session,
            tokens,
            visual_overrides,
            LogitMode::LastKPerLane(last_k),
            ckpt_rel_depths,
            Some(after_logits),
        )
    }

    /// Snapshot `session`, verify all `draft_tokens` (`W = draft_tokens.len()`) in
    /// one batched pass on GPU, and return `(pre_verify_snapshot, gpu_logits_view)`.
    pub fn verify_draft_gpu_logits(
        &mut self,
        session: &mut Inkling2GpuSession,
        draft_tokens: &[u32],
    ) -> Result<(Inkling2GpuSnapshot, Buffer), ModelError> {
        if draft_tokens.is_empty() {
            return Err(ModelError::EmptyInput);
        }
        let snapshot = session.snapshot_for_draft(draft_tokens.len());
        let logits_buf = self.forward_gpu_logits(session, draft_tokens)?;
        Ok((snapshot, logits_buf))
    }

    /// Borrow `[rows, effective_vocab_size()]` GPU FP32 logits from the most recent forward.
    pub fn logits_buffer_rows(&self, rows: usize) -> Result<Buffer, ModelError> {
        let v_eff = self.config.text.effective_vocab_size();
        Ok(self.workspace.logits_raw.f32_rows(0, rows, v_eff)?)
    }

    /// Virtual-Layer-First batched multi-token forward pass across `tokens`,
    /// returning `[tokens.len() * effective_vocab_size()]` softcapped logits.
    pub fn prefill(
        &mut self,
        session: &mut Inkling2GpuSession,
        tokens: &[u32],
    ) -> Result<Vec<f32>, ModelError> {
        self.forward_batch(session, tokens)
    }

    /// Incremental single-token decode step (`M = 1` Indirect Grouped MoE GEMV),
    /// returning `[effective_vocab_size()]` softcapped logits.
    pub fn decode_step(
        &mut self,
        session: &mut Inkling2GpuSession,
        token: u32,
    ) -> Result<Vec<f32>, ModelError> {
        self.forward_batch(session, &[token])
    }

    /// Snapshot `session`, verify all `draft_tokens` (`W = draft_tokens.len()`) in
    /// one batched pass, and return `(pre_verify_snapshot, verify_logits)`.
    pub fn verify_draft_tokens(
        &mut self,
        session: &mut Inkling2GpuSession,
        draft_tokens: &[u32],
    ) -> Result<(Inkling2GpuSnapshot, Vec<f32>), ModelError> {
        if draft_tokens.is_empty() {
            return Err(ModelError::EmptyInput);
        }
        let snapshot = session.snapshot_for_draft(draft_tokens.len());
        let logits = self.forward_batch(session, draft_tokens)?;
        Ok((snapshot, logits))
    }

    /// Execute one shared Virtual-Layer-First GPU forward pass across `lanes` (`1..=N`
    /// independent sequences, `total_rows = sum(lane.tokens.len())`), reading all static
    /// model weights once per virtual visit while keeping each lane's paged KV tables
    /// and ShortConv rings strictly isolated, and invoke `after_logits(encoder, logits)`
    /// on the same open Metal command buffer before committing.
    pub fn forward_lanes_with<F>(
        &mut self,
        lanes: &mut [Inkling2BatchLane<'_>],
        after_logits: F,
    ) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        self.run_lanes_internal(lanes, &[], LogitMode::AllRows, None, Some(after_logits))
    }

    /// Whether all routed MoE experts are fixed in UMA (`moe_stream` is inactive).
    pub fn is_moe_resident(&self) -> bool {
        self.moe_stream.is_none()
    }

    /// Whether hidden-state capture slots are currently enabled on this model.
    pub fn has_active_capture(&self) -> bool {
        self.capture.as_ref().is_some_and(|c| c.enabled)
    }

    /// Whether 1-step GPU lookahead decode is supported without host-GPU hazards.
    pub fn supports_lookahead_decode(&self) -> bool {
        self.is_fully_promoted_resident() && !self.has_active_capture()
    }

    /// Slot-indexed deferred variant of [`Self::forward_lanes_with`] using
    /// double-buffered `slot & 1` host token and KV page-table buffers.
    pub fn forward_lanes_slot_deferred<F>(
        &mut self,
        lanes: &mut [Inkling2BatchLane<'_>],
        slot: usize,
        after_logits: F,
    ) -> Result<Inkling2DeferredForward, ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        self.run_lanes_encode_deferred_slot(
            lanes,
            slot,
            &[],
            LogitMode::AllRows,
            None,
            Some(after_logits),
        )
    }

    /// Encode and commit a 1-token single-lane decode step reading the input token ID
    /// directly from GPU `token_buf` (`u32` at byte offset `0`) at logical position
    /// `session.seq_len() + pos_offset`, using double-buffered `slot & 1` KV page tables.
    pub fn forward_single_lane_from_token_buf_deferred<F>(
        &mut self,
        session: &mut Inkling2GpuSession,
        token_buf: &Buffer,
        pos_offset: usize,
        slot: usize,
        after_logits: F,
    ) -> Result<Inkling2DeferredForward, ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let token_bufs = std::slice::from_ref(token_buf);
        let mut sessions = [session];
        self.forward_lanes_from_token_bufs_deferred(
            &mut sessions,
            token_bufs,
            pos_offset,
            slot,
            after_logits,
        )
    }

    /// Encode and commit a batched 1-token-per-lane decode step across `sessions`
    /// (`1..=MAX_BATCHED_STATE_LANES`), reading each lane's input token ID directly
    /// from `token_bufs[lane]` on GPU at logical position `session.seq_len() + pos_offset`
    /// using double-buffered `slot & 1` KV page tables.
    pub fn forward_lanes_from_token_bufs_deferred<F>(
        &mut self,
        sessions: &mut [&mut Inkling2GpuSession],
        token_bufs: &[Buffer],
        pos_offset: usize,
        slot: usize,
        after_logits: F,
    ) -> Result<Inkling2DeferredForward, ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        if sessions.is_empty() || sessions.len() != token_bufs.len() {
            return Err(ModelError::EmptyInput);
        }
        if sessions.len() > MAX_BATCHED_STATE_LANES {
            return Err(ModelError::InvalidRollback(format!(
                "forward_lanes_from_token_bufs_deferred supports at most {MAX_BATCHED_STATE_LANES} lanes, got {}",
                sessions.len()
            )));
        }
        if !self.is_fully_promoted_resident() {
            return Err(ModelError::InvalidRollback(
                "lookahead token-buffer decode requires resident MoE".into(),
            ));
        }
        let slot = slot & 1;
        let batch = sessions.len();
        let total_visits = self.schedule.total_virtual_layers()?;
        let mut start_positions = Vec::with_capacity(batch);
        for session in sessions.iter() {
            if session.visits.len() != total_visits {
                return Err(ModelError::InvalidRollback(
                    "session visit count does not match model schedule".into(),
                ));
            }
            if !Arc::ptr_eq(&session.global_kv.pool, &self.global_kv_pool)
                || !Arc::ptr_eq(&session.local_kv.pool, &self.local_kv_pool)
            {
                return Err(ModelError::InvalidRollback(
                    "session KV page pools belong to a different Inkling2Model instance".into(),
                ));
            }
            let start_pos = session
                .seq_len
                .checked_add(pos_offset)
                .ok_or(SwaError::SizeOverflow)?;
            start_positions.push(start_pos);
        }

        self.ensure_workspace_capacity(batch, batch)?;
        for (session, &start_pos) in sessions.iter_mut().zip(start_positions.iter()) {
            self.ensure_session_kv_for_write_at_slot(session, start_pos, 1, slot)?;
        }

        let _guard = self.device.active_work_guard();
        {
            let mut specs = Vec::with_capacity(batch);
            for (row_off, (session, &start_pos)) in
                sessions.iter().zip(start_positions.iter()).enumerate()
            {
                specs.push(LaneExecSpec {
                    session,
                    row_offset: row_off,
                    rows: 1,
                    start_pos,
                    page_table_slot: slot,
                });
            }

            let mut enc = self.device.encode()?;
            let encode_res = (|| -> Result<(), ModelError> {
                self.encode_forward_graph(
                    &mut enc,
                    &specs,
                    InklingTokenInput::GpuBufs(token_bufs),
                    &[],
                    batch,
                    LogitMode::AllRows,
                    None,
                    false,
                )?;
                let logits = self.logits_buffer_rows(batch)?;
                after_logits(&enc, &logits)?;
                Ok(())
            })();
            if let Err(err) = encode_res {
                let _ = enc.finish();
                return Err(err);
            }
            let commit = enc.finish_deferred()?;
            Ok(Inkling2DeferredForward {
                commit,
                lane_rows: vec![1; batch],
            })
        }
    }

    /// Wait for a deferred GPU forward started by
    /// [`Self::forward_lanes_slot_deferred`],
    /// [`Self::forward_single_lane_from_token_buf_deferred`], or
    /// [`Self::forward_lanes_from_token_bufs_deferred`], advance MoE stream
    /// epochs, and update logical session counters and Local SWA windows for
    /// `sessions`.
    ///
    /// Pass `sessions = &mut []` to wait and settle MoE epochs cleanly while
    /// discarding session advancement (e.g., if every lane terminated on CPU
    /// while the forward was in flight).
    pub fn finish_deferred_lanes(
        &self,
        deferred: Inkling2DeferredForward,
        sessions: &mut [&mut Inkling2GpuSession],
    ) -> Result<(), ModelError> {
        let mut selective: Vec<Option<&mut Inkling2GpuSession>> =
            sessions.iter_mut().map(|s| Some(&mut **s)).collect();
        self.finish_deferred_lanes_selective(deferred, &mut selective)
    }

    /// Selective variant of [`Self::finish_deferred_lanes`] for multi-lane lookahead:
    /// waits for GPU completion once, then advances logical counters and Local SWA
    /// windows ONLY for `Some(session)` lanes while discarding `None` lanes.
    pub fn finish_deferred_lanes_selective(
        &self,
        deferred: Inkling2DeferredForward,
        sessions: &mut [Option<&mut Inkling2GpuSession>],
    ) -> Result<(), ModelError> {
        if let Err(err) = deferred.commit.wait() {
            self.poison_moe_stream();
            return Err(err.into());
        }
        self.advance_moe_completed_epochs();

        // Advance logical counters per surviving lane after GPU completion succeeds, and
        // reclaim expired Local SWA prefix pages outside `(window_size + spec_capacity + holdback)`.
        for (session_opt, rows) in sessions.iter_mut().zip(deferred.lane_rows.iter().copied()) {
            let Some(session) = session_opt.as_deref_mut() else {
                continue;
            };
            for visit in &mut session.visits {
                visit.k_sconv_meta.step_count += rows;
                visit.v_sconv_meta.step_count += rows;
                visit.attn_sconv_meta.step_count += rows;
                visit.mlp_sconv_meta.step_count += rows;
            }
            session.seq_len += rows;
            let retain = session
                .local_kv
                .retain_tokens
                .saturating_add(session.checkpoint_holdback_tokens);
            let min_live = session.seq_len.saturating_sub(retain);
            session.local_kv.trim_before_token(min_live);
        }
        Ok(())
    }

    /// Like [`Self::forward_lanes_with`], except `lm_head` and softcap run ONLY on the
    /// last token of each lane (`logits` has `[lanes.len(), effective_vocab_size()]` rows).
    pub fn forward_lanes_last_logits_with<F>(
        &mut self,
        lanes: &mut [Inkling2BatchLane<'_>],
        after_logits: F,
    ) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        self.run_lanes_internal(
            lanes,
            &[],
            LogitMode::LastRowPerLane,
            None,
            Some(after_logits),
        )
    }

    /// Like [`Self::forward_lanes_last_logits_with`], projecting the last `last_k` rows of
    /// each lane (`logits` has `[lanes.len() * last_k, effective_vocab_size()]` rows).
    pub fn forward_lanes_last_k_logits_with<F>(
        &mut self,
        lanes: &mut [Inkling2BatchLane<'_>],
        last_k: usize,
        after_logits: F,
    ) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        self.run_lanes_internal(
            lanes,
            &[],
            LogitMode::LastKPerLane(last_k),
            None,
            Some(after_logits),
        )
    }

    /// Batched 1-token-per-lane GPU decode across `sessions` (`B = sessions.len() == tokens.len()`),
    /// returning `[B, effective_vocab_size()]` softcapped FP32 logits in GPU memory.
    pub fn forward_batch_tokens(
        &mut self,
        sessions: &mut [&mut Inkling2GpuSession],
        tokens: &[u32],
    ) -> Result<Buffer, ModelError> {
        if sessions.is_empty() || sessions.len() != tokens.len() {
            return Err(ModelError::EmptyInput);
        }
        let mut batch_lanes: Vec<Inkling2BatchLane<'_>> = sessions
            .iter_mut()
            .zip(tokens.iter())
            .map(|(s, tok)| Inkling2BatchLane {
                session: s,
                tokens: std::slice::from_ref(tok),
            })
            .collect();
        self.forward_lanes_with(&mut batch_lanes, |_, _| Ok(()))?;
        self.logits_buffer_rows(tokens.len())
    }

    fn ensure_workspace_capacity(
        &mut self,
        total_rows: usize,
        logit_rows: usize,
    ) -> Result<(), ModelError> {
        let round_cap = |rows: usize| -> usize {
            if rows <= 512 {
                rows.next_power_of_two().max(MAX_MOE_INDIRECT_GEMV_TOKENS)
            } else {
                rows.div_ceil(128) * 128
            }
        };
        let v_eff = self.config.text.effective_vocab_size();
        if total_rows > self.workspace.max_batch {
            let next_batch = round_cap(total_rows);
            let keep_logit_cap = self.workspace.logit_rows_cap.max(logit_rows);
            let keep_stage_cap = self.workspace.sconv_ckpt_stage.len();
            let mut next_ws =
                ForwardWorkspace::allocate(&self.device, &self.config, next_batch, keep_logit_cap)?;
            next_ws.ensure_sconv_ckpt_stage(&self.device, keep_stage_cap)?;
            next_ws.bf16_prequant_k_i8 = self.workspace.bf16_prequant_k_i8.take();
            next_ws.bf16_prequant_k_scale = self.workspace.bf16_prequant_k_scale.take();
            self.workspace = next_ws;
        } else if logit_rows > 0 {
            self.workspace
                .ensure_logit_rows(&self.device, v_eff, logit_rows)?;
        }
        if let Some(stream) = &self.moe_stream {
            let mut st = stream.borrow_mut();
            if total_rows > st.stream_ws.max_tokens() {
                let next_batch = round_cap(total_rows);
                st.stream_ws = MoeStreamWorkspace::allocate(
                    &self.device,
                    next_batch,
                    self.config.text.num_experts_per_tok,
                    self.config.text.hidden_size,
                )?;
            }
        }
        if let Some(cap) = self.capture.as_mut().filter(|c| c.enabled) {
            if total_rows > cap.max_rows {
                let next_rows = round_cap(total_rows);
                let bytes = next_rows
                    .checked_mul(cap.hidden_size)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or(SwaError::SizeOverflow)?;
                let mut new_slots = Vec::with_capacity(cap.visit_ids.len());
                for _ in &cap.visit_ids {
                    new_slots.push(self.device.buffer(bytes)?);
                }
                cap.slots = new_slots;
                cap.max_rows = next_rows;
            }
        }
        Ok(())
    }

    fn ensure_session_kv_for_write(
        &self,
        session: &mut Inkling2GpuSession,
        rows: usize,
    ) -> Result<(), ModelError> {
        let start_pos = session.seq_len;
        self.ensure_session_kv_for_write_at_slot(session, start_pos, rows, 0)
    }

    fn ensure_session_kv_for_write_at_slot(
        &self,
        session: &mut Inkling2GpuSession,
        start_pos: usize,
        rows: usize,
        slot: usize,
    ) -> Result<(), ModelError> {
        let slot = slot & 1;
        if self.num_global_visits > 0 {
            session
                .global_kv
                .ensure_for_write_slot(&self.device, start_pos, rows, slot)?;
        } else {
            session.global_kv.sync_page_table_slot(&self.device, slot)?;
        }
        if self.num_local_visits > 0 {
            session
                .local_kv
                .ensure_for_write_slot(&self.device, start_pos, rows, slot)?;
        } else {
            session.local_kv.sync_page_table_slot(&self.device, slot)?;
        }
        Ok(())
    }

    fn ensure_workspace_and_caches_lanes_slot(
        &mut self,
        lanes: &mut [Inkling2BatchLane<'_>],
        total_rows: usize,
        logit_rows: usize,
        slot: usize,
    ) -> Result<(), ModelError> {
        self.ensure_workspace_capacity(total_rows, logit_rows)?;
        if self.global_kv_pool.layout().format == KvFormat::Bf16
            && lanes.len() == 1
            && total_rows >= 128
        {
            let prefix_pages = lanes[0].session.seq_len / 32;
            if prefix_pages >= 256 {
                self.workspace.ensure_bf16_prequant_k(
                    &self.device,
                    prefix_pages,
                    self.config.text.num_key_value_heads,
                )?;
            }
        }
        for lane in lanes {
            let start_pos = lane.session.seq_len;
            self.ensure_session_kv_for_write_at_slot(
                lane.session,
                start_pos,
                lane.tokens.len(),
                slot,
            )?;
        }
        Ok(())
    }

    fn forward_batch(
        &mut self,
        session: &mut Inkling2GpuSession,
        tokens: &[u32],
    ) -> Result<Vec<f32>, ModelError> {
        self.run_forward_batch(session, tokens, &[], LogitMode::AllRows)?;
        let logits_view = self.logits_buffer_rows(tokens.len())?;
        Ok(logits_view.read_f32()?)
    }

    fn run_forward_batch(
        &mut self,
        session: &mut Inkling2GpuSession,
        tokens: &[u32],
        visual_overrides: &[Inkling2VisualOverride<'_>],
        logit_mode: LogitMode,
    ) -> Result<(), ModelError> {
        let mut single = [Inkling2BatchLane { session, tokens }];
        self.run_lanes_internal::<fn(&Encoder<'_>, &Buffer) -> Result<(), GpuError>>(
            &mut single,
            visual_overrides,
            logit_mode,
            None,
            None,
        )
    }

    fn run_single_with_checkpoints<F>(
        &mut self,
        session: &mut Inkling2GpuSession,
        tokens: &[u32],
        visual_overrides: &[Inkling2VisualOverride<'_>],
        logit_mode: LogitMode,
        ckpt_rel_depths: &[usize],
        after_logits: Option<F>,
    ) -> Result<Vec<Inkling2ShortConvCheckpoint>, ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        if ckpt_rel_depths.is_empty() {
            let mut single = [Inkling2BatchLane { session, tokens }];
            self.run_lanes_internal(
                &mut single,
                visual_overrides,
                logit_mode,
                None,
                after_logits,
            )?;
            return Ok(Vec::new());
        }
        let batch = tokens.len();
        for &rel_d in ckpt_rel_depths {
            if rel_d == 0 || rel_d > batch {
                return Err(ModelError::InvalidRollback(format!(
                    "invalid intra-chunk checkpoint offset {rel_d} for chunk length {batch}"
                )));
            }
        }
        let start_pos = session.seq_len;
        let max_lags = session.sconv_max_lags;
        let pre_sconv = if max_lags > 0 && ckpt_rel_depths.iter().any(|&r| r < max_lags) {
            Some(session.shortconv_checkpoint()?)
        } else {
            None
        };

        let total_visits = self.schedule.total_virtual_layers()?;
        let d = self.config.text.hidden_size;
        let kv_dim = self.config.text.kv_dim();
        let visit_stride_floats = max_lags * (2 * kv_dim + 2 * d);
        let ckpt_stride_floats = total_visits * visit_stride_floats;
        let total_floats = ckpt_rel_depths.len() * ckpt_stride_floats;
        self.workspace
            .ensure_sconv_ckpt_stage(&self.device, total_floats * 4)?;
        let stage_buf = self.workspace.sconv_ckpt_stage.clone();
        let stage = IntraChunkSconvStage {
            rel_depths: ckpt_rel_depths,
            max_lags,
            visit_stride_floats,
            ckpt_stride_floats,
            buf: &stage_buf,
        };

        {
            let mut single = [Inkling2BatchLane { session, tokens }];
            self.run_lanes_internal(
                &mut single,
                visual_overrides,
                logit_mode,
                Some(&stage),
                after_logits,
            )?;
        }

        let raw_stage = if total_floats > 0 {
            stage_buf.read_range(0, total_floats * 4)?
        } else {
            Vec::new()
        };

        let mut out = Vec::with_capacity(ckpt_rel_depths.len());
        for (ci, &rel_d) in ckpt_rel_depths.iter().enumerate() {
            let ckpt_seq = start_pos + rel_d;
            let lags = ckpt_seq.min(max_lags);
            let avail_in_chunk = rel_d.min(lags);
            let mut visits_state = Vec::with_capacity(total_visits);
            for v in 0..total_visits {
                let base_bytes = (ci * ckpt_stride_floats + v * visit_stride_floats) * 4;
                let k_sec = base_bytes;
                let v_sec = k_sec + max_lags * kv_dim * 4;
                let a_sec = v_sec + max_lags * kv_dim * 4;
                let m_sec = a_sec + max_lags * d * 4;

                let assemble = |sec_off: usize, ch: usize, pre_blob: Option<&[u8]>| -> Vec<u8> {
                    let rb = ch * 4;
                    let mut dst = Vec::with_capacity(lags * rb);
                    for lag in 1..=lags {
                        if lag <= avail_in_chunk {
                            // `avail_in_chunk` rows `[rel_d - avail_in_chunk .. rel_d)` were copied
                            // chronologically into `[0 .. avail_in_chunk)`, so `rel_d - lag` is at
                            // index `avail_in_chunk - lag`.
                            let idx = avail_in_chunk - lag;
                            let off = sec_off + idx * rb;
                            dst.extend_from_slice(&raw_stage[off..off + rb]);
                        } else if let Some(pre) = pre_blob {
                            let pre_lag = lag - rel_d;
                            let off = (pre_lag - 1) * rb;
                            dst.extend_from_slice(&pre[off..off + rb]);
                        }
                    }
                    dst
                };

                let pre_v = pre_sconv.as_ref().map(|p| &p.visits[v]);
                visits_state.push(VisitShortConvLagState {
                    k_bytes: assemble(k_sec, kv_dim, pre_v.map(|pv| pv.k_bytes.as_slice())),
                    v_bytes: assemble(v_sec, kv_dim, pre_v.map(|pv| pv.v_bytes.as_slice())),
                    attn_bytes: assemble(a_sec, d, pre_v.map(|pv| pv.attn_bytes.as_slice())),
                    mlp_bytes: assemble(m_sec, d, pre_v.map(|pv| pv.mlp_bytes.as_slice())),
                });
            }
            out.push(Inkling2ShortConvCheckpoint {
                seq_len: ckpt_seq,
                lags,
                visits: visits_state,
            });
        }
        Ok(out)
    }

    fn run_lanes_internal<F>(
        &mut self,
        lanes: &mut [Inkling2BatchLane<'_>],
        visual_overrides: &[Inkling2VisualOverride<'_>],
        logit_mode: LogitMode,
        sconv_stage: Option<&IntraChunkSconvStage<'_>>,
        after_logits: Option<F>,
    ) -> Result<(), ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let deferred = self.run_lanes_encode_deferred(
            lanes,
            visual_overrides,
            logit_mode,
            sconv_stage,
            after_logits,
        )?;
        let mut sessions: Vec<&mut Inkling2GpuSession> =
            lanes.iter_mut().map(|lane| &mut *lane.session).collect();
        self.finish_deferred_lanes(deferred, &mut sessions)
    }

    fn run_lanes_encode_deferred<F>(
        &mut self,
        lanes: &mut [Inkling2BatchLane<'_>],
        visual_overrides: &[Inkling2VisualOverride<'_>],
        logit_mode: LogitMode,
        sconv_stage: Option<&IntraChunkSconvStage<'_>>,
        after_logits: Option<F>,
    ) -> Result<Inkling2DeferredForward, ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        self.run_lanes_encode_deferred_slot(
            lanes,
            0,
            visual_overrides,
            logit_mode,
            sconv_stage,
            after_logits,
        )
    }

    fn run_lanes_encode_deferred_slot<F>(
        &mut self,
        lanes: &mut [Inkling2BatchLane<'_>],
        slot: usize,
        visual_overrides: &[Inkling2VisualOverride<'_>],
        logit_mode: LogitMode,
        sconv_stage: Option<&IntraChunkSconvStage<'_>>,
        after_logits: Option<F>,
    ) -> Result<Inkling2DeferredForward, ModelError>
    where
        F: FnOnce(&Encoder<'_>, &Buffer) -> Result<(), GpuError>,
    {
        let slot = slot & 1;
        if lanes.is_empty() {
            return Err(ModelError::EmptyInput);
        }
        let total_visits = self.schedule.total_virtual_layers()?;
        let vocab_size = self.config.text.vocab_size;

        let mut total_rows = 0usize;
        for lane in lanes.iter() {
            if lane.tokens.is_empty() {
                return Err(ModelError::EmptyInput);
            }
            if lane.session.visits.len() != total_visits {
                return Err(ModelError::InvalidRollback(
                    "session visit count does not match model schedule".into(),
                ));
            }
            if !Arc::ptr_eq(&lane.session.global_kv.pool, &self.global_kv_pool)
                || !Arc::ptr_eq(&lane.session.local_kv.pool, &self.local_kv_pool)
            {
                return Err(ModelError::InvalidRollback(
                    "session KV page pools belong to a different Inkling2Model instance".into(),
                ));
            }
            for &tok in lane.tokens {
                if (tok as usize) >= vocab_size {
                    return Err(ModelError::TokenOutOfVocabulary {
                        token: tok,
                        vocab_size,
                    });
                }
            }
            total_rows = total_rows
                .checked_add(lane.tokens.len())
                .ok_or(SwaError::SizeOverflow)?;
        }
        for ov in visual_overrides {
            let end = ov
                .dst_row_offset
                .checked_add(ov.rows)
                .ok_or(SwaError::SizeOverflow)?;
            if end > total_rows {
                return Err(ModelError::Vision(VisionError::InvalidInput(format!(
                    "visual override span {}..{} exceeds batch rows {total_rows}",
                    ov.dst_row_offset, end
                ))));
            }
        }

        let logit_rows = match logit_mode {
            LogitMode::None => 0,
            LogitMode::AllRows => total_rows,
            LogitMode::LastRowPerLane => lanes.len(),
            LogitMode::LastKPerLane(k) => {
                if k == 0 || lanes.iter().any(|l| l.tokens.len() < k) {
                    return Err(ModelError::InvalidRollback(format!(
                        "LastKPerLane({k}) requires non-zero k <= every lane's token count"
                    )));
                }
                lanes.len().checked_mul(k).ok_or(SwaError::SizeOverflow)?
            }
        };
        self.ensure_workspace_and_caches_lanes_slot(lanes, total_rows, logit_rows, slot)?;

        if lanes.len() == 1 {
            self.workspace
                .token_ids_slot_mut(slot)
                .write_u32(lanes[0].tokens)?;
        } else {
            let mut flat_tokens = Vec::with_capacity(total_rows);
            for lane in lanes.iter() {
                flat_tokens.extend_from_slice(lane.tokens);
            }
            self.workspace
                .token_ids_slot_mut(slot)
                .write_u32(&flat_tokens)?;
        }

        let _guard = self.device.active_work_guard();
        {
            let mut specs = Vec::with_capacity(lanes.len());
            let mut row_off = 0usize;
            for lane in lanes.iter() {
                let rows = lane.tokens.len();
                specs.push(LaneExecSpec {
                    session: lane.session,
                    row_offset: row_off,
                    rows,
                    start_pos: lane.session.seq_len,
                    page_table_slot: slot,
                });
                row_off += rows;
            }

            let mut enc = if self.is_fully_promoted_resident() {
                self.device.encode()?
            } else {
                self.device.encode_plain()?
            };
            let encode_res = (|| -> Result<(), ModelError> {
                self.encode_forward_graph(
                    &mut enc,
                    &specs,
                    InklingTokenInput::WorkspaceSlot(slot),
                    visual_overrides,
                    total_rows,
                    logit_mode,
                    sconv_stage,
                    false,
                )?;
                if let Some(cb) = after_logits {
                    let logits = self.logits_buffer_rows(logit_rows.max(1))?;
                    cb(&enc, &logits)?;
                }
                Ok(())
            })();
            if let Err(err) = encode_res {
                if enc.finish().is_ok() {
                    self.release_moe_pins_after_drain();
                } else {
                    self.poison_moe_stream();
                }
                return Err(err);
            }
            let commit = match enc.finish_deferred() {
                Ok(c) => c,
                Err(err) => {
                    self.poison_moe_stream();
                    return Err(err.into());
                }
            };
            let lane_rows: Vec<usize> = lanes.iter().map(|l| l.tokens.len()).collect();
            Ok(Inkling2DeferredForward { commit, lane_rows })
        }
    }

    fn advance_moe_completed_epochs(&self) {
        if let Some(stream) = &self.moe_stream {
            stream.borrow_mut().advance_all_completed_epochs();
        }
    }

    fn release_moe_pins_after_drain(&self) {
        if let Some(stream) = &self.moe_stream {
            stream.borrow_mut().release_all_pins_after_drain();
        }
    }

    fn poison_moe_stream(&self) {
        if let Some(stream) = &self.moe_stream {
            stream.borrow_mut().mark_poisoned();
        }
    }

    fn encode_capture_if_requested(
        &self,
        enc: &Encoder<'_>,
        visit_id: usize,
        src: &Buffer,
        batch: usize,
    ) -> Result<(), ModelError> {
        if let Some(cap) = self.capture.as_ref().filter(|c| c.enabled) {
            let d = cap.hidden_size;
            for (slot_idx, &wanted) in cap.visit_ids.iter().enumerate() {
                if wanted == visit_id {
                    let dst = cap.slots[slot_idx].f32_rows(cap.row_offset, batch, d)?;
                    encode_copy_f32(enc, src, &dst, batch * d)?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_forward_graph<'a>(
        &'a self,
        enc: &mut Encoder<'a>,
        lanes: &[LaneExecSpec<'_>],
        token_input: InklingTokenInput<'_>,
        visual_overrides: &[Inkling2VisualOverride<'_>],
        batch: usize,
        logit_mode: LogitMode,
        sconv_stage: Option<&IntraChunkSconvStage<'_>>,
        is_tree_batch: bool,
    ) -> Result<(), ModelError> {
        let t = &self.config.text;
        let ws = &self.workspace;
        let d = t.hidden_size;
        let bd = batch * d;
        let eps = t.rms_norm_eps;

        // 1. Token embedding gather + embedding RMSNorm -> `ws.cur[batch, d]`.
        let embed_tmp = ws.attn_in_buf.f32_rows(0, batch, d)?;
        match token_input {
            InklingTokenInput::WorkspaceSlot(slot) => {
                self.embed
                    .encode(enc, batch, ws.token_ids_slot(slot), &embed_tmp)?;
            }
            InklingTokenInput::GpuBufs(bufs) => {
                if bufs.len() == 1 && batch == 1 {
                    self.embed.encode(enc, 1, &bufs[0], &embed_tmp)?;
                } else {
                    for (r, token_buf) in bufs.iter().enumerate() {
                        let dst_row = ws.attn_in_buf.f32_rows(r, 1, d)?;
                        self.embed.encode(enc, 1, token_buf, &dst_row)?;
                    }
                }
            }
        }
        encode_rmsnorm(enc, &embed_tmp, &self.embed_norm, &ws.cur, d, batch, eps)?;
        // 1b. Overwrite visual placeholder positions directly in `ws.cur` (bypassing
        // `embed_norm`, matching `modeling_inkling2.py` / `Inkling2LoopTarget.cpp`).
        for ov in visual_overrides {
            if ov.rows == 0 {
                continue;
            }
            let src = ov.features.f32_rows(ov.src_row_offset, ov.rows, d)?;
            let dst = ws.cur.f32_rows(ov.dst_row_offset, ov.rows, d)?;
            encode_copy_f32(enc, &src, &dst, ov.rows * d)?;
        }

        let core_start = t.loop_config.core_start;
        let core_end = t.loop_config.core_end;
        let num_passes = t.loop_config.num_passes;
        let norm_vals = t.attn_res_normalize_values;
        let use_bf16_attn_res = d >= 512 && self.activation_format.uses_bf16_prefill();
        let mut num_blocks = 0usize;
        let mut visit_idx = 0usize;

        let prefill_is_final = logit_mode != LogitMode::None;

        // 2. Virtual-Layer-First Prelude (`0..core_start`).
        for ip in 0..core_start {
            self.encode_capture_if_requested(enc, visit_idx, &ws.cur, batch)?;
            self.encode_visit(
                enc,
                visit_idx,
                ip,
                false,
                &mut num_blocks,
                lanes,
                batch,
                sconv_stage,
                is_tree_batch,
                prefill_is_final,
            )?;
            visit_idx += 1;
            if (visit_idx == 2 && core_start >= 2) || (batch >= 32 && visit_idx.is_multiple_of(6)) {
                enc.flush_command_buffer()?;
            }
        }
        if core_start > 0 && core_start < 2 {
            enc.flush_command_buffer()?;
        }

        // 3. Virtual-Layer-First Looped Core (`core_start..core_end` x `num_passes`).
        encode_copy_f32(enc, &ws.cur, &ws.prelude_cur, bd)?;
        let prelude_block_count = num_blocks;
        let mut bank_len = 0usize;

        for pass_idx in 0..num_passes {
            if pass_idx > 0 {
                let skip = prelude_block_count
                    + usize::from(core_start.is_multiple_of(t.n_layers_per_attn_res_block));
                bank_len = num_blocks.saturating_sub(skip);
                if bank_len > 0 {
                    if use_bf16_attn_res {
                        let src_blocks = ws
                            .attn_res_blocks
                            .byte_slice(skip * bd * 2, bank_len * bd * 2)?;
                        let dst_blocks = ws.bank_blocks.byte_slice(0, bank_len * bd * 2)?;
                        encode_copy_bf16_unpadded(enc, &src_blocks, &dst_blocks, bank_len * bd)?;
                    } else {
                        let src_blocks =
                            ws.attn_res_blocks
                                .f32_rows(skip * batch, bank_len * batch, d)?;
                        let dst_blocks = ws.bank_blocks.f32_rows(0, bank_len * batch, d)?;
                        encode_copy_f32(enc, &src_blocks, &dst_blocks, bank_len * bd)?;
                    }
                }
                encode_copy_f32(enc, &ws.cur, &ws.bank_out, bd)?;
                encode_copy_f32(enc, &ws.prelude_cur, &ws.cur, bd)?;
                num_blocks = prelude_block_count;
            }

            for ip in core_start..core_end {
                let has_msgs = pass_idx > 0;
                if has_msgs {
                    let mq_buf = &self.core_msg_queries[ip - core_start];
                    let bank_opt = (bank_len > 0).then_some(&ws.bank_blocks);
                    Self::encode_attn_res_mix_auto(
                        enc,
                        use_bf16_attn_res,
                        bank_opt,
                        bank_len,
                        &ws.bank_out,
                        mq_buf,
                        &ws.attn_res_scratch,
                        &ws.msg_buf,
                        batch,
                        d,
                        4,
                        norm_vals,
                        eps,
                        true,
                        None,
                    )?;
                }

                self.encode_capture_if_requested(enc, visit_idx, &ws.cur, batch)?;
                self.encode_visit(
                    enc,
                    visit_idx,
                    ip,
                    has_msgs,
                    &mut num_blocks,
                    lanes,
                    batch,
                    sconv_stage,
                    is_tree_batch,
                    prefill_is_final,
                )?;
                visit_idx += 1;
                if batch >= 32 && visit_idx.is_multiple_of(6) {
                    enc.flush_command_buffer()?;
                }
            }
        }

        // 4. Virtual-Layer-First Coda (`core_end..num_hidden_layers`).
        for ip in core_end..t.num_hidden_layers {
            self.encode_capture_if_requested(enc, visit_idx, &ws.cur, batch)?;
            self.encode_visit(
                enc,
                visit_idx,
                ip,
                false,
                &mut num_blocks,
                lanes,
                batch,
                sconv_stage,
                is_tree_batch,
                prefill_is_final,
            )?;
            visit_idx += 1;
            if batch >= 32 && visit_idx.is_multiple_of(6) {
                enc.flush_command_buffer()?;
            }
        }
        debug_assert_eq!(visit_idx, lanes[0].session.visits.len());

        if let Some(stream) = &self.moe_stream {
            stream.borrow_mut().drain_pending_prefetch()?;
        }

        // 5. Final depth mix + RMSNorm + optional Unembed + in-place Logit Softcapping.
        let need_final_norm = logit_mode != LogitMode::None
            || self
                .capture
                .as_ref()
                .is_some_and(|c| c.enabled && c.visit_ids.contains(&visit_idx));
        if need_final_norm {
            Self::encode_attn_res_mix_auto(
                enc,
                use_bf16_attn_res,
                (num_blocks > 0).then_some(&ws.attn_res_blocks),
                num_blocks,
                &ws.cur,
                &self.output_query,
                &ws.attn_res_scratch,
                &ws.h_norm,
                batch,
                d,
                1,
                norm_vals,
                eps,
                false,
                Some(&self.final_norm),
            )?;
            self.encode_capture_if_requested(enc, visit_idx, &ws.h_norm, batch)?;
        }
        match logit_mode {
            LogitMode::None => {}
            LogitMode::AllRows => {
                let scratch = DualActivationScratch::fresh(
                    &ws.x_half,
                    &ws.x_bf16,
                    &ws.x_i8_codes,
                    &ws.x_i8_scales,
                    self.activation_format,
                );
                self.lm_head.encode_with_scratch(
                    enc,
                    batch,
                    &ws.h_norm,
                    &ws.logits_raw,
                    Some(&scratch),
                )?;
                if let Some(cap) = t.final_logit_softcapping {
                    let v_eff = t.effective_vocab_size();
                    encode_logit_softcap(enc, &ws.logits_raw, &ws.logits_raw, batch * v_eff, cap)?;
                }
            }
            LogitMode::LastRowPerLane | LogitMode::LastKPerLane(_) => {
                let k = match logit_mode {
                    LogitMode::LastKPerLane(k) => k,
                    _ => 1,
                };
                let num_lanes = lanes.len();
                let out_rows = num_lanes * k;
                let scratch = DualActivationScratch::fresh(
                    &ws.x_half,
                    &ws.x_bf16,
                    &ws.x_i8_codes,
                    &ws.x_i8_scales,
                    self.activation_format,
                );
                if num_lanes == 1 {
                    let last_h = ws.h_norm.f32_rows(batch - k, k, d)?;
                    self.lm_head.encode_with_scratch(
                        enc,
                        k,
                        &last_h,
                        &ws.logits_raw,
                        Some(&scratch),
                    )?;
                } else {
                    for (li, lane) in lanes.iter().enumerate() {
                        let src_rows = ws.h_norm.f32_rows(lane.row_offset + lane.rows - k, k, d)?;
                        let dst_rows = ws.ctrl_tmp.f32_rows(li * k, k, d)?;
                        encode_copy_f32(enc, &src_rows, &dst_rows, k * d)?;
                    }
                    let packed_h = ws.ctrl_tmp.f32_rows(0, out_rows, d)?;
                    self.lm_head.encode_with_scratch(
                        enc,
                        out_rows,
                        &packed_h,
                        &ws.logits_raw,
                        Some(&scratch),
                    )?;
                }
                if let Some(cap) = t.final_logit_softcapping {
                    let v_eff = t.effective_vocab_size();
                    encode_logit_softcap(
                        enc,
                        &ws.logits_raw,
                        &ws.logits_raw,
                        out_rows * v_eff,
                        cap,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_attn_res_mix_auto(
        enc: &Encoder<'_>,
        use_bf16_blocks: bool,
        blocks: Option<&Buffer>,
        num_blocks: usize,
        cur: &Buffer,
        queries: &Buffer,
        scratch: &Buffer,
        out: &Buffer,
        rows: usize,
        hidden_size: usize,
        num_queries: usize,
        normalize_values: bool,
        eps: f32,
        q_major: bool,
        fused_rms_gamma: Option<&Buffer>,
    ) -> Result<(), GpuError> {
        if use_bf16_blocks {
            encode_attn_res_mix_bf16_blocks_with_scratch(
                enc,
                blocks,
                num_blocks,
                cur,
                queries,
                scratch,
                out,
                rows,
                hidden_size,
                num_queries,
                normalize_values,
                eps,
                q_major,
                fused_rms_gamma,
            )
        } else {
            encode_attn_res_mix_f32_with_optional_rmsnorm(
                enc,
                blocks,
                num_blocks,
                cur,
                queries,
                scratch,
                out,
                rows,
                hidden_size,
                num_queries,
                normalize_values,
                eps,
                q_major,
                fused_rms_gamma,
            )
        }
    }

    fn encode_visit_paged_attention(
        enc: &Encoder<'_>,
        cfg: RelPosPagedAttentionLaunch<'_>,
        ws: &ForwardWorkspace,
        d_rel: usize,
        rel_proj_t: Option<&Buffer>,
    ) -> Result<(), GpuError> {
        let gqa = cfg.num_q_heads.checked_div(cfg.num_kv_heads).unwrap_or(0);
        let k_end = cfg.start_pos + cfg.num_queries;
        let max_visible = match cfg.window_size {
            Some(w) => k_end.min(w),
            None => k_end,
        };
        if cfg.layout.format == KvFormat::Int8
            && cfg.layout.page_size == 32
            && cfg.head_dim == 128
            && (1..=4).contains(&gqa)
            && d_rel <= MAX_RELPOS_FLASH_DIM
            && cfg.num_queries >= 2
            && (max_visible > 256 || cfg.num_queries < 16)
            && enc.supports_relpos_paged_int8_tensor_gqa_split_hd128()
        {
            return encode_relpos_paged_int8_tensor_gqa_split_t16_opt(
                enc,
                cfg,
                RelPosAttnSplitScratch {
                    partial_v: &ws.attn_split_v,
                    partial_ml: &ws.attn_split_ml,
                    max_slots_per_head: ws.attn_split_max_slots,
                },
                None,
                None,
                rel_proj_t,
            );
        }
        if cfg.layout.format == KvFormat::Bf16
            && ((cfg.window_size.is_none() && max_visible >= 16_384) || cfg.num_queries < 16)
            && cfg.layout.page_size == 32
            && cfg.head_dim == 128
            && (1..=4).contains(&gqa)
            && d_rel <= MAX_RELPOS_FLASH_DIM
            && cfg.num_queries >= 2
            && enc.supports_relpos_paged_attention_tensor_gqa_split_hd128()
        {
            return metal::nn::relpos_prefill::encode_relpos_paged_attention_tensor_gqa_split_t16_opt(
                enc,
                cfg,
                RelPosAttnSplitScratch {
                    partial_v: &ws.attn_split_v,
                    partial_ml: &ws.attn_split_ml,
                    max_slots_per_head: ws.attn_split_max_slots,
                },
                None,
                rel_proj_t,
            );
        }
        if cfg.num_queries >= 16 && cfg.head_dim == 128 && d_rel <= MAX_RELPOS_FLASH_DIM {
            let supports_tensor = match cfg.layout.format {
                KvFormat::Bf16 => enc.supports_relpos_paged_attention_tensor_hd128(),
                KvFormat::Int8 => enc.supports_relpos_paged_attention_tensor_int8_hd128(),
                KvFormat::Fp32 | KvFormat::HqK4V3 => false,
            };
            if supports_tensor {
                encode_relpos_paged_attention_tensor_hd128_fmt_with_scratch(
                    enc,
                    cfg,
                    Some(&ws.x_half),
                )
            } else if cfg.num_queries <= 64
                && (1..=4).contains(&gqa)
                && cfg.layout.format != KvFormat::Fp32
            {
                let single = [RelPosPagedLaneSlice {
                    row_offset: 0,
                    rows: cfg.num_queries,
                    start_pos: cfg.start_pos,
                    window_size: cfg.window_size,
                    page_table: cfg.page_table,
                    max_pages: cfg.max_pages,
                }];
                encode_relpos_paged_attention_mma_gqa_bq8_batched_fmt(enc, cfg, &single)
            } else {
                encode_relpos_paged_attention_mma_hd128_fmt(enc, cfg)
            }
        } else {
            encode_relpos_paged_attention_split_fmt(
                enc,
                cfg,
                RelPosAttnSplitScratch {
                    partial_v: &ws.attn_split_v,
                    partial_ml: &ws.attn_split_ml,
                    max_slots_per_head: ws.attn_split_max_slots,
                },
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_visit<'a>(
        &'a self,
        enc: &mut Encoder<'a>,
        visit_idx: usize,
        phys_layer: usize,
        has_msgs: bool,
        num_blocks: &mut usize,
        lanes: &[LaneExecSpec<'_>],
        batch: usize,
        sconv_stage: Option<&IntraChunkSconvStage<'_>>,
        is_tree_batch: bool,
        prefill_is_final: bool,
    ) -> Result<(), ModelError> {
        let t = &self.config.text;
        let ws = &self.workspace;
        let layer = &self.layers[phys_layer];
        let d = t.hidden_size;
        let bd = batch * d;
        let q_dim = t.q_dim();
        let kv_dim = t.kv_dim();
        let r_dim = t.r_dim();
        let k_sc = t.sconv_kernel_size;
        let dyn_dim = (t.num_key_value_heads * k_sc).max(1);
        let rank = t.loop_config.gate_rank;
        let eps = t.rms_norm_eps;
        let is_local = t.is_local_layer(phys_layer);
        let norm_vals = t.attn_res_normalize_values;
        let fresh_scratch = DualActivationScratch::fresh(
            &ws.x_half,
            &ws.x_bf16,
            &ws.x_i8_codes,
            &ws.x_i8_scales,
            self.activation_format,
        );

        let in0 = ws.attn_in_buf.f32_rows(0, batch, d)?;
        let in1 = ws.attn_in_buf.f32_rows(batch, batch, d)?;
        let in2 = ws.attn_in_buf.f32_rows(2 * batch, batch, d)?;

        // 1. Pre-attention `AttnRes` depth mix (reads `&ws.cur` without modifying it).
        let use_bf16_attn_res = d >= 512 && self.activation_format.uses_bf16_prefill();
        let blocks_opt = (*num_blocks > 0).then_some(&ws.attn_res_blocks);
        let mut local_pre_normed = false;
        let (pre_q, pre_k, pre_v): (&Buffer, &Buffer, &Buffer) = if let Some(aq) = &layer.attn_query
        {
            if is_local {
                let fused_local_gamma = match (&layer.norm, has_msgs) {
                    (GpuLayerNorm::Local(an), false) => {
                        local_pre_normed = true;
                        Some(an)
                    }
                    _ => None,
                };
                let dst0: &Buffer = if local_pre_normed { &ws.norm_q } else { &in0 };
                Self::encode_attn_res_mix_auto(
                    enc,
                    use_bf16_attn_res,
                    blocks_opt,
                    *num_blocks,
                    &ws.cur,
                    aq,
                    &ws.attn_res_scratch,
                    dst0,
                    batch,
                    d,
                    1,
                    norm_vals,
                    eps,
                    false,
                    fused_local_gamma,
                )?;
                (dst0, dst0, dst0)
            } else {
                Self::encode_attn_res_mix_auto(
                    enc,
                    use_bf16_attn_res,
                    blocks_opt,
                    *num_blocks,
                    &ws.cur,
                    aq,
                    &ws.attn_res_scratch,
                    &ws.attn_in_buf,
                    batch,
                    d,
                    3,
                    norm_vals,
                    eps,
                    true,
                    None,
                )?;
                (&in0, &in1, &in2)
            }
        } else {
            (&ws.cur, &ws.cur, &ws.cur)
        };

        // 2 & 3. Fused 3-way Cross-Pass Loop Controllers (`attn`, `k`, `v`) + Pre-Attention RMSNorms.
        let dev = enc.device();
        let split_vec4_ok =
            q_dim.is_multiple_of(4) && r_dim.is_multiple_of(4) && kv_dim.is_multiple_of(4);
        let qkv_padded_rows = q4_tensor_padded_rows(batch);
        let qkv_gate_h_bytes = qkv_padded_rows * d * 2;
        let qkv_small_m_q6 = batch >= 2
            && matches!(
                layer.wq,
                GpuLinear2d::Affine {
                    bits: QuantBits::Q6,
                    out_features,
                    ..
                } if out_features >= 64
            );
        let can_fuse_qkv_f16_norm = (batch > 8 || qkv_small_m_q6)
            && d.is_multiple_of(4)
            && qkv_gate_h_bytes.is_multiple_of(256)
            && fresh_scratch.allow_f16_prefill
            && !layer
                .wq
                .uses_w4a8_tensor(dev, batch, fresh_scratch.allow_w4a8)
            && dev.supports_q6_tensor_matmul()
            && dev.supports_bf16_f16a_tensor_matmul();
        let all_qkv_use_f16 = (batch > 8 || qkv_small_m_q6)
            && can_fuse_qkv_f16_norm
            && split_vec4_ok
            && layer.wqrg_fused.as_ref().is_some_and(|w| {
                matches!(
                    w,
                    GpuLinear2d::Affine {
                        bits: QuantBits::Q6,
                        out_features,
                        ..
                    } if *out_features >= 64
                )
            })
            && matches!(
                layer.wk,
                GpuLinear2d::Affine {
                    bits: QuantBits::Q6,
                    out_features,
                    ..
                } if out_features >= 64
            )
            && matches!(
                layer.wv,
                GpuLinear2d::Affine {
                    bits: QuantBits::Q6,
                    out_features,
                    ..
                } if out_features >= 64
            )
            && layer.wsink.uses_f16_tensor(dev, batch, &fresh_scratch)
            && layer.kv_sconv_dyn_proj.as_ref().is_none_or(|(kp, vp)| {
                kp.uses_f16_tensor(dev, batch, &fresh_scratch)
                    && vp.uses_f16_tensor(dev, batch, &fresh_scratch)
            });

        let mut batched_norm_views: Option<(Buffer, Buffer, Buffer)> = None;
        let mut batched_qkv_half_views: Option<(RawF16Act, RawF16Act, RawF16Act)> = None;
        if has_msgs {
            let ctrls = layer.controllers.as_ref().ok_or_else(|| {
                ModelError::InvalidRollback(format!(
                    "missing controllers on core layer {phys_layer}"
                ))
            })?;
            if let Some(b3) = &ctrls.batched_akv {
                let msg_akv = ws.msg_buf.f32_rows(0, 3 * batch, d)?;
                let ctrl_out = ws.ctrl_out_3.f32_rows(0, 3 * batch, d)?;
                let shared_cur = is_local || layer.attn_query.is_none();
                let pre_akv = ws.attn_in_buf.f32_rows(0, 3 * batch, d)?;
                let cur_src = if shared_cur { pre_q } else { &pre_akv };
                encode_loop_controllers_bf16_batched_with_f16_down(
                    enc,
                    cur_src,
                    &msg_akv,
                    &ws.ctrl_concat,
                    &ws.ctrl_gate,
                    &b3.w_down,
                    &b3.w_forget,
                    &b3.w_gain,
                    &ctrl_out,
                    batch,
                    d,
                    rank,
                    3,
                    shared_cur,
                    eps,
                    fresh_scratch.allow_f16_prefill,
                )?;
                let norm_out_3 = ws.norm_qkv.f32_rows(0, 3 * batch, d)?;
                match &layer.norm {
                    GpuLayerNorm::Local(an) => {
                        if can_fuse_qkv_f16_norm {
                            let h_out_3 = ws.x_half_qkv.byte_slice(0, 3 * qkv_gate_h_bytes)?;
                            metal::nn::moe::encode_rmsnorm_batched_f16_padded(
                                enc,
                                &ctrl_out,
                                an,
                                &h_out_3,
                                (!all_qkv_use_f16).then_some(&norm_out_3),
                                batch,
                                qkv_padded_rows,
                                d,
                                3,
                                true,
                                eps,
                            )?;
                            batched_qkv_half_views = Some((
                                RawF16Act::new(
                                    ws.x_half_qkv.byte_slice(0, qkv_gate_h_bytes)?,
                                    batch,
                                    qkv_padded_rows,
                                    d,
                                )?,
                                RawF16Act::new(
                                    ws.x_half_qkv
                                        .byte_slice(qkv_gate_h_bytes, qkv_gate_h_bytes)?,
                                    batch,
                                    qkv_padded_rows,
                                    d,
                                )?,
                                RawF16Act::new(
                                    ws.x_half_qkv
                                        .byte_slice(2 * qkv_gate_h_bytes, qkv_gate_h_bytes)?,
                                    batch,
                                    qkv_padded_rows,
                                    d,
                                )?,
                            ));
                        } else {
                            encode_rmsnorm_batched(
                                enc,
                                &ctrl_out,
                                an,
                                &norm_out_3,
                                batch,
                                d,
                                3,
                                true,
                                eps,
                            )?;
                        }
                        batched_norm_views = Some((
                            ws.norm_qkv.f32_rows(0, batch, d)?,
                            ws.norm_qkv.f32_rows(batch, batch, d)?,
                            ws.norm_qkv.f32_rows(2 * batch, batch, d)?,
                        ));
                    }
                    GpuLayerNorm::Global {
                        qkv_packed: Some(packed),
                        ..
                    } => {
                        if can_fuse_qkv_f16_norm {
                            let h_out_3 = ws.x_half_qkv.byte_slice(0, 3 * qkv_gate_h_bytes)?;
                            metal::nn::moe::encode_rmsnorm_batched_f16_padded(
                                enc,
                                &ctrl_out,
                                packed,
                                &h_out_3,
                                (!all_qkv_use_f16).then_some(&norm_out_3),
                                batch,
                                qkv_padded_rows,
                                d,
                                3,
                                false,
                                eps,
                            )?;
                            batched_qkv_half_views = Some((
                                RawF16Act::new(
                                    ws.x_half_qkv.byte_slice(0, qkv_gate_h_bytes)?,
                                    batch,
                                    qkv_padded_rows,
                                    d,
                                )?,
                                RawF16Act::new(
                                    ws.x_half_qkv
                                        .byte_slice(qkv_gate_h_bytes, qkv_gate_h_bytes)?,
                                    batch,
                                    qkv_padded_rows,
                                    d,
                                )?,
                                RawF16Act::new(
                                    ws.x_half_qkv
                                        .byte_slice(2 * qkv_gate_h_bytes, qkv_gate_h_bytes)?,
                                    batch,
                                    qkv_padded_rows,
                                    d,
                                )?,
                            ));
                        } else {
                            encode_rmsnorm_batched(
                                enc,
                                &ctrl_out,
                                packed,
                                &norm_out_3,
                                batch,
                                d,
                                3,
                                false,
                                eps,
                            )?;
                        }
                        batched_norm_views = Some((
                            ws.norm_qkv.f32_rows(0, batch, d)?,
                            ws.norm_qkv.f32_rows(batch, batch, d)?,
                            ws.norm_qkv.f32_rows(2 * batch, batch, d)?,
                        ));
                    }
                    GpuLayerNorm::Global { q, k, v, .. } => {
                        let cq = ctrl_out.f32_rows(0, batch, d)?;
                        let ck = ctrl_out.f32_rows(batch, batch, d)?;
                        let cv = ctrl_out.f32_rows(2 * batch, batch, d)?;
                        encode_rmsnorm(enc, &cq, q, &ws.norm_q, d, batch, eps)?;
                        encode_rmsnorm(enc, &ck, k, &ws.norm_k, d, batch, eps)?;
                        encode_rmsnorm(enc, &cv, v, &ws.norm_v, d, batch, eps)?;
                        batched_norm_views =
                            Some((ws.norm_q.clone(), ws.norm_k.clone(), ws.norm_v.clone()));
                    }
                }
            }
        } else if !is_local && layer.attn_query.is_some() {
            if let GpuLayerNorm::Global {
                qkv_packed: Some(packed),
                ..
            } = &layer.norm
            {
                let pre_akv = ws.attn_in_buf.f32_rows(0, 3 * batch, d)?;
                let norm_out_3 = ws.norm_qkv.f32_rows(0, 3 * batch, d)?;
                if can_fuse_qkv_f16_norm {
                    let h_out_3 = ws.x_half_qkv.byte_slice(0, 3 * qkv_gate_h_bytes)?;
                    metal::nn::moe::encode_rmsnorm_batched_f16_padded(
                        enc,
                        &pre_akv,
                        packed,
                        &h_out_3,
                        (!all_qkv_use_f16).then_some(&norm_out_3),
                        batch,
                        qkv_padded_rows,
                        d,
                        3,
                        false,
                        eps,
                    )?;
                    batched_qkv_half_views = Some((
                        RawF16Act::new(
                            ws.x_half_qkv.byte_slice(0, qkv_gate_h_bytes)?,
                            batch,
                            qkv_padded_rows,
                            d,
                        )?,
                        RawF16Act::new(
                            ws.x_half_qkv
                                .byte_slice(qkv_gate_h_bytes, qkv_gate_h_bytes)?,
                            batch,
                            qkv_padded_rows,
                            d,
                        )?,
                        RawF16Act::new(
                            ws.x_half_qkv
                                .byte_slice(2 * qkv_gate_h_bytes, qkv_gate_h_bytes)?,
                            batch,
                            qkv_padded_rows,
                            d,
                        )?,
                    ));
                } else {
                    encode_rmsnorm_batched(
                        enc,
                        &pre_akv,
                        packed,
                        &norm_out_3,
                        batch,
                        d,
                        3,
                        false,
                        eps,
                    )?;
                }
                batched_norm_views = Some((
                    ws.norm_qkv.f32_rows(0, batch, d)?,
                    ws.norm_qkv.f32_rows(batch, batch, d)?,
                    ws.norm_qkv.f32_rows(2 * batch, batch, d)?,
                ));
            }
        }

        let (q_src, k_src, v_src): (&Buffer, &Buffer, &Buffer) =
            if let Some((ref nq, ref nk, ref nv)) = batched_norm_views {
                (nq, nk, nv)
            } else {
                let (q_in, k_in, v_in): (&Buffer, &Buffer, &Buffer) = if has_msgs {
                    let ctrls = layer.controllers.as_ref().ok_or_else(|| {
                        ModelError::InvalidRollback(format!(
                            "missing controllers on core layer {phys_layer}"
                        ))
                    })?;
                    let msg_attn = ws.msg_buf.f32_rows(0, batch, d)?;
                    let msg_k = ws.msg_buf.f32_rows(batch, batch, d)?;
                    let msg_v = ws.msg_buf.f32_rows(2 * batch, batch, d)?;
                    ctrls.attn.encode(
                        enc,
                        pre_q,
                        &msg_attn,
                        &ws.ctrl_concat,
                        &ws.ctrl_gate,
                        &ws.ctrl_forget,
                        &ws.ctrl_gain,
                        &fresh_scratch,
                        &ws.ctrl_tmp,
                        batch,
                        d,
                        rank,
                        eps,
                    )?;
                    ctrls.k.encode(
                        enc,
                        pre_k,
                        &msg_k,
                        &ws.ctrl_concat,
                        &ws.ctrl_gate,
                        &ws.ctrl_forget,
                        &ws.ctrl_gain,
                        &fresh_scratch,
                        &ws.o_proj,
                        batch,
                        d,
                        rank,
                        eps,
                    )?;
                    ctrls.v.encode(
                        enc,
                        pre_v,
                        &msg_v,
                        &ws.ctrl_concat,
                        &ws.ctrl_gate,
                        &ws.ctrl_forget,
                        &ws.ctrl_gain,
                        &fresh_scratch,
                        &ws.mlp_in,
                        batch,
                        d,
                        rank,
                        eps,
                    )?;
                    (&ws.ctrl_tmp, &ws.o_proj, &ws.mlp_in)
                } else {
                    (pre_q, pre_k, pre_v)
                };

                match &layer.norm {
                    GpuLayerNorm::Local(an) => {
                        if !local_pre_normed {
                            encode_rmsnorm(enc, q_in, an, &ws.norm_q, d, batch, eps)?;
                        }
                        if has_msgs {
                            encode_rmsnorm(enc, k_in, an, &ws.norm_k, d, batch, eps)?;
                            encode_rmsnorm(enc, v_in, an, &ws.norm_v, d, batch, eps)?;
                            (&ws.norm_q, &ws.norm_k, &ws.norm_v)
                        } else {
                            (&ws.norm_q, &ws.norm_q, &ws.norm_q)
                        }
                    }
                    GpuLayerNorm::Global { q, k, v, .. } => {
                        encode_rmsnorm(enc, q_in, q, &ws.norm_q, d, batch, eps)?;
                        encode_rmsnorm(enc, k_in, k, &ws.norm_k, d, batch, eps)?;
                        encode_rmsnorm(enc, v_in, v, &ws.norm_v, d, batch, eps)?;
                        (&ws.norm_q, &ws.norm_k, &ws.norm_v)
                    }
                }
            };

        // 4. Q, K, V, R, Sink, Gate (+ optional Global dynamic K/V ShortConv) projections,
        // fusing same-input projections (`[wq; wr; wgate; wk; wv]` or `[wq; wr; wgate]`)
        // at `batch == 1` (zero-copy row views) and `2 <= batch <= 128` (eliminating narrow-N
        // wave quantization on `wr=384`, `wk=1024`, `wv=1024`).
        let share_kv_with_q = std::ptr::eq(k_src, q_src) && std::ptr::eq(v_src, q_src);
        let mut q_view_opt: Option<Buffer> = None;
        let mut r_view_opt: Option<Buffer> = None;
        let mut gate_view_opt: Option<Buffer> = None;
        let mut k_view_opt: Option<Buffer> = None;
        let mut v_view_opt: Option<Buffer> = None;

        let mut shared_q_scratch: Option<DualActivationScratch<'_>> = None;
        let mut dyn_kv_emitted = false;
        let (pre_qh_opt, pre_kh_opt, pre_vh_opt) = match &batched_qkv_half_views {
            Some((qh, kh, vh)) => (Some(qh), Some(kh), Some(vh)),
            None => (None, None, None),
        };

        if let Some(fused5) = layer
            .wqrgkv_fused
            .as_ref()
            .filter(|_| batch == 1 && share_kv_with_q)
        {
            fused5.encode_with_scratch(enc, 1, q_src, &ws.qkv_fused, Some(&fresh_scratch))?;
            layer
                .wsink
                .encode_with_scratch(enc, 1, q_src, &ws.sinks, Some(&fresh_scratch))?;
            let mut off = 0usize;
            q_view_opt = Some(ws.qkv_fused.byte_slice(off, q_dim * 4)?);
            off += q_dim * 4;
            r_view_opt = Some(ws.qkv_fused.byte_slice(off, r_dim * 4)?);
            off += r_dim * 4;
            gate_view_opt = Some(ws.qkv_fused.byte_slice(off, q_dim * 4)?);
            off += q_dim * 4;
            k_view_opt = Some(ws.qkv_fused.byte_slice(off, kv_dim * 4)?);
            off += kv_dim * 4;
            v_view_opt = Some(ws.qkv_fused.byte_slice(off, kv_dim * 4)?);
        } else if let Some(fused3) = layer.wqrg_fused.as_ref().filter(|_| batch == 1) {
            fused3.encode_with_scratch(enc, 1, q_src, &ws.qkv_fused, Some(&fresh_scratch))?;
            layer
                .wsink
                .encode_with_scratch(enc, 1, q_src, &ws.sinks, Some(&fresh_scratch))?;
            layer
                .wk
                .encode_with_scratch(enc, 1, k_src, &ws.k_raw, Some(&fresh_scratch))?;
            layer
                .wv
                .encode_with_scratch(enc, 1, v_src, &ws.v_raw, Some(&fresh_scratch))?;
            let mut off = 0usize;
            q_view_opt = Some(ws.qkv_fused.byte_slice(off, q_dim * 4)?);
            off += q_dim * 4;
            r_view_opt = Some(ws.qkv_fused.byte_slice(off, r_dim * 4)?);
            off += r_dim * 4;
            gate_view_opt = Some(ws.qkv_fused.byte_slice(off, q_dim * 4)?);
        } else if let Some(fused5) = layer
            .wqrgkv_fused
            .as_ref()
            .filter(|_| split_vec4_ok && share_kv_with_q)
        {
            let mut q_scratch = fresh_scratch.clone();
            let outs5 = [
                (&ws.q_proj, q_dim),
                (&ws.r_raw, r_dim),
                (&ws.gate_a, q_dim),
                (&ws.k_raw, kv_dim),
                (&ws.v_raw, kv_dim),
            ];
            if !fused5.try_encode_q6_split5(enc, batch, q_src, &mut q_scratch, &outs5)? {
                if fused5.uses_w4a8_tensor(dev, batch, q_scratch.allow_w4a8) {
                    q_scratch.ensure_i8_act(enc, q_src, batch, d)?;
                } else if fused5.uses_f16_tensor(dev, batch, &q_scratch) {
                    q_scratch.ensure_half_act(enc, q_src, batch, d)?;
                }
                fused5.encode_with_scratch(enc, batch, q_src, &ws.qkv_fused, Some(&q_scratch))?;
                encode_split_rows_5way_f32(enc, &ws.qkv_fused, batch, &outs5)?;
            }
            layer
                .wsink
                .encode_with_scratch(enc, batch, q_src, &ws.sinks, Some(&q_scratch))?;
            shared_q_scratch = Some(q_scratch);
        } else if let Some(fused3) = layer.wqrg_fused.as_ref().filter(|_| split_vec4_ok) {
            let mut q_scratch = fresh_scratch.clone();
            if let Some(qh) = pre_qh_opt {
                q_scratch.x_half_act = Some(qh.clone());
            }
            let outs3 = [(&ws.q_proj, q_dim), (&ws.r_raw, r_dim), (&ws.gate_a, q_dim)];
            if !fused3.try_encode_q6_split5(enc, batch, q_src, &mut q_scratch, &outs3)? {
                if fused3.uses_w4a8_tensor(dev, batch, q_scratch.allow_w4a8) {
                    q_scratch.ensure_i8_act(enc, q_src, batch, d)?;
                } else if fused3.uses_f16_tensor(dev, batch, &q_scratch) {
                    q_scratch.ensure_half_act(enc, q_src, batch, d)?;
                }
                fused3.encode_with_scratch(enc, batch, q_src, &ws.qkv_fused, Some(&q_scratch))?;
                encode_split_rows_5way_f32(enc, &ws.qkv_fused, batch, &outs3)?;
            }
            layer
                .wsink
                .encode_with_scratch(enc, batch, q_src, &ws.sinks, Some(&q_scratch))?;
            if share_kv_with_q {
                shared_q_scratch = Some(q_scratch.clone());
                layer
                    .wk
                    .encode_with_scratch(enc, batch, k_src, &ws.k_raw, Some(&q_scratch))?;
                layer
                    .wv
                    .encode_with_scratch(enc, batch, v_src, &ws.v_raw, Some(&q_scratch))?;
            } else {
                let mut k_scratch = fresh_scratch.clone();
                if let Some(kh) = pre_kh_opt {
                    k_scratch.x_half_act = Some(kh.clone());
                } else {
                    let k_needs_half = layer.wk.uses_f16_tensor(dev, batch, &k_scratch)
                        || layer
                            .kv_sconv_dyn_proj
                            .as_ref()
                            .is_some_and(|(kp, _)| kp.uses_f16_tensor(dev, batch, &k_scratch));
                    if k_needs_half {
                        k_scratch.ensure_half_act(enc, k_src, batch, d)?;
                    }
                }
                layer
                    .wk
                    .encode_with_scratch(enc, batch, k_src, &ws.k_raw, Some(&k_scratch))?;
                if let Some((kp, _)) = &layer.kv_sconv_dyn_proj {
                    kp.encode_with_scratch(enc, batch, k_src, &ws.k_dyn, Some(&k_scratch))?;
                }

                let mut v_scratch = fresh_scratch.clone();
                if let Some(vh) = pre_vh_opt {
                    v_scratch.x_half_act = Some(vh.clone());
                } else {
                    let v_needs_half = layer.wv.uses_f16_tensor(dev, batch, &v_scratch)
                        || layer
                            .kv_sconv_dyn_proj
                            .as_ref()
                            .is_some_and(|(_, vp)| vp.uses_f16_tensor(dev, batch, &v_scratch));
                    if v_needs_half {
                        v_scratch.ensure_half_act(enc, v_src, batch, d)?;
                    }
                }
                layer
                    .wv
                    .encode_with_scratch(enc, batch, v_src, &ws.v_raw, Some(&v_scratch))?;
                if let Some((_, vp)) = &layer.kv_sconv_dyn_proj {
                    vp.encode_with_scratch(enc, batch, v_src, &ws.v_dyn, Some(&v_scratch))?;
                    dyn_kv_emitted = true;
                }
            }
        } else {
            let mut q_scratch = fresh_scratch.clone();
            let q_needs_i8 = layer.wq.uses_w4a8_tensor(dev, batch, q_scratch.allow_w4a8)
                || layer.wr.uses_w4a8_tensor(dev, batch, q_scratch.allow_w4a8)
                || layer
                    .wsink
                    .uses_w4a8_tensor(dev, batch, q_scratch.allow_w4a8)
                || layer
                    .wgate
                    .uses_w4a8_tensor(dev, batch, q_scratch.allow_w4a8)
                || (share_kv_with_q
                    && (layer.wk.uses_w4a8_tensor(dev, batch, q_scratch.allow_w4a8)
                        || layer.wv.uses_w4a8_tensor(dev, batch, q_scratch.allow_w4a8)));
            if q_needs_i8 {
                q_scratch.ensure_i8_act(enc, q_src, batch, d)?;
            }
            let q_needs_half = layer.wq.uses_f16_tensor(dev, batch, &q_scratch)
                || layer.wr.uses_f16_tensor(dev, batch, &q_scratch)
                || layer.wsink.uses_f16_tensor(dev, batch, &q_scratch)
                || layer.wgate.uses_f16_tensor(dev, batch, &q_scratch)
                || (share_kv_with_q
                    && (layer.wk.uses_f16_tensor(dev, batch, &q_scratch)
                        || layer.wv.uses_f16_tensor(dev, batch, &q_scratch)));
            if q_needs_half {
                q_scratch.ensure_half_act(enc, q_src, batch, d)?;
            }
            let q_needs_bf16 = layer.wq.uses_bf16_tensor(dev, batch, &q_scratch)
                || layer.wr.uses_bf16_tensor(dev, batch, &q_scratch)
                || layer.wsink.uses_bf16_tensor(dev, batch, &q_scratch)
                || layer.wgate.uses_bf16_tensor(dev, batch, &q_scratch)
                || (share_kv_with_q
                    && (layer.wk.uses_bf16_tensor(dev, batch, &q_scratch)
                        || layer.wv.uses_bf16_tensor(dev, batch, &q_scratch)));
            if q_needs_bf16 {
                q_scratch.ensure_bf16_act(enc, q_src, batch, d)?;
            }

            layer
                .wq
                .encode_with_scratch(enc, batch, q_src, &ws.q_proj, Some(&q_scratch))?;
            layer
                .wr
                .encode_with_scratch(enc, batch, q_src, &ws.r_raw, Some(&q_scratch))?;
            layer
                .wsink
                .encode_with_scratch(enc, batch, q_src, &ws.sinks, Some(&q_scratch))?;
            layer
                .wgate
                .encode_with_scratch(enc, batch, q_src, &ws.gate_a, Some(&q_scratch))?;

            if share_kv_with_q {
                shared_q_scratch = Some(q_scratch.clone());
                layer
                    .wk
                    .encode_with_scratch(enc, batch, k_src, &ws.k_raw, Some(&q_scratch))?;
                layer
                    .wv
                    .encode_with_scratch(enc, batch, v_src, &ws.v_raw, Some(&q_scratch))?;
            } else {
                let mut k_scratch = fresh_scratch.clone();
                let k_needs_half = layer.wk.uses_f16_tensor(dev, batch, &k_scratch)
                    || layer
                        .kv_sconv_dyn_proj
                        .as_ref()
                        .is_some_and(|(kp, _)| kp.uses_f16_tensor(dev, batch, &k_scratch));
                if k_needs_half {
                    k_scratch.ensure_half_act(enc, k_src, batch, d)?;
                }
                layer
                    .wk
                    .encode_with_scratch(enc, batch, k_src, &ws.k_raw, Some(&k_scratch))?;
                if let Some((kp, _)) = &layer.kv_sconv_dyn_proj {
                    kp.encode_with_scratch(enc, batch, k_src, &ws.k_dyn, Some(&k_scratch))?;
                }

                let mut v_scratch = fresh_scratch.clone();
                let v_needs_half = layer.wv.uses_f16_tensor(dev, batch, &v_scratch)
                    || layer
                        .kv_sconv_dyn_proj
                        .as_ref()
                        .is_some_and(|(_, vp)| vp.uses_f16_tensor(dev, batch, &v_scratch));
                if v_needs_half {
                    v_scratch.ensure_half_act(enc, v_src, batch, d)?;
                }
                layer
                    .wv
                    .encode_with_scratch(enc, batch, v_src, &ws.v_raw, Some(&v_scratch))?;
                if let Some((_, vp)) = &layer.kv_sconv_dyn_proj {
                    vp.encode_with_scratch(enc, batch, v_src, &ws.v_dyn, Some(&v_scratch))?;
                    dyn_kv_emitted = true;
                }
            }
        }

        let q_proj_buf: &Buffer = q_view_opt.as_ref().unwrap_or(&ws.q_proj);
        let r_raw_buf: &Buffer = r_view_opt.as_ref().unwrap_or(&ws.r_raw);
        let gate_a_buf: &Buffer = gate_view_opt.as_ref().unwrap_or(&ws.gate_a);
        let k_raw_buf: &Buffer = k_view_opt.as_ref().unwrap_or(&ws.k_raw);
        let v_raw_buf: &Buffer = v_view_opt.as_ref().unwrap_or(&ws.v_raw);

        let has_dyn_kv = if let Some((kp, vp)) = &layer.kv_sconv_dyn_proj {
            if !dyn_kv_emitted {
                if let Some(mut sc) = shared_q_scratch {
                    if kp.uses_f16_tensor(dev, batch, &sc) || vp.uses_f16_tensor(dev, batch, &sc) {
                        sc.ensure_half_act(enc, k_src, batch, d)?;
                    }
                    kp.encode_with_scratch(enc, batch, k_src, &ws.k_dyn, Some(&sc))?;
                    vp.encode_with_scratch(enc, batch, v_src, &ws.v_dyn, Some(&sc))?;
                } else {
                    kp.encode_with_scratch(enc, batch, k_src, &ws.k_dyn, Some(&fresh_scratch))?;
                    vp.encode_with_scratch(enc, batch, v_src, &ws.v_dyn, Some(&fresh_scratch))?;
                }
            }
            true
        } else {
            false
        };

        // 5. Batched / Tree / Per-lane causal `K`/`V` ShortConv + fused `KV` prep & cache write.
        let can_batch_sconv = lanes.len() <= MAX_BATCHED_STATE_LANES
            && k_sc <= 9
            && lanes.iter().all(|l| l.rows <= MAX_SHORTCONV_BATCHED_ROWS);

        let (pool_buf, pool_layout, attn_layer_ord, lane_win) = match self.visit_tiers[visit_idx] {
            VisitKvTier::Local(ord) => (
                self.local_kv_pool.buffer(),
                self.local_kv_pool.layout(),
                ord,
                Some(self.swa_config.window_size),
            ),
            VisitKvTier::Global(ord) => (
                self.global_kv_pool.buffer(),
                self.global_kv_pool.layout(),
                ord,
                None,
            ),
        };
        let mut paged_lanes = Vec::with_capacity(lanes.len());
        for lane in lanes {
            let (pt_buf, max_pages) = match self.visit_tiers[visit_idx] {
                VisitKvTier::Local(_) => (
                    lane.session.local_kv.page_table_slot(lane.page_table_slot),
                    lane.session.local_kv.max_pages(),
                ),
                VisitKvTier::Global(_) => (
                    lane.session.global_kv.page_table_slot(lane.page_table_slot),
                    lane.session.global_kv.max_pages(),
                ),
            };
            paged_lanes.push(RelPosPagedLaneSlice {
                row_offset: lane.row_offset,
                rows: lane.rows,
                start_pos: lane.start_pos,
                window_size: lane_win,
                page_table: pt_buf,
                max_pages,
            });
        }

        let mut kv_prep_fused = false;
        if is_tree_batch || can_batch_sconv {
            let mut k_slices = Vec::with_capacity(lanes.len());
            let mut v_slices = Vec::with_capacity(lanes.len());
            for lane in lanes {
                let visit_state = &lane.session.visits[visit_idx];
                k_slices.push(ShortConvLaneSlice {
                    row_offset: lane.row_offset,
                    rows: lane.rows,
                    ring_slots: visit_state.k_sconv_meta.ring_slots,
                    step_offset: lane.start_pos,
                    ring: &visit_state.k_sconv_ring,
                });
                v_slices.push(ShortConvLaneSlice {
                    row_offset: lane.row_offset,
                    rows: lane.rows,
                    ring_slots: visit_state.v_sconv_meta.ring_slots,
                    step_offset: lane.start_pos,
                    ring: &visit_state.v_sconv_ring,
                });
            }
            if is_tree_batch {
                kv_prep_fused = sconv_stage.is_none()
                    && try_encode_shortconv_kv_pair_tree_kv_prep_paged_b4(
                        enc,
                        batch,
                        k_sc,
                        false,
                        k_raw_buf,
                        v_raw_buf,
                        &layer.k_sconv_static,
                        &layer.v_sconv_static,
                        has_dyn_kv.then_some((&ws.k_dyn, &ws.v_dyn, t.num_key_value_heads)),
                        pool_buf,
                        pool_layout,
                        attn_layer_ord,
                        t.qk_l2_clip_threshold,
                        eps,
                        &k_slices,
                        &v_slices,
                        &paged_lanes,
                        &ws.tree_sconv_slots,
                        MAX_SHORTCONV_BATCHED_ROWS,
                    )?;
                if !kv_prep_fused {
                    encode_shortconv_kv_pair_tree_batched(
                        enc,
                        batch,
                        kv_dim,
                        k_sc,
                        false,
                        k_raw_buf,
                        v_raw_buf,
                        &layer.k_sconv_static,
                        &layer.v_sconv_static,
                        has_dyn_kv.then_some((&ws.k_dyn, &ws.v_dyn, t.num_key_value_heads)),
                        &ws.k_conv,
                        &ws.v_conv,
                        &k_slices,
                        &v_slices,
                        &ws.tree_sconv_slots,
                        MAX_SHORTCONV_BATCHED_ROWS,
                    )?;
                }
            } else {
                encode_shortconv_kv_pair_batched(
                    enc,
                    batch,
                    kv_dim,
                    k_sc,
                    false,
                    k_raw_buf,
                    v_raw_buf,
                    &layer.k_sconv_static,
                    &layer.v_sconv_static,
                    has_dyn_kv.then_some((&ws.k_dyn, &ws.v_dyn, t.num_key_value_heads)),
                    &ws.k_conv,
                    &ws.v_conv,
                    &k_slices,
                    &v_slices,
                )?;
            }
        } else {
            for lane in lanes {
                let visit_state = &lane.session.visits[visit_idx];
                let start_pos = lane.start_pos;
                let k_raw_l = k_raw_buf.f32_rows(lane.row_offset, lane.rows, kv_dim)?;
                let v_raw_l = v_raw_buf.f32_rows(lane.row_offset, lane.rows, kv_dim)?;
                let k_conv_l = ws.k_conv.f32_rows(lane.row_offset, lane.rows, kv_dim)?;
                let v_conv_l = ws.v_conv.f32_rows(lane.row_offset, lane.rows, kv_dim)?;
                let k_dyn_l = has_dyn_kv
                    .then(|| ws.k_dyn.f32_rows(lane.row_offset, lane.rows, dyn_dim))
                    .transpose()?;
                let v_dyn_l = has_dyn_kv
                    .then(|| ws.v_dyn.f32_rows(lane.row_offset, lane.rows, dyn_dim))
                    .transpose()?;

                encode_shortconv(
                    enc,
                    ShortConvLaunch {
                        tokens: lane.rows,
                        channels: kv_dim,
                        kernel_size: k_sc,
                        ring_slots: visit_state.k_sconv_meta.ring_slots,
                        step_offset: start_pos,
                        plain_scale: false,
                    },
                    &k_raw_l,
                    &visit_state.k_sconv_ring,
                    &layer.k_sconv_static,
                    k_dyn_l.as_ref().map(|b| (b, t.num_key_value_heads)),
                    &k_conv_l,
                )?;
                encode_shortconv(
                    enc,
                    ShortConvLaunch {
                        tokens: lane.rows,
                        channels: kv_dim,
                        kernel_size: k_sc,
                        ring_slots: visit_state.v_sconv_meta.ring_slots,
                        step_offset: start_pos,
                        plain_scale: false,
                    },
                    &v_raw_l,
                    &visit_state.v_sconv_ring,
                    &layer.v_sconv_static,
                    v_dyn_l.as_ref().map(|b| (b, t.num_key_value_heads)),
                    &v_conv_l,
                )?;
            }
        }

        if let Some(stage) = sconv_stage {
            if stage.max_lags > 0 {
                for (ci, &rel_d) in stage.rel_depths.iter().enumerate() {
                    let avail = rel_d.min(stage.max_lags);
                    if avail > 0 {
                        let base_f =
                            ci * stage.ckpt_stride_floats + visit_idx * stage.visit_stride_floats;
                        let k_src = k_raw_buf.f32_rows(rel_d - avail, avail, kv_dim)?;
                        let v_src = v_raw_buf.f32_rows(rel_d - avail, avail, kv_dim)?;
                        let k_dst = stage.buf.f32_rows(base_f, avail * kv_dim, 1)?;
                        let v_dst = stage.buf.f32_rows(
                            base_f + stage.max_lags * kv_dim,
                            avail * kv_dim,
                            1,
                        )?;
                        encode_copy_f32(enc, &k_src, &k_dst, avail * kv_dim)?;
                        encode_copy_f32(enc, &v_src, &v_dst, avail * kv_dim)?;
                    }
                }
            }
        }

        // 5b. Fused `KV` prep (`K` L2 clip + `V` RMSNorm) + direct `KvFormat` write into `KvPagePool`.
        if !kv_prep_fused {
            encode_kv_prep_paged_batched_fmt(
                enc,
                &ws.k_conv,
                &ws.v_conv,
                pool_buf,
                pool_layout,
                attn_layer_ord,
                batch,
                t.qk_l2_clip_threshold,
                eps,
                &paged_lanes,
            )?;
        }

        // 6. Batched / Tree / Per-lane Hybrid O(1) SWA-1024 / Global Paged Attention.
        let gqa_ratio = t
            .num_attention_heads
            .checked_div(t.num_key_value_heads)
            .unwrap_or(0);
        let total_q_blocks8: usize = lanes.iter().map(|l| l.rows.div_ceil(8)).sum();
        let max_lane_visible: usize = lanes
            .iter()
            .map(|l| {
                let k_end = l.start_pos + l.rows;
                if is_local {
                    k_end.min(t.sliding_window_size)
                } else {
                    k_end
                }
            })
            .max()
            .unwrap_or(0);
        let can_batch_attn_base = lanes.len() >= 2
            && lanes.len() <= MAX_BATCHED_STATE_LANES
            && t.head_dim == 128
            && (1..=4).contains(&gqa_ratio);
        let can_use_int8_tensor_gqa_split = pool_layout.format == KvFormat::Int8
            && pool_layout.page_size == 32
            && t.head_dim == 128
            && (1..=4).contains(&gqa_ratio)
            && t.d_rel <= MAX_RELPOS_FLASH_DIM
            && enc.supports_relpos_paged_int8_tensor_gqa_split_hd128();
        let use_batched_int8_tensor_split = can_use_int8_tensor_gqa_split
            && (is_tree_batch || max_lane_visible > 256 || lanes.iter().all(|l| l.rows < 16))
            && lanes.len() <= MAX_BATCHED_STATE_LANES
            && lanes.iter().any(|l| l.rows >= 2)
            && lanes
                .iter()
                .all(|l| (1..=MAX_SHORTCONV_BATCHED_ROWS).contains(&l.rows))
            && (is_tree_batch || lanes.len() >= 2);
        let can_use_bf16_tensor_gqa_split = pool_layout.format == KvFormat::Bf16
            && pool_layout.page_size == 32
            && t.head_dim == 128
            && (1..=4).contains(&gqa_ratio)
            && t.d_rel <= MAX_RELPOS_FLASH_DIM
            && dev
                .max_threads_per_threadgroup(
                    metal::nn::relpos_prefill::ATTN_RELPOS_PAGED_TENSOR_GQA_SPLIT_HD128_KERNEL,
                )
                .is_some();
        let use_batched_bf16_tensor_split = can_use_bf16_tensor_gqa_split
            && (is_tree_batch || max_lane_visible > 256 || lanes.iter().all(|l| l.rows < 16))
            && lanes.len() <= MAX_BATCHED_STATE_LANES
            && lanes.iter().any(|l| l.rows >= 2)
            && lanes
                .iter()
                .all(|l| (1..=MAX_SHORTCONV_BATCHED_ROWS).contains(&l.rows))
            && (is_tree_batch || lanes.len() >= 2);
        let use_batched_mma_bq8 = !is_tree_batch
            && !use_batched_int8_tensor_split
            && !use_batched_bf16_tensor_split
            && can_batch_attn_base
            && pool_layout.format != KvFormat::Fp32
            && t.d_rel <= MAX_RELPOS_FLASH_DIM
            && lanes.iter().all(|l| l.rows >= 3)
            && total_q_blocks8 >= 4
            && max_lane_visible >= 1024;
        let use_batched_split = is_tree_batch
            || use_batched_bf16_tensor_split
            || (can_batch_attn_base
                && !use_batched_mma_bq8
                && !use_batched_int8_tensor_split
                && lanes.iter().all(|l| l.rows < 16));

        let mut attn_out_half_act: Option<RawF16Act> = None;
        let log_scale = (!is_local).then_some((t.log_scaling_n_floor, t.log_scaling_alpha));
        if use_batched_int8_tensor_split || use_batched_mma_bq8 || use_batched_split {
            let base_cfg = RelPosPagedAttentionLaunch {
                num_queries: batch,
                num_q_heads: t.num_attention_heads,
                num_kv_heads: t.num_key_value_heads,
                head_dim: t.head_dim,
                start_pos: 0,
                window_size: lane_win,
                layout: pool_layout,
                attn_layer: attn_layer_ord,
                pool: pool_buf,
                page_table: paged_lanes[0].page_table,
                max_pages: paged_lanes[0].max_pages,
                q: q_proj_buf,
                f32_batch_kv: None,
                qk_clip: Some((t.qk_l2_clip_threshold, Some(&layer.q_l2_clip), false)),
                value_rms_norm_eps: None,
                rel_pos: Some(RelPosBiasLaunch {
                    r_queries: r_raw_buf,
                    rel_proj: &layer.rel_logits_proj,
                    rel_dim: t.d_rel,
                    rel_extent: t.rel_extent,
                    clip_threshold: Some(t.rel_l2_clip_threshold),
                    clip_scale: Some(&layer.rel_l2_clip),
                }),
                sinks: Some(&ws.sinks),
                attn_gate: Some(gate_a_buf),
                log_scale,
                out: &ws.attn_out,
            };
            if use_batched_int8_tensor_split {
                let can_batched_split_f16 = layer.wo.uses_f16_tensor(dev, batch, &fresh_scratch)
                    && dev
                        .max_threads_per_threadgroup(ATTN_RELPOS_INT8_SPLIT_REDUCE_HD128_KERNEL)
                        .is_some();
                if can_batched_split_f16 {
                    let padded_rows = metal::nn::q4_tensor_padded_rows(batch);
                    encode_relpos_paged_int8_tensor_gqa_split_batched_t16_opt(
                        enc,
                        base_cfg,
                        &paged_lanes,
                        RelPosAttnSplitScratch {
                            partial_v: &ws.attn_split_v,
                            partial_ml: &ws.attn_split_ml,
                            max_slots_per_head: ws.attn_split_max_slots,
                        },
                        is_tree_batch.then_some(&ws.tree_attn_meta),
                        Some((&ws.x_half, padded_rows)),
                        layer.rel_logits_proj_t.as_ref(),
                    )?;
                    attn_out_half_act = Some(RawF16Act::new(
                        ws.x_half.clone(),
                        batch,
                        padded_rows,
                        q_dim,
                    )?);
                } else {
                    encode_relpos_paged_int8_tensor_gqa_split_batched_t16_opt(
                        enc,
                        base_cfg,
                        &paged_lanes,
                        RelPosAttnSplitScratch {
                            partial_v: &ws.attn_split_v,
                            partial_ml: &ws.attn_split_ml,
                            max_slots_per_head: ws.attn_split_max_slots,
                        },
                        is_tree_batch.then_some(&ws.tree_attn_meta),
                        None,
                        layer.rel_logits_proj_t.as_ref(),
                    )?;
                }
            } else if use_batched_bf16_tensor_split && lanes.len() == 1 {
                let pl = paged_lanes[0];
                let can_f16 = layer.wo.uses_f16_tensor(dev, batch, &fresh_scratch);
                let padded_rows = metal::nn::q4_tensor_padded_rows(batch);
                let mut single_cfg = base_cfg;
                single_cfg.start_pos = pl.start_pos;
                single_cfg.window_size = pl.window_size;
                single_cfg.page_table = pl.page_table;
                single_cfg.max_pages = pl.max_pages;
                metal::nn::relpos_prefill::encode_relpos_paged_attention_tensor_gqa_split_full_opt(
                    enc,
                    single_cfg,
                    RelPosAttnSplitScratch {
                        partial_v: &ws.attn_split_v,
                        partial_ml: &ws.attn_split_ml,
                        max_slots_per_head: ws.attn_split_max_slots,
                    },
                    is_tree_batch.then_some(&ws.tree_attn_meta),
                    layer.rel_logits_proj_t.as_ref(),
                    can_f16.then_some((&ws.x_half, padded_rows)),
                    None,
                )?;
                if can_f16 {
                    attn_out_half_act = Some(RawF16Act::new(
                        ws.x_half.clone(),
                        batch,
                        padded_rows,
                        q_dim,
                    )?);
                }
            } else if let Some(rpt) = (use_batched_bf16_tensor_split
                && dev
                    .max_threads_per_threadgroup(
                        metal::nn::relpos_prefill::ATTN_RELPOS_PAGED_TREE_BF16_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL,
                    )
                    .is_some())
            .then_some(layer.rel_logits_proj_t.as_ref())
            .flatten()
            {
                let can_f16 = layer.wo.uses_f16_tensor(dev, batch, &fresh_scratch);
                let padded_rows = metal::nn::q4_tensor_padded_rows(batch);
                metal::nn::relpos_prefill::encode_relpos_paged_attention_bf16_tensor_gqa_split_batched_opt(
                    enc,
                    base_cfg,
                    &paged_lanes,
                    RelPosAttnSplitScratch {
                        partial_v: &ws.attn_split_v,
                        partial_ml: &ws.attn_split_ml,
                        max_slots_per_head: ws.attn_split_max_slots,
                    },
                    is_tree_batch.then_some(&ws.tree_attn_meta),
                    can_f16.then_some((&ws.x_half, padded_rows)),
                    rpt,
                )?;
                if can_f16 {
                    attn_out_half_act = Some(RawF16Act::new(
                        ws.x_half.clone(),
                        batch,
                        padded_rows,
                        q_dim,
                    )?);
                }
            } else if use_batched_mma_bq8 {
                encode_relpos_paged_attention_mma_gqa_bq8_batched_fmt(enc, base_cfg, &paged_lanes)?;
            } else {
                encode_relpos_paged_attention_split_batched_fmt_t16_opt(
                    enc,
                    base_cfg,
                    &paged_lanes,
                    RelPosAttnSplitScratch {
                        partial_v: &ws.attn_split_v,
                        partial_ml: &ws.attn_split_ml,
                        max_slots_per_head: ws.attn_split_max_slots,
                    },
                    is_tree_batch.then_some(&ws.tree_attn_meta),
                    layer.rel_logits_proj_t.as_ref(),
                )?;
            }
        } else {
            let prefer_single_int8_tensor_split = lanes.len() == 1
                && batch >= 2
                && (max_lane_visible > 256 || batch < 16)
                && can_use_int8_tensor_gqa_split;
            let prefer_single_bf16_tensor_split = lanes.len() == 1
                && pool_layout.format == KvFormat::Bf16
                && (max_lane_visible > 256 || batch < 16)
                && batch >= 2
                && pool_layout.page_size == 32
                && t.head_dim == 128
                && (1..=4).contains(&gqa_ratio)
                && t.d_rel <= MAX_RELPOS_FLASH_DIM
                && enc.supports_relpos_paged_attention_tensor_gqa_split_hd128();
            let can_direct_f16_int8_split = prefer_single_int8_tensor_split
                && layer.wo.uses_f16_tensor(dev, batch, &fresh_scratch)
                && dev
                    .max_threads_per_threadgroup(ATTN_RELPOS_INT8_SPLIT_REDUCE_HD128_KERNEL)
                    .is_some();
            let can_direct_f16_attn = lanes.len() == 1
                && !prefer_single_int8_tensor_split
                && !prefer_single_bf16_tensor_split
                && batch >= 16
                && t.head_dim == 128
                && t.d_rel <= MAX_RELPOS_FLASH_DIM
                && (2..=4).contains(&gqa_ratio)
                && layer.wo.uses_f16_tensor(dev, batch, &fresh_scratch)
                && match pool_layout.format {
                    KvFormat::Bf16 => enc.supports_relpos_paged_attention_tensor_gqa2_hd128(),
                    KvFormat::Int8 => enc.supports_relpos_paged_attention_tensor_gqa2_int8_hd128(),
                    KvFormat::Fp32 | KvFormat::HqK4V3 => false,
                };
            if prefer_single_bf16_tensor_split {
                let pl = paged_lanes[0];
                let can_f16 = layer.wo.uses_f16_tensor(dev, batch, &fresh_scratch);
                let padded_rows = metal::nn::q4_tensor_padded_rows(batch);
                let launch = RelPosPagedAttentionLaunch {
                    num_queries: batch,
                    num_q_heads: t.num_attention_heads,
                    num_kv_heads: t.num_key_value_heads,
                    head_dim: t.head_dim,
                    start_pos: pl.start_pos,
                    window_size: pl.window_size,
                    layout: pool_layout,
                    attn_layer: attn_layer_ord,
                    pool: pool_buf,
                    page_table: pl.page_table,
                    max_pages: pl.max_pages,
                    q: q_proj_buf,
                    f32_batch_kv: None,
                    qk_clip: Some((t.qk_l2_clip_threshold, Some(&layer.q_l2_clip), false)),
                    value_rms_norm_eps: None,
                    rel_pos: Some(RelPosBiasLaunch {
                        r_queries: r_raw_buf,
                        rel_proj: &layer.rel_logits_proj,
                        rel_dim: t.d_rel,
                        rel_extent: t.rel_extent,
                        clip_threshold: Some(t.rel_l2_clip_threshold),
                        clip_scale: Some(&layer.rel_l2_clip),
                    }),
                    sinks: Some(&ws.sinks),
                    attn_gate: Some(gate_a_buf),
                    log_scale,
                    out: &ws.attn_out,
                };
                let split_scratch = RelPosAttnSplitScratch {
                    partial_v: &ws.attn_split_v,
                    partial_ml: &ws.attn_split_ml,
                    max_slots_per_head: ws.attn_split_max_slots,
                };
                let prequant_k = ws
                    .bf16_prequant_k_i8
                    .as_ref()
                    .zip(ws.bf16_prequant_k_scale.as_ref());
                metal::nn::relpos_prefill::encode_relpos_paged_attention_tensor_gqa_split_full_opt(
                    enc,
                    launch,
                    split_scratch,
                    None,
                    layer.rel_logits_proj_t.as_ref(),
                    can_f16.then_some((&ws.x_half, padded_rows)),
                    prequant_k,
                )?;
                if can_f16 {
                    attn_out_half_act = Some(RawF16Act::new(
                        ws.x_half.clone(),
                        batch,
                        padded_rows,
                        q_dim,
                    )?);
                }
            } else if can_direct_f16_int8_split {
                let pl = paged_lanes[0];
                let padded_rows = metal::nn::q4_tensor_padded_rows(batch);
                let launch = RelPosPagedAttentionLaunch {
                    num_queries: batch,
                    num_q_heads: t.num_attention_heads,
                    num_kv_heads: t.num_key_value_heads,
                    head_dim: t.head_dim,
                    start_pos: pl.start_pos,
                    window_size: pl.window_size,
                    layout: pool_layout,
                    attn_layer: attn_layer_ord,
                    pool: pool_buf,
                    page_table: pl.page_table,
                    max_pages: pl.max_pages,
                    q: q_proj_buf,
                    f32_batch_kv: None,
                    qk_clip: Some((t.qk_l2_clip_threshold, Some(&layer.q_l2_clip), false)),
                    value_rms_norm_eps: None,
                    rel_pos: Some(RelPosBiasLaunch {
                        r_queries: r_raw_buf,
                        rel_proj: &layer.rel_logits_proj,
                        rel_dim: t.d_rel,
                        rel_extent: t.rel_extent,
                        clip_threshold: Some(t.rel_l2_clip_threshold),
                        clip_scale: Some(&layer.rel_l2_clip),
                    }),
                    sinks: Some(&ws.sinks),
                    attn_gate: Some(gate_a_buf),
                    log_scale,
                    out: &ws.attn_out,
                };
                let split_scratch = RelPosAttnSplitScratch {
                    partial_v: &ws.attn_split_v,
                    partial_ml: &ws.attn_split_ml,
                    max_slots_per_head: ws.attn_split_max_slots,
                };
                encode_relpos_paged_int8_tensor_gqa_split_t16_opt(
                    enc,
                    launch,
                    split_scratch,
                    None,
                    Some((&ws.x_half, padded_rows)),
                    layer.rel_logits_proj_t.as_ref(),
                )?;
                attn_out_half_act = Some(RawF16Act::new(
                    ws.x_half.clone(),
                    batch,
                    padded_rows,
                    q_dim,
                )?);
            } else if can_direct_f16_attn {
                let pl = paged_lanes[0];
                let padded_rows = metal::nn::q4_tensor_padded_rows(batch);
                let gqa64_min_batch = if pool_layout.format == KvFormat::Int8 {
                    32
                } else {
                    128
                };
                let use_gqa64 = batch >= gqa64_min_batch
                    && metal::nn::moe::relpos_gqa_tensor_scratch_plan(
                        batch,
                        t.num_attention_heads,
                        t.num_key_value_heads,
                    )
                    .is_some_and(|(_, _, req_bytes)| req_bytes <= ws.ctrl_concat.len())
                    && match pool_layout.format {
                        KvFormat::Bf16 => enc.supports_relpos_paged_attention_tensor_gqa_hd128(),
                        KvFormat::Int8 => {
                            enc.supports_relpos_paged_attention_tensor_gqa_int8_hd128()
                        }
                        KvFormat::Fp32 | KvFormat::HqK4V3 => false,
                    };
                let launch = RelPosPagedAttentionLaunch {
                    num_queries: batch,
                    num_q_heads: t.num_attention_heads,
                    num_kv_heads: t.num_key_value_heads,
                    head_dim: t.head_dim,
                    start_pos: pl.start_pos,
                    window_size: pl.window_size,
                    layout: pool_layout,
                    attn_layer: attn_layer_ord,
                    pool: pool_buf,
                    page_table: pl.page_table,
                    max_pages: pl.max_pages,
                    q: q_proj_buf,
                    f32_batch_kv: None,
                    qk_clip: Some((t.qk_l2_clip_threshold, Some(&layer.q_l2_clip), false)),
                    value_rms_norm_eps: None,
                    rel_pos: Some(RelPosBiasLaunch {
                        r_queries: r_raw_buf,
                        rel_proj: &layer.rel_logits_proj,
                        rel_dim: t.d_rel,
                        rel_extent: t.rel_extent,
                        clip_threshold: Some(t.rel_l2_clip_threshold),
                        clip_scale: Some(&layer.rel_l2_clip),
                    }),
                    sinks: Some(&ws.sinks),
                    attn_gate: Some(gate_a_buf),
                    log_scale,
                    out: &ws.attn_out,
                };
                if use_gqa64 {
                    metal::nn::moe::encode_relpos_paged_attention_tensor_gqa64_hd128_fmt_f16_out(
                        enc,
                        launch,
                        &ws.ctrl_concat,
                        &ws.x_half,
                        padded_rows,
                    )?;
                } else {
                    metal::nn::moe::encode_relpos_paged_attention_tensor_hd128_fmt_f16_out(
                        enc,
                        launch,
                        &ws.x_half,
                        padded_rows,
                    )?;
                }
                attn_out_half_act = Some(RawF16Act::new(
                    ws.x_half.clone(),
                    batch,
                    padded_rows,
                    q_dim,
                )?);
            } else {
                for (li, lane) in lanes.iter().enumerate() {
                    let pl = paged_lanes[li];
                    let q_l = q_proj_buf.f32_rows(lane.row_offset, lane.rows, q_dim)?;
                    let r_l = r_raw_buf.f32_rows(lane.row_offset, lane.rows, r_dim)?;
                    let sinks_l =
                        ws.sinks
                            .f32_rows(lane.row_offset, lane.rows, t.num_attention_heads)?;
                    let gate_l = gate_a_buf.f32_rows(lane.row_offset, lane.rows, q_dim)?;
                    let attn_out_l = ws.attn_out.f32_rows(lane.row_offset, lane.rows, q_dim)?;
                    let f32_kv_l = if t.head_dim != 128 && pool_layout.format == KvFormat::Bf16 {
                        Some((
                            ws.k_conv.f32_rows(lane.row_offset, lane.rows, kv_dim)?,
                            ws.v_conv.f32_rows(lane.row_offset, lane.rows, kv_dim)?,
                        ))
                    } else {
                        None
                    };

                    Self::encode_visit_paged_attention(
                        enc,
                        RelPosPagedAttentionLaunch {
                            num_queries: lane.rows,
                            num_q_heads: t.num_attention_heads,
                            num_kv_heads: t.num_key_value_heads,
                            head_dim: t.head_dim,
                            start_pos: pl.start_pos,
                            window_size: pl.window_size,
                            layout: pool_layout,
                            attn_layer: attn_layer_ord,
                            pool: pool_buf,
                            page_table: pl.page_table,
                            max_pages: pl.max_pages,
                            q: &q_l,
                            f32_batch_kv: f32_kv_l.as_ref().map(|(kb, vb)| (kb, vb, eps)),
                            qk_clip: Some((t.qk_l2_clip_threshold, Some(&layer.q_l2_clip), false)),
                            value_rms_norm_eps: None,
                            rel_pos: Some(RelPosBiasLaunch {
                                r_queries: &r_l,
                                rel_proj: &layer.rel_logits_proj,
                                rel_dim: t.d_rel,
                                rel_extent: t.rel_extent,
                                clip_threshold: Some(t.rel_l2_clip_threshold),
                                clip_scale: Some(&layer.rel_l2_clip),
                            }),
                            sinks: Some(&sinks_l),
                            attn_gate: Some(&gate_l),
                            log_scale,
                            out: &attn_out_l,
                        },
                        ws,
                        t.d_rel,
                        layer.rel_logits_proj_t.as_ref(),
                    )?;
                }
            }
        }

        // 7. Shared O-Projection + fused Post-Attention ShortConv + `AttnRes` block boundary.
        let mut wo_scratch = fresh_scratch.clone();
        wo_scratch.x_half_act = attn_out_half_act;
        layer
            .wo
            .encode_with_scratch(enc, batch, &ws.attn_out, &ws.o_proj, Some(&wo_scratch))?;
        if let Some(stage) = sconv_stage {
            if stage.max_lags > 0 {
                for (ci, &rel_d) in stage.rel_depths.iter().enumerate() {
                    let avail = rel_d.min(stage.max_lags);
                    if avail > 0 {
                        let base_f = ci * stage.ckpt_stride_floats
                            + visit_idx * stage.visit_stride_floats
                            + stage.max_lags * 2 * kv_dim;
                        let o_src = ws.o_proj.f32_rows(rel_d - avail, avail, d)?;
                        let o_dst = stage.buf.f32_rows(base_f, avail * d, 1)?;
                        encode_copy_f32(enc, &o_src, &o_dst, avail * d)?;
                    }
                }
            }
        }
        let is_block_boundary = phys_layer.is_multiple_of(t.n_layers_per_attn_res_block);
        let mid_cur: &Buffer = if is_block_boundary {
            if *num_blocks >= ws.max_blocks {
                return Err(ModelError::InvalidRollback(format!(
                    "AttnRes block count ({}) exceeded workspace capacity ({})",
                    *num_blocks, ws.max_blocks
                )));
            }
            if use_bf16_attn_res {
                let blk_dst = ws
                    .attn_res_blocks
                    .byte_slice((*num_blocks) * bd * 2, bd * 2)?;
                encode_copy_f32_to_bf16_unpadded(enc, &ws.cur, &blk_dst, bd)?;
            } else {
                let blk_dst = ws
                    .attn_res_blocks
                    .f32_rows((*num_blocks) * batch, batch, d)?;
                encode_copy_f32(enc, &ws.cur, &blk_dst, bd)?;
            }
            *num_blocks += 1;
            if is_tree_batch || can_batch_sconv {
                let mut a_slices = Vec::with_capacity(lanes.len());
                for lane in lanes {
                    let visit_state = &lane.session.visits[visit_idx];
                    a_slices.push(ShortConvLaneSlice {
                        row_offset: lane.row_offset,
                        rows: lane.rows,
                        ring_slots: visit_state.attn_sconv_meta.ring_slots,
                        step_offset: lane.start_pos,
                        ring: &visit_state.attn_sconv_ring,
                    });
                }
                if is_tree_batch {
                    encode_shortconv_tree_batched(
                        enc,
                        batch,
                        d,
                        k_sc,
                        false,
                        &ws.o_proj,
                        &layer.attn_sconv,
                        None,
                        None,
                        &ws.a_sconv,
                        &a_slices,
                        &ws.tree_sconv_slots,
                        MAX_SHORTCONV_BATCHED_ROWS,
                    )?;
                } else {
                    encode_shortconv_batched(
                        enc,
                        batch,
                        d,
                        k_sc,
                        false,
                        &ws.o_proj,
                        &layer.attn_sconv,
                        None,
                        None,
                        &ws.a_sconv,
                        &a_slices,
                    )?;
                }
            } else {
                for lane in lanes {
                    let visit_state = &lane.session.visits[visit_idx];
                    let o_l = ws.o_proj.f32_rows(lane.row_offset, lane.rows, d)?;
                    let a_sc_l = ws.a_sconv.f32_rows(lane.row_offset, lane.rows, d)?;
                    encode_shortconv(
                        enc,
                        ShortConvLaunch {
                            tokens: lane.rows,
                            channels: d,
                            kernel_size: k_sc,
                            ring_slots: visit_state.attn_sconv_meta.ring_slots,
                            step_offset: lane.start_pos,
                            plain_scale: false,
                        },
                        &o_l,
                        &visit_state.attn_sconv_ring,
                        &layer.attn_sconv,
                        None,
                        &a_sc_l,
                    )?;
                }
            }
            &ws.a_sconv
        } else {
            if is_tree_batch || can_batch_sconv {
                let mut a_slices = Vec::with_capacity(lanes.len());
                for lane in lanes {
                    let visit_state = &lane.session.visits[visit_idx];
                    a_slices.push(ShortConvLaneSlice {
                        row_offset: lane.row_offset,
                        rows: lane.rows,
                        ring_slots: visit_state.attn_sconv_meta.ring_slots,
                        step_offset: lane.start_pos,
                        ring: &visit_state.attn_sconv_ring,
                    });
                }
                if is_tree_batch {
                    encode_shortconv_tree_batched(
                        enc,
                        batch,
                        d,
                        k_sc,
                        false,
                        &ws.o_proj,
                        &layer.attn_sconv,
                        None,
                        Some(&ws.cur),
                        &ws.residual,
                        &a_slices,
                        &ws.tree_sconv_slots,
                        MAX_SHORTCONV_BATCHED_ROWS,
                    )?;
                } else {
                    encode_shortconv_batched(
                        enc,
                        batch,
                        d,
                        k_sc,
                        false,
                        &ws.o_proj,
                        &layer.attn_sconv,
                        None,
                        Some(&ws.cur),
                        &ws.residual,
                        &a_slices,
                    )?;
                }
            } else {
                for lane in lanes {
                    let visit_state = &lane.session.visits[visit_idx];
                    let o_l = ws.o_proj.f32_rows(lane.row_offset, lane.rows, d)?;
                    let res_l = ws.cur.f32_rows(lane.row_offset, lane.rows, d)?;
                    let out_l = ws.residual.f32_rows(lane.row_offset, lane.rows, d)?;
                    encode_shortconv_residual(
                        enc,
                        ShortConvLaunch {
                            tokens: lane.rows,
                            channels: d,
                            kernel_size: k_sc,
                            ring_slots: visit_state.attn_sconv_meta.ring_slots,
                            step_offset: lane.start_pos,
                            plain_scale: false,
                        },
                        &o_l,
                        &visit_state.attn_sconv_ring,
                        &layer.attn_sconv,
                        None,
                        &res_l,
                        &out_l,
                    )?;
                }
            }
            &ws.residual
        };

        // 8. MoE Sublayer: `AttnRes` mix + optional MLP Controller + RMSNorm + Grouped MoE + fused ShortConv.
        let promoted_pool_idx = match &layer.experts {
            GpuExpertsBackend::Streamed { pool_layer_idx, .. } => self
                .moe_stream
                .as_ref()
                .is_some_and(|c| c.borrow().promoted_resident[*pool_layer_idx])
                .then_some(*pool_layer_idx),
            GpuExpertsBackend::Resident { .. } => None,
        };
        let (is_affine_moe, both_q4_moe, is_streamed_moe) = match &layer.experts {
            GpuExpertsBackend::Resident { w13, w2 } => (
                w13.is_affine() && w2.is_affine(),
                w13.is_q4() && w2.is_q4(),
                false,
            ),
            GpuExpertsBackend::Streamed {
                is_affine, both_q4, ..
            } => (*is_affine, *both_q4, promoted_pool_idx.is_none()),
        };
        let moe_tensor_scratch = ws
            .moe_tensor
            .as_ref()
            .filter(|_| is_affine_moe && self.activation_format.uses_bf16_prefill());
        let default_gemv_max = if moe_tensor_scratch.is_some() {
            if both_q4_moe
                && dev
                    .max_threads_per_threadgroup(MOE_W13_Q4_IDX_TENSOR_SK4_M16_KERNEL)
                    .is_some()
            {
                4
            } else {
                8
            }
        } else {
            MAX_MOE_INDIRECT_GEMV_TOKENS
        };
        #[cfg(test)]
        let default_gemv_max = self.test_gemv_max_tokens.unwrap_or(default_gemv_max);
        let gemv_max_tokens = default_gemv_max.min(ws.moe.max_tokens());
        let allow_w4a8 = self.activation_format.uses_w4a8_prefill();
        let min_w4a8_moe_batch = if d >= 512 { 128 } else { 16 };
        let use_w4a8_moe = allow_w4a8
            && batch >= min_w4a8_moe_batch
            && moe_tensor_scratch.is_some()
            && both_q4_moe
            && d.is_multiple_of(64)
            && t.intermediate_size.is_multiple_of(64);

        let mut mlp_scratch = fresh_scratch.clone();
        let can_fuse_mlp_f16_norm = batch > gemv_max_tokens
            && !use_w4a8_moe
            && d.is_multiple_of(4)
            && qkv_gate_h_bytes.is_multiple_of(256)
            && fresh_scratch.allow_f16_prefill
            && (moe_tensor_scratch.is_some()
                || layer
                    .router_gate
                    .uses_f16_tensor(dev, batch, &fresh_scratch));
        let mlp_only_needs_f16 = !is_streamed_moe
            && can_fuse_mlp_f16_norm
            && moe_tensor_scratch.is_some()
            && layer
                .router_gate
                .uses_f16_tensor(dev, batch, &fresh_scratch);

        let fuse_mlp_rms = !has_msgs && !can_fuse_mlp_f16_norm;
        let mlp_mix_dst: &Buffer = if fuse_mlp_rms {
            &ws.mlp_normed
        } else {
            &ws.mlp_in
        };
        Self::encode_attn_res_mix_auto(
            enc,
            use_bf16_attn_res,
            (*num_blocks > 0).then_some(&ws.attn_res_blocks),
            *num_blocks,
            mid_cur,
            &layer.mlp_query,
            &ws.attn_res_scratch,
            mlp_mix_dst,
            batch,
            d,
            1,
            norm_vals,
            eps,
            false,
            fuse_mlp_rms.then_some(&layer.mlp_norm),
        )?;

        if has_msgs {
            let ctrls = layer.controllers.as_ref().ok_or_else(|| {
                ModelError::InvalidRollback(format!("missing MLP controller on layer {phys_layer}"))
            })?;
            let msg_mlp = ws.msg_buf.f32_rows(3 * batch, batch, d)?;
            ctrls.mlp.encode(
                enc,
                &ws.mlp_in,
                &msg_mlp,
                &ws.ctrl_concat,
                &ws.ctrl_gate,
                &ws.ctrl_forget,
                &ws.ctrl_gain,
                &fresh_scratch,
                &ws.ctrl_tmp,
                batch,
                d,
                rank,
                eps,
            )?;
            if can_fuse_mlp_f16_norm {
                let x_h_slice = mlp_scratch.x_half.byte_slice(0, qkv_gate_h_bytes)?;
                metal::nn::moe::encode_rmsnorm_batched_f16_padded(
                    enc,
                    &ws.ctrl_tmp,
                    &layer.mlp_norm,
                    &x_h_slice,
                    (!mlp_only_needs_f16).then_some(&ws.mlp_normed),
                    batch,
                    qkv_padded_rows,
                    d,
                    1,
                    true,
                    eps,
                )?;
                mlp_scratch.x_half_act =
                    Some(RawF16Act::new(x_h_slice, batch, qkv_padded_rows, d)?);
            } else {
                encode_rmsnorm(
                    enc,
                    &ws.ctrl_tmp,
                    &layer.mlp_norm,
                    &ws.mlp_normed,
                    d,
                    batch,
                    eps,
                )?;
            }
        } else if !fuse_mlp_rms {
            if can_fuse_mlp_f16_norm {
                let x_h_slice = mlp_scratch.x_half.byte_slice(0, qkv_gate_h_bytes)?;
                metal::nn::moe::encode_rmsnorm_batched_f16_padded(
                    enc,
                    &ws.mlp_in,
                    &layer.mlp_norm,
                    &x_h_slice,
                    (!mlp_only_needs_f16).then_some(&ws.mlp_normed),
                    batch,
                    qkv_padded_rows,
                    d,
                    1,
                    true,
                    eps,
                )?;
                mlp_scratch.x_half_act =
                    Some(RawF16Act::new(x_h_slice, batch, qkv_padded_rows, d)?);
            } else {
                encode_rmsnorm(
                    enc,
                    &ws.mlp_in,
                    &layer.mlp_norm,
                    &ws.mlp_normed,
                    d,
                    batch,
                    eps,
                )?;
            }
        }
        if mlp_scratch.x_half_act.is_none()
            && layer.router_gate.uses_f16_tensor(dev, batch, &mlp_scratch)
        {
            mlp_scratch.ensure_half_act(enc, &ws.mlp_normed, batch, d)?;
        }
        layer.router_gate.encode_with_scratch(
            enc,
            batch,
            &ws.mlp_normed,
            &ws.router_logits,
            Some(&mlp_scratch),
        )?;
        let moe_x_half_act = mlp_scratch.x_half_act;
        let use_fused_tensor_route_plan = !is_streamed_moe
            && batch > gemv_max_tokens
            && moe_tensor_scratch.is_some()
            && !use_w4a8_moe
            && batch.saturating_mul(self.router_config.top_k) <= 512;
        if is_streamed_moe || (batch > gemv_max_tokens && !use_fused_tensor_route_plan) {
            encode_moe_route_topk(
                enc,
                &ws.router_logits,
                layer.router_bias.as_ref(),
                &ws.moe.topk_ids,
                &ws.moe.topk_weights,
                batch,
                self.router_config.num_experts,
                self.router_config.top_k,
                MoeScoringKind::Sigmoid,
                self.router_config.route_scale,
                self.router_config.norm_topk_prob,
            )?;
        }

        let can_prefill_fuse_moe_sconv =
            !is_tree_batch && d.is_multiple_of(4) && k_sc == 4 && lanes.iter().all(|l| l.rows > 0);
        let can_stage_from_expert_y = batch > gemv_max_tokens
            && moe_tensor_scratch.is_some()
            && both_q4_moe
            && self.router_config.top_k.is_multiple_of(4);
        let can_fuse_moe_sconv = lanes.len() <= MAX_BATCHED_STATE_LANES
            && (is_tree_batch || can_batch_sconv || can_prefill_fuse_moe_sconv)
            && (sconv_stage.is_none() || can_stage_from_expert_y);
        let mut m_slices = Vec::new();
        if can_fuse_moe_sconv || can_batch_sconv {
            m_slices.reserve(lanes.len());
            for lane in lanes {
                let visit_state = &lane.session.visits[visit_idx];
                m_slices.push(ShortConvLaneSlice {
                    row_offset: lane.row_offset,
                    rows: lane.rows,
                    ring_slots: visit_state.mlp_sconv_meta.ring_slots,
                    step_offset: lane.start_pos,
                    ring: &visit_state.mlp_sconv_ring,
                });
            }
        }
        let epilogue = if can_fuse_moe_sconv {
            MoeCombineEpilogue::FusedShortConv {
                static_weights: &layer.mlp_sconv,
                kernel_size: k_sc,
                plain_scale: false,
                residual: Some(mid_cur),
                out: &ws.cur,
                lanes: &m_slices,
                tree_slots: is_tree_batch
                    .then_some((&ws.tree_sconv_slots, MAX_SHORTCONV_BATCHED_ROWS)),
            }
        } else {
            MoeCombineEpilogue::PlainOut(&ws.moe_out)
        };

        let promoted_stream_ref =
            promoted_pool_idx.and_then(|_| self.moe_stream.as_ref().map(|c| c.borrow()));
        let direct_resident_views = match &layer.experts {
            GpuExpertsBackend::Resident { w13, w2 } => Some((w13.as_w13_view(), w2.as_view())),
            GpuExpertsBackend::Streamed { pool_layer_idx, .. } => {
                promoted_stream_ref.as_ref().and_then(|st| {
                    let lp = st.pool.layer(*pool_layer_idx)?;
                    Some((lp.w13_weights_view(), lp.w2_view()))
                })
            }
        };

        match (&layer.experts, direct_resident_views) {
            (_, Some((w13, w2))) => {
                if batch <= gemv_max_tokens {
                    metal::nn::moe::encode_moe_route_and_indirect_gemv_w13_with_epilogue(
                        enc,
                        &ws.router_logits,
                        layer.router_bias.as_ref(),
                        MoeScoringKind::Sigmoid,
                        self.router_config.route_scale,
                        self.router_config.norm_topk_prob,
                        &ws.mlp_normed,
                        w13,
                        w2,
                        &ws.moe,
                        batch,
                        self.router_config.num_experts,
                        self.router_config.top_k,
                        d,
                        t.intermediate_size,
                        self.moe_activation,
                        epilogue,
                    )?;
                } else if let Some(ts) = moe_tensor_scratch {
                    if use_w4a8_moe {
                        metal::nn::moe::encode_moe_bucketed_gemm_tensor_w4a8_w13_with_epilogue(
                            enc,
                            &ws.mlp_normed,
                            w13,
                            w2,
                            &ws.moe,
                            ts,
                            batch,
                            self.router_config.num_experts,
                            self.router_config.top_k,
                            d,
                            t.intermediate_size,
                            self.moe_activation,
                            epilogue,
                        )?;
                    } else if use_fused_tensor_route_plan {
                        metal::nn::moe::encode_moe_route_and_bucketed_gemm_tensor_w13_with_x_half_act_epilogue(
                            enc,
                            &ws.router_logits,
                            layer.router_bias.as_ref(),
                            MoeScoringKind::Sigmoid,
                            self.router_config.route_scale,
                            self.router_config.norm_topk_prob,
                            &ws.mlp_normed,
                            moe_x_half_act,
                            w13,
                            w2,
                            &ws.moe,
                            ts,
                            batch,
                            self.router_config.num_experts,
                            self.router_config.top_k,
                            d,
                            t.intermediate_size,
                            self.moe_activation,
                            epilogue,
                        )?;
                    } else {
                        metal::nn::moe::encode_moe_bucketed_gemm_tensor_w13_with_x_half_act_epilogue(
                            enc,
                            &ws.mlp_normed,
                            moe_x_half_act,
                            w13,
                            w2,
                            &ws.moe,
                            ts,
                            batch,
                            self.router_config.num_experts,
                            self.router_config.top_k,
                            d,
                            t.intermediate_size,
                            self.moe_activation,
                            epilogue,
                        )?;
                    }
                } else {
                    metal::nn::moe::encode_moe_bucketed_gemm_w13_with_epilogue(
                        enc,
                        &ws.mlp_normed,
                        w13,
                        w2,
                        &ws.moe,
                        batch,
                        self.router_config.num_experts,
                        self.router_config.top_k,
                        d,
                        t.intermediate_size,
                        self.moe_activation,
                        epilogue,
                    )?;
                }

                if can_fuse_moe_sconv {
                    if let Some(stage) = sconv_stage {
                        if stage.max_lags > 0 {
                            for (ci, &rel_d) in stage.rel_depths.iter().enumerate() {
                                let avail = rel_d.min(stage.max_lags);
                                if avail > 0 {
                                    let base_f = ci * stage.ckpt_stride_floats
                                        + visit_idx * stage.visit_stride_floats
                                        + stage.max_lags * (2 * kv_dim + d);
                                    let m_dst = stage.buf.f32_rows(base_f, avail * d, 1)?;
                                    encode_moe_combine_rows(
                                        enc,
                                        &ws.moe,
                                        rel_d - avail,
                                        avail,
                                        d,
                                        self.router_config.top_k,
                                        true,
                                        &m_dst,
                                    )?;
                                }
                            }
                        }
                    }
                    return Ok(());
                }
            }
            (GpuExpertsBackend::Streamed { pool_layer_idx, .. }, None) => {
                let step_phase = if batch <= gemv_max_tokens {
                    StepPhase::DecodeOrVerify
                } else if prefill_is_final {
                    StepPhase::FinalPrefillChunk
                } else {
                    StepPhase::IntermediatePrefillScan
                };
                let handled_fused_sconv = self.encode_streamed_moe_sublayer(
                    enc,
                    *pool_layer_idx,
                    visit_idx,
                    batch,
                    gemv_max_tokens,
                    step_phase,
                    use_w4a8_moe,
                    moe_tensor_scratch,
                    moe_x_half_act,
                    can_fuse_moe_sconv,
                    epilogue,
                    sconv_stage,
                )?;
                if handled_fused_sconv {
                    return Ok(());
                }
            }
            (GpuExpertsBackend::Resident { .. }, None) => {
                unreachable!("resident backend always yields direct views")
            }
        }

        if let Some(stage) = sconv_stage {
            if stage.max_lags > 0 {
                for (ci, &rel_d) in stage.rel_depths.iter().enumerate() {
                    let avail = rel_d.min(stage.max_lags);
                    if avail > 0 {
                        let base_f = ci * stage.ckpt_stride_floats
                            + visit_idx * stage.visit_stride_floats
                            + stage.max_lags * (2 * kv_dim + d);
                        let m_src = ws.moe_out.f32_rows(rel_d - avail, avail, d)?;
                        let m_dst = stage.buf.f32_rows(base_f, avail * d, 1)?;
                        encode_copy_f32(enc, &m_src, &m_dst, avail * d)?;
                    }
                }
            }
        }

        if can_batch_sconv {
            encode_shortconv_batched(
                enc,
                batch,
                d,
                k_sc,
                false,
                &ws.moe_out,
                &layer.mlp_sconv,
                None,
                Some(mid_cur),
                &ws.cur,
                &m_slices,
            )?;
        } else {
            for lane in lanes {
                let visit_state = &lane.session.visits[visit_idx];
                let moe_l = ws.moe_out.f32_rows(lane.row_offset, lane.rows, d)?;
                let res_l = mid_cur.f32_rows(lane.row_offset, lane.rows, d)?;
                let out_l = ws.cur.f32_rows(lane.row_offset, lane.rows, d)?;
                encode_shortconv_residual(
                    enc,
                    ShortConvLaunch {
                        tokens: lane.rows,
                        channels: d,
                        kernel_size: k_sc,
                        ring_slots: visit_state.mlp_sconv_meta.ring_slots,
                        step_offset: lane.start_pos,
                        plain_scale: false,
                    },
                    &moe_l,
                    &visit_state.mlp_sconv_ring,
                    &layer.mlp_sconv,
                    None,
                    &res_l,
                    &out_l,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_streamed_moe_sublayer<'a>(
        &'a self,
        enc: &mut Encoder<'a>,
        pool_layer_idx: usize,
        visit_idx: usize,
        batch: usize,
        gemv_max_tokens: usize,
        step_phase: StepPhase,
        use_w4a8_moe: bool,
        moe_tensor_scratch: Option<&MoeTensorPrefillScratch>,
        x_pre_half_act: Option<RawF16Act>,
        can_fuse_moe_sconv: bool,
        epilogue: MoeCombineEpilogue<'_>,
        sconv_stage: Option<&IntraChunkSconvStage<'_>>,
    ) -> Result<bool, ModelError> {
        let t = &self.config.text;
        let ws = &self.workspace;
        let d = t.hidden_size;
        let kv_dim = t.kv_dim();
        let inter = t.intermediate_size;
        let top_k = self.router_config.top_k;
        let num_experts = self.router_config.num_experts;
        let total_assign = batch.checked_mul(top_k).ok_or(SwaError::SizeOverflow)?;

        let stream_ref = self.moe_stream.as_ref().ok_or_else(|| {
            ModelError::InvalidRollback("missing moe_stream state on streamed MoE layer".into())
        })?;

        // Optional L -> L+1 prefill router lookahead respecting LoopSchedule::physical_layer(visit_idx + 1).
        let lookahead_next = {
            let mut st = stream_ref.borrow_mut();
            if st.poisoned {
                return Err(ModelError::Gpu(GpuError::Encode(
                    "streamed MoE slot pool is poisoned after a failed GPU drain".to_string(),
                )));
            }
            let total_visits = self.schedule.total_virtual_layers().unwrap_or(0);
            let is_prefill_phase = matches!(
                step_phase,
                StepPhase::IntermediatePrefillScan | StepPhase::FinalPrefillChunk
            );
            if is_prefill_phase
                && batch > gemv_max_tokens
                && !st.is_pread
                && st.pending_prefetch.is_none()
                && st.lookahead_enabled
                && visit_idx + 1 < total_visits
            {
                if let Ok(next_phys) = self.schedule.physical_layer(visit_idx + 1) {
                    match &self.layers[next_phys].experts {
                        GpuExpertsBackend::Streamed {
                            pool_layer_idx: next_pool_idx,
                            ..
                        } if *next_pool_idx != pool_layer_idx
                            && !st.promoted_resident[*next_pool_idx]
                            && !st.caches[*next_pool_idx].is_fully_resident()
                            && !st.disk_index[*next_pool_idx].w13_is_split =>
                        {
                            let (la_logits, la_ids, la_weights) = st
                                .stream_ws
                                .ensure_lookahead_scratch(&self.device, num_experts)?;
                            Some((
                                next_phys,
                                *next_pool_idx,
                                la_logits.clone(),
                                la_ids.clone(),
                                la_weights.clone(),
                            ))
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some((next_phys, _, ref la_logits, ref la_ids, ref la_weights)) = lookahead_next {
            self.layers[next_phys].router_gate.encode_with_scratch(
                enc,
                batch,
                &ws.mlp_normed,
                la_logits,
                None,
            )?;
            encode_moe_route_topk(
                enc,
                la_logits,
                self.layers[next_phys].router_bias.as_ref(),
                la_ids,
                la_weights,
                batch,
                num_experts,
                top_k,
                MoeScoringKind::Sigmoid,
                self.router_config.route_scale,
                self.router_config.norm_topk_prob,
            )?;
        }

        // Commit and wait for the router dispatch (and optional lookahead router)
        // so CPU can safely read `ws.moe.topk_ids`.
        let flush_start = std::time::Instant::now();
        enc.flush_and_wait()?;
        let flush_elapsed = flush_start.elapsed().as_secs_f64();

        let mut st = stream_ref.borrow_mut();
        if batch > gemv_max_tokens
            && visit_idx > 0
            && flush_elapsed.is_finite()
            && flush_elapsed > 0.0
        {
            st.gpu_wave_ewma_secs = 0.8 * st.gpu_wave_ewma_secs + 0.2 * flush_elapsed;
        }

        // Drain any pending prefetch before planning waves for this layer.
        st.drain_pending_prefetch()?;

        // Issue async L -> L+1 lookahead DMA while current layer computes.
        if let Some((_, next_pool_idx, _, ref la_ids, _)) = lookahead_next {
            st.lookahead_topk_scratch.clear();
            st.lookahead_topk_scratch.reserve(total_assign);
            let raw_la = &la_ids.as_bytes()[..total_assign * 4];
            for chunk in raw_la.as_chunks::<4>().0 {
                st.lookahead_topk_scratch.push(u32::from_le_bytes(*chunk));
            }
            let done_ep = st.pool.fence().completed_epoch();
            st.caches[next_pool_idx].advance_completed_epoch(done_ep);
            let bytes_per_exp = st.disk_index[next_pool_idx].bytes_per_expert.max(1) as f64;
            const NVME_SHADOW_BW_BYTES_PER_SEC: f64 = 4.0 * 1024.0 * 1024.0 * 1024.0;
            let k_shadow = ((st.gpu_wave_ewma_secs * NVME_SHADOW_BW_BYTES_PER_SEC) / bytes_per_exp)
                .floor() as usize;
            let k_prefetch =
                k_shadow.clamp(1, st.caches[next_pool_idx].slot_count().min(total_assign));
            let claim = {
                let Inkling2MoeStreamState {
                    ref mut caches,
                    ref lookahead_topk_scratch,
                    ..
                } = *st;
                caches[next_pool_idx].claim_lookahead_probation(lookahead_topk_scratch, k_prefetch)
            };
            if !claim.is_empty() {
                let prefetch_res: Result<IoSubmission, ModelError> = (|| {
                    let Inkling2MoeStreamState {
                        ref disk_index,
                        ref pool,
                        ref transport,
                        #[cfg(test)]
                        ref mut fault_countdown,
                        ..
                    } = *st;
                    let layer_idx_meta = &disk_index[next_pool_idx];
                    let next_pool = pool.layer(next_pool_idx).ok_or_else(|| {
                        ModelError::InvalidRollback(format!(
                            "missing MoeLayerSlotPool for lookahead layer {next_pool_idx}"
                        ))
                    })?;
                    let mut ops = Vec::with_capacity(claim.len() * 6);
                    for &(eid, dst_slot) in claim.loads() {
                        let w2_sp = layer_idx_meta.expert_w2(eid as usize)?;
                        push_weight_span_ops(
                            &mut ops,
                            w2_sp,
                            next_pool.w2_slot_target(dst_slot as usize)?,
                        )?;
                        if let ExpertW13Spans::Fused(w13_sp) =
                            layer_idx_meta.expert_w13(eid as usize)?
                        {
                            push_weight_span_ops(
                                &mut ops,
                                w13_sp,
                                next_pool.w13_slot_target(dst_slot as usize)?,
                            )?;
                        }
                    }
                    Ok(submit_checked_io_batch(
                        transport,
                        #[cfg(test)]
                        fault_countdown,
                        &ops,
                        None,
                    )?)
                })();
                match prefetch_res {
                    Ok(submission) => {
                        st.pending_prefetch = Some(Inkling2PendingPrefetch {
                            layer_idx: next_pool_idx,
                            submission,
                            loads: claim.loads,
                        });
                    }
                    Err(err) => {
                        st.caches[next_pool_idx].rollback_unverified_pairs(claim.loads());
                        return Err(err);
                    }
                }
            }
        }

        st.topk_scratch.clear();
        st.topk_scratch.reserve(total_assign);
        let raw_topk = &ws.moe.topk_ids.as_bytes()[..total_assign * 4];
        for chunk in raw_topk.as_chunks::<4>().0 {
            st.topk_scratch.push(u32::from_le_bytes(*chunk));
        }

        let completed_epoch = st.pool.fence().completed_epoch();
        st.caches[pool_layer_idx].advance_completed_epoch(completed_epoch);

        let start_epoch = st.pool.fence_mut().next_epoch();
        let waves = {
            let Inkling2MoeStreamState {
                ref mut caches,
                ref topk_scratch,
                ..
            } = *st;
            caches[pool_layer_idx].plan_step_waves_with_phase(
                topk_scratch,
                batch,
                top_k,
                start_epoch,
                step_phase,
            )?
        };
        for _ in 1..waves.len() {
            let _ = st.pool.fence_mut().next_epoch();
        }

        let slot_count = st
            .pool
            .layer(pool_layer_idx)
            .ok_or_else(|| {
                ModelError::InvalidRollback(format!(
                    "missing MoeLayerSlotPool for layer {pool_layer_idx}"
                ))
            })?
            .slot_count();

        let w13_is_split = st.disk_index[pool_layer_idx].w13_is_split;

        // Fast 100%-hit single-wave path: every active expert in `waves[0]` is
        // already resident; any entries in `waves[0].loads` are strictly unused
        // piggybacked Identity-Slot tail experts overlapped with the GPU wave.
        let is_100pct_hit = waves.len() == 1
            && waves[0].loads.iter().all(|&(load_eid, _)| {
                waves[0]
                    .active_pairs
                    .binary_search_by_key(&load_eid, |&(act_eid, _)| act_eid)
                    .is_err()
            });
        if is_100pct_hit {
            let tail_loads = &waves[0].loads;
            let tail_wait_epoch = if waves[0].requires_fence_before_load {
                waves[0].wait_epoch
            } else {
                0
            };
            let staging_cap = st
                .pool
                .staging()
                .map_or(0, MoeSplitStagingBuffer::capacity_experts);
            let first_split_n = if w13_is_split {
                tail_loads.len().min(staging_cap)
            } else {
                0
            };
            let mut split_geom = (0usize, 0usize, 0usize);
            let mut tail_io_sub: Option<IoSubmission> = None;

            if !tail_loads.is_empty() && !st.is_pread {
                let submit_res = (|| -> Result<IoSubmission, ModelError> {
                    let Inkling2MoeStreamState {
                        ref disk_index,
                        ref pool,
                        ref transport,
                        #[cfg(test)]
                        ref mut fault_countdown,
                        ..
                    } = *st;
                    let layer_idx_meta = &disk_index[pool_layer_idx];
                    let layer_pool = pool.layer(pool_layer_idx).expect("checked above");
                    let staging_opt = pool.staging();
                    let wait = pool.fence().io_wait_fence(tail_wait_epoch);
                    let mut ops = Vec::with_capacity(tail_loads.len() * 9);
                    for (i, &(eid, dst_slot)) in tail_loads.iter().enumerate() {
                        let w2_sp = layer_idx_meta.expert_w2(eid as usize)?;
                        let w2_target = layer_pool.w2_slot_target(dst_slot as usize)?;
                        push_weight_span_ops(&mut ops, w2_sp, w2_target)?;
                        match layer_idx_meta.expert_w13(eid as usize)? {
                            ExpertW13Spans::Fused(w13_sp) => {
                                let w13_target = layer_pool.w13_slot_target(dst_slot as usize)?;
                                push_weight_span_ops(&mut ops, w13_sp, w13_target)?;
                            }
                            ExpertW13Spans::Split {
                                gate,
                                up,
                                half_rows,
                                packed_row_bytes,
                                sb_row_bytes,
                            } => {
                                split_geom = (half_rows, packed_row_bytes, sb_row_bytes);
                                if i < first_split_n {
                                    let staging = staging_opt.ok_or_else(|| {
                                        GpuError::Encode(
                                            "missing MoeSplitStagingBuffer for split MoE checkpoint"
                                                .into(),
                                        )
                                    })?;
                                    let offsets = staging.expert_staging_offsets(
                                        first_split_n,
                                        i,
                                        half_rows,
                                        packed_row_bytes,
                                        sb_row_bytes,
                                    )?;
                                    push_split_staging_ops(
                                        &mut ops,
                                        staging.staging_buffer(),
                                        gate,
                                        up,
                                        offsets,
                                    )?;
                                }
                            }
                        }
                    }
                    Ok(submit_checked_io_batch(
                        transport,
                        #[cfg(test)]
                        fault_countdown,
                        &ops,
                        wait,
                    )?)
                })();
                match submit_res {
                    Ok(sub) => tail_io_sub = Some(sub),
                    Err(err) => {
                        st.caches[pool_layer_idx].rollback_unverified_pairs(tail_loads);
                        return Err(err);
                    }
                }
            }

            let wave0_res: Result<(), ModelError> = (|| {
                let (slot_ids, _wave_assign) =
                    waves[0].remap_topk_ids(&st.topk_scratch, num_experts);
                let mut topk_buf = ws.moe.topk_ids.clone();
                topk_buf.write_u32(&slot_ids)?;

                let layer_pool = st.pool.layer(pool_layer_idx).expect("checked above");
                let w13_view = layer_pool.w13_view();
                let w2_view = layer_pool.w2_view();
                if batch <= gemv_max_tokens {
                    encode_moe_indirect_gemv_with_epilogue(
                        enc,
                        &ws.mlp_normed,
                        w13_view,
                        w2_view,
                        &ws.moe,
                        batch,
                        slot_count,
                        top_k,
                        d,
                        inter,
                        self.moe_activation,
                        epilogue,
                    )?;
                } else if let Some(ts) = moe_tensor_scratch {
                    if use_w4a8_moe {
                        encode_moe_bucketed_gemm_tensor_w4a8_with_epilogue(
                            enc,
                            &ws.mlp_normed,
                            w13_view,
                            w2_view,
                            &ws.moe,
                            ts,
                            batch,
                            slot_count,
                            top_k,
                            d,
                            inter,
                            self.moe_activation,
                            epilogue,
                        )?;
                    } else {
                        encode_moe_bucketed_gemm_tensor_with_options(
                            enc,
                            &ws.mlp_normed,
                            x_pre_half_act,
                            w13_view,
                            w2_view,
                            &ws.moe,
                            ts,
                            batch,
                            slot_count,
                            top_k,
                            d,
                            inter,
                            self.moe_activation,
                            epilogue,
                            MoeTensorDispatchOptions {
                                logical_num_experts: Some(num_experts),
                                allow_only_m16_up_to_63: false,
                                chained_counters: None,
                            },
                        )?;
                    }
                } else {
                    encode_moe_bucketed_gemm_with_epilogue(
                        enc,
                        &ws.mlp_normed,
                        w13_view,
                        w2_view,
                        &ws.moe,
                        batch,
                        slot_count,
                        top_k,
                        d,
                        inter,
                        self.moe_activation,
                        epilogue,
                    )?;
                }

                st.pool.fence().signal_gpu_epoch(enc, waves[0].wave_epoch)?;
                Ok(())
            })();

            if let Err(err) = wave0_res {
                if let Some(sub) = tail_io_sub.take() {
                    if let Err(io_err) = sub.wait_until_completed() {
                        metal::log_warn!(
                            metal::log::LogDomain::Metal,
                            model = crate::MODEL_TYPE,
                            "tail-expert DMA wait failed during wave-0 error cleanup (visit {visit_idx}): {io_err}"
                        );
                    }
                }
                if !tail_loads.is_empty() {
                    st.caches[pool_layer_idx].rollback_unverified_pairs(tail_loads);
                }
                return Err(err);
            }

            if !tail_loads.is_empty() {
                let tail_res: Result<(), ModelError> = if let Some(sub) = tail_io_sub.take() {
                    sub.wait_until_completed()
                        .map_err(ModelError::from)
                        .and_then(|()| {
                            if w13_is_split && first_split_n > 0 {
                                let (half_rows, packed_row_bytes, sb_row_bytes) = split_geom;
                                let first_slots: Vec<u32> = tail_loads[..first_split_n]
                                    .iter()
                                    .map(|&(_, s)| s)
                                    .collect();
                                st.pool
                                    .staging_mut()
                                    .expect("checked above")
                                    .write_dst_slots(&first_slots)?;
                                {
                                    let layer_pool =
                                        st.pool.layer(pool_layer_idx).expect("checked above");
                                    let staging = st.pool.staging().expect("checked above");
                                    staging.encode_interleave_into_pool(
                                        enc,
                                        layer_pool,
                                        first_split_n,
                                        half_rows,
                                        packed_row_bytes,
                                        sb_row_bytes,
                                    )?;
                                }
                                if tail_loads.len() > first_split_n {
                                    for chunk in
                                        tail_loads[first_split_n..].chunks(staging_cap.max(1))
                                    {
                                        enc.flush_and_wait()?;
                                        let Inkling2MoeStreamState {
                                            ref disk_index,
                                            ref pool,
                                            ref transport,
                                            #[cfg(test)]
                                            ref mut fault_countdown,
                                            ..
                                        } = *st;
                                        let layer_idx_meta = &disk_index[pool_layer_idx];
                                        let staging = pool.staging().expect("checked above");
                                        let mut ops = Vec::with_capacity(chunk.len() * 6);
                                        for (ci, &(eid, _)) in chunk.iter().enumerate() {
                                            let ExpertW13Spans::Split { gate, up, .. } =
                                                layer_idx_meta.expert_w13(eid as usize)?
                                            else {
                                                unreachable!("split checkpoint")
                                            };
                                            let offsets = staging.expert_staging_offsets(
                                                chunk.len(),
                                                ci,
                                                half_rows,
                                                packed_row_bytes,
                                                sb_row_bytes,
                                            )?;
                                            push_split_staging_ops(
                                                &mut ops,
                                                staging.staging_buffer(),
                                                gate,
                                                up,
                                                offsets,
                                            )?;
                                        }
                                        submit_checked_io_batch(
                                            transport,
                                            #[cfg(test)]
                                            fault_countdown,
                                            &ops,
                                            None,
                                        )?
                                        .wait_until_completed()?;
                                        let chunk_slots: Vec<u32> =
                                            chunk.iter().map(|&(_, s)| s).collect();
                                        st.pool
                                            .staging_mut()
                                            .expect("checked above")
                                            .write_dst_slots(&chunk_slots)?;
                                        let layer_pool =
                                            st.pool.layer(pool_layer_idx).expect("checked above");
                                        let staging = st.pool.staging().expect("checked above");
                                        staging.encode_interleave_into_pool(
                                            enc,
                                            layer_pool,
                                            chunk.len(),
                                            half_rows,
                                            packed_row_bytes,
                                            sb_row_bytes,
                                        )?;
                                    }
                                }
                            }
                            Ok(())
                        })
                } else {
                    if tail_wait_epoch > 0 && st.pool.fence().completed_epoch() < tail_wait_epoch {
                        enc.flush_and_wait()?;
                    }
                    let mut split_in_flight = false;
                    let mut last_interleave = 0u64;
                    load_wave_misses_into_pool(
                        &self.device,
                        enc,
                        &mut st,
                        pool_layer_idx,
                        tail_loads,
                        0,
                        waves[0].wave_epoch,
                        &mut split_in_flight,
                        &mut last_interleave,
                    )
                };
                if let Err(err) = tail_res {
                    st.caches[pool_layer_idx].rollback_unverified_pairs(tail_loads);
                    return Err(err);
                }
            }

            st.try_promote_layer(&self.device, pool_layer_idx);

            if can_fuse_moe_sconv {
                if let Some(stage) = sconv_stage {
                    if stage.max_lags > 0 {
                        for (ci, &rel_d) in stage.rel_depths.iter().enumerate() {
                            let avail = rel_d.min(stage.max_lags);
                            if avail > 0 {
                                let base_f = ci * stage.ckpt_stride_floats
                                    + visit_idx * stage.visit_stride_floats
                                    + stage.max_lags * (2 * kv_dim + d);
                                let m_dst = stage.buf.f32_rows(base_f, avail * d, 1)?;
                                encode_moe_combine_rows(
                                    enc,
                                    &ws.moe,
                                    rel_d - avail,
                                    avail,
                                    d,
                                    top_k,
                                    true,
                                    &m_dst,
                                )?;
                            }
                        }
                    }
                }
                return Ok(true);
            }
            return Ok(false);
        }

        // Select one consistent execution regime across all waves of this layer-step.
        let regime = if batch <= gemv_max_tokens {
            StreamedMoeRegime::IndirectGemv
        } else if let Some(ts) = moe_tensor_scratch {
            if use_w4a8_moe {
                StreamedMoeRegime::TensorW4A8(ts)
            } else {
                StreamedMoeRegime::TensorF16 {
                    scratch: ts,
                    x_pre_half_act,
                    logical_num_experts: num_experts,
                }
            }
        } else {
            StreamedMoeRegime::BucketedHmma
        };

        let mut expert_y_bf16: Option<bool> = None;
        let mut split_staging_in_flight = false;
        let mut last_interleave_epoch = 0u64;
        let mut start_wave_idx = 0usize;

        // Overlap Wave 0 (resident hits on GPU) with Wave 1 (cold misses from NVMe)
        // whenever Wave 1 writes exclusively into currently unpinned slots.
        let can_overlap_hit_miss = waves.len() >= 2
            && waves[0].loads.is_empty()
            && !waves[1].loads.is_empty()
            && !waves[1].requires_fence_before_load;

        if can_overlap_hit_miss {
            if !st.is_pread {
                let staging_cap = st
                    .pool
                    .staging()
                    .map_or(0, MoeSplitStagingBuffer::capacity_experts);
                let first_split_n = if w13_is_split {
                    waves[1].loads.len().min(staging_cap)
                } else {
                    0
                };
                let mut split_geom = (0usize, 0usize, 0usize);

                let submit_res = (|| -> Result<IoSubmission, ModelError> {
                    let Inkling2MoeStreamState {
                        ref disk_index,
                        ref pool,
                        ref transport,
                        #[cfg(test)]
                        ref mut fault_countdown,
                        ..
                    } = *st;
                    let layer_idx_meta = &disk_index[pool_layer_idx];
                    let layer_pool = pool.layer(pool_layer_idx).expect("checked above");
                    let staging_opt = pool.staging();
                    let mut ops = Vec::with_capacity(waves[1].loads.len() * 9);
                    for (i, &(eid, dst_slot)) in waves[1].loads.iter().enumerate() {
                        let w2_sp = layer_idx_meta.expert_w2(eid as usize)?;
                        let w2_target = layer_pool.w2_slot_target(dst_slot as usize)?;
                        push_weight_span_ops(&mut ops, w2_sp, w2_target)?;

                        match layer_idx_meta.expert_w13(eid as usize)? {
                            ExpertW13Spans::Fused(w13_sp) => {
                                let w13_target = layer_pool.w13_slot_target(dst_slot as usize)?;
                                push_weight_span_ops(&mut ops, w13_sp, w13_target)?;
                            }
                            ExpertW13Spans::Split {
                                gate,
                                up,
                                half_rows,
                                packed_row_bytes,
                                sb_row_bytes,
                            } => {
                                split_geom = (half_rows, packed_row_bytes, sb_row_bytes);
                                if i < first_split_n {
                                    let staging = staging_opt.ok_or_else(|| {
                                        GpuError::Encode(
                                            "missing MoeSplitStagingBuffer for split MoE checkpoint"
                                                .into(),
                                        )
                                    })?;
                                    let offsets = staging.expert_staging_offsets(
                                        first_split_n,
                                        i,
                                        half_rows,
                                        packed_row_bytes,
                                        sb_row_bytes,
                                    )?;
                                    push_split_staging_ops(
                                        &mut ops,
                                        staging.staging_buffer(),
                                        gate,
                                        up,
                                        offsets,
                                    )?;
                                }
                            }
                        }
                    }
                    Ok(submit_checked_io_batch(
                        transport,
                        #[cfg(test)]
                        fault_countdown,
                        &ops,
                        None,
                    )?)
                })();
                let io_sub = match submit_res {
                    Ok(sub) => sub,
                    Err(err) => {
                        st.reset_layer_cache_on_io_error(pool_layer_idx);
                        return Err(err);
                    }
                };

                // Encode and commit Wave 0 immediately while NVMe DMA runs concurrently.
                // Capture Wave-0 encoding errors so `io_sub` is always awaited and
                // unverified Wave-1 slots are rolled back before returning `Err`.
                let wave0_res: Result<bool, ModelError> = (|| {
                    let (w0_slots, w0_assign) =
                        waves[0].remap_topk_ids(&st.topk_scratch, num_experts);
                    st.stream_ws.write_wave_topk_ids(0, &w0_slots)?;
                    let ey0 = {
                        let layer_pool = st.pool.layer(pool_layer_idx).expect("checked above");
                        encode_single_moe_wave(
                            enc,
                            &regime,
                            st.stream_ws.wave_topk_buffer(0),
                            &ws.mlp_normed,
                            layer_pool.w13_view(),
                            layer_pool.w2_view(),
                            &ws.moe,
                            batch,
                            slot_count,
                            top_k,
                            w0_assign,
                            d,
                            inter,
                            self.moe_activation,
                        )?
                    };
                    if w0_assign > 0 {
                        st.stream_ws.encode_scatter_wave_y(
                            enc,
                            st.stream_ws.wave_topk_buffer(0),
                            &ws.moe.assign_to_grouped,
                            &ws.moe.expert_y,
                            total_assign,
                            d,
                            ey0,
                        )?;
                    }
                    st.pool.fence().signal_gpu_epoch(enc, waves[0].wave_epoch)?;
                    Ok(ey0)
                })();
                match wave0_res {
                    Ok(ey0) => expert_y_bf16 = Some(ey0),
                    Err(err) => {
                        let _ = io_sub.wait_until_completed();
                        st.reset_layer_cache_on_io_error(pool_layer_idx);
                        return Err(err);
                    }
                }

                // Strictly verify MTLIOStatus::Complete before encoding Wave 1.
                if let Err(io_err) = io_sub.wait_until_completed() {
                    st.reset_layer_cache_on_io_error(pool_layer_idx);
                    return Err(io_err.into());
                }

                if w13_is_split && first_split_n > 0 {
                    let (half_rows, packed_row_bytes, sb_row_bytes) = split_geom;
                    let first_slots: Vec<u32> = waves[1].loads[..first_split_n]
                        .iter()
                        .map(|&(_, s)| s)
                        .collect();
                    st.pool
                        .staging_mut()
                        .expect("checked above")
                        .write_dst_slots(&first_slots)?;
                    {
                        let layer_pool = st.pool.layer(pool_layer_idx).expect("checked above");
                        let staging = st.pool.staging().expect("checked above");
                        staging.encode_interleave_into_pool(
                            enc,
                            layer_pool,
                            first_split_n,
                            half_rows,
                            packed_row_bytes,
                            sb_row_bytes,
                        )?;
                    }
                    split_staging_in_flight = true;
                    last_interleave_epoch = waves[1].wave_epoch;

                    if waves[1].loads.len() > first_split_n {
                        for chunk in waves[1].loads[first_split_n..].chunks(staging_cap.max(1)) {
                            flush_and_wait_encoder(&self.device, enc)?;
                            let load_chunk_res = (|| -> Result<(), ModelError> {
                                let Inkling2MoeStreamState {
                                    ref disk_index,
                                    ref pool,
                                    ref transport,
                                    #[cfg(test)]
                                    ref mut fault_countdown,
                                    ..
                                } = *st;
                                let layer_idx_meta = &disk_index[pool_layer_idx];
                                let staging = pool.staging().expect("checked above");
                                let mut ops = Vec::with_capacity(chunk.len() * 6);
                                for (ci, &(eid, _)) in chunk.iter().enumerate() {
                                    let ExpertW13Spans::Split { gate, up, .. } =
                                        layer_idx_meta.expert_w13(eid as usize)?
                                    else {
                                        unreachable!("split checkpoint")
                                    };
                                    let offsets = staging.expert_staging_offsets(
                                        chunk.len(),
                                        ci,
                                        half_rows,
                                        packed_row_bytes,
                                        sb_row_bytes,
                                    )?;
                                    push_split_staging_ops(
                                        &mut ops,
                                        staging.staging_buffer(),
                                        gate,
                                        up,
                                        offsets,
                                    )?;
                                }
                                let sub = submit_checked_io_batch(
                                    transport,
                                    #[cfg(test)]
                                    fault_countdown,
                                    &ops,
                                    None,
                                )?;
                                sub.wait_until_completed()?;
                                Ok(())
                            })();
                            if let Err(err) = load_chunk_res {
                                st.reset_layer_cache_on_io_error(pool_layer_idx);
                                return Err(err);
                            }
                            let chunk_slots: Vec<u32> = chunk.iter().map(|&(_, s)| s).collect();
                            st.pool
                                .staging_mut()
                                .expect("checked above")
                                .write_dst_slots(&chunk_slots)?;
                            let layer_pool = st.pool.layer(pool_layer_idx).expect("checked above");
                            let staging = st.pool.staging().expect("checked above");
                            staging.encode_interleave_into_pool(
                                enc,
                                layer_pool,
                                chunk.len(),
                                half_rows,
                                packed_row_bytes,
                                sb_row_bytes,
                            )?;
                            split_staging_in_flight = true;
                            last_interleave_epoch = waves[1].wave_epoch;
                        }
                    }
                }
            } else {
                // `PreadTransport`: commit Wave 0 on GPU first so GPU compute runs concurrently
                // while CPU performs `F_NOCACHE` `pread` (+ 1-expert host interleave if split).
                let (w0_slots, w0_assign) = waves[0].remap_topk_ids(&st.topk_scratch, num_experts);
                st.stream_ws.write_wave_topk_ids(0, &w0_slots)?;
                let ey0 = {
                    let layer_pool = st.pool.layer(pool_layer_idx).expect("checked above");
                    encode_single_moe_wave(
                        enc,
                        &regime,
                        st.stream_ws.wave_topk_buffer(0),
                        &ws.mlp_normed,
                        layer_pool.w13_view(),
                        layer_pool.w2_view(),
                        &ws.moe,
                        batch,
                        slot_count,
                        top_k,
                        w0_assign,
                        d,
                        inter,
                        self.moe_activation,
                    )?
                };
                expert_y_bf16 = Some(ey0);
                if w0_assign > 0 {
                    st.stream_ws.encode_scatter_wave_y(
                        enc,
                        st.stream_ws.wave_topk_buffer(0),
                        &ws.moe.assign_to_grouped,
                        &ws.moe.expert_y,
                        total_assign,
                        d,
                        ey0,
                    )?;
                }
                st.pool.fence().signal_gpu_epoch(enc, waves[0].wave_epoch)?;

                if let Err(err) = load_wave_misses_into_pool(
                    &self.device,
                    enc,
                    &mut st,
                    pool_layer_idx,
                    &waves[1].loads,
                    0,
                    waves[1].wave_epoch,
                    &mut split_staging_in_flight,
                    &mut last_interleave_epoch,
                ) {
                    st.reset_layer_cache_on_io_error(pool_layer_idx);
                    return Err(err);
                }
            }

            // Dispatch Wave 1 using double-buffered `wave_topk_ids[1]`.
            let (w1_slots, w1_assign) = waves[1].remap_topk_ids(&st.topk_scratch, num_experts);
            st.stream_ws.write_wave_topk_ids(1, &w1_slots)?;
            let ey1 = {
                let layer_pool = st.pool.layer(pool_layer_idx).expect("checked above");
                encode_single_moe_wave(
                    enc,
                    &regime,
                    st.stream_ws.wave_topk_buffer(1),
                    &ws.mlp_normed,
                    layer_pool.w13_view(),
                    layer_pool.w2_view(),
                    &ws.moe,
                    batch,
                    slot_count,
                    top_k,
                    w1_assign,
                    d,
                    inter,
                    self.moe_activation,
                )?
            };
            if let Some(prev) = expert_y_bf16 {
                debug_assert_eq!(prev, ey1);
            }
            expert_y_bf16 = Some(ey1);
            if w1_assign > 0 {
                st.stream_ws.encode_scatter_wave_y(
                    enc,
                    st.stream_ws.wave_topk_buffer(1),
                    &ws.moe.assign_to_grouped,
                    &ws.moe.expert_y,
                    total_assign,
                    d,
                    ey1,
                )?;
            }
            st.pool.fence().signal_gpu_epoch(enc, waves[1].wave_epoch)?;
            start_wave_idx = 2;
        }

        // General wave loop (0-hit cold steps, Wave 2+, `slot_count == top_k`, looped re-entry).
        for (wave_idx, wave) in waves.iter().enumerate().skip(start_wave_idx) {
            let mut required_gpu_epoch = 0u64;
            if wave.requires_fence_before_load {
                required_gpu_epoch = required_gpu_epoch.max(wave.wait_epoch);
            }
            if wave_idx >= 2 {
                required_gpu_epoch = required_gpu_epoch.max(waves[wave_idx - 2].wave_epoch);
            }
            if !wave.loads.is_empty() && w13_is_split && !st.is_pread && split_staging_in_flight {
                required_gpu_epoch = required_gpu_epoch.max(last_interleave_epoch);
            }
            if required_gpu_epoch > 0 && st.pool.fence().completed_epoch() < required_gpu_epoch {
                if st.is_pread || split_staging_in_flight || wave_idx >= 2 {
                    enc.flush_and_wait()?;
                    let done = st.pool.fence().completed_epoch().max(required_gpu_epoch);
                    st.caches[pool_layer_idx].advance_completed_epoch(done);
                    split_staging_in_flight = false;
                } else {
                    // Non-pread hardware-fenced pipelining: commit GPU commands so
                    // `MetalIoTransport::submit_batch` can wait on `IoWaitFence` directly.
                    enc.flush_command_buffer()?;
                }
            }

            if !wave.loads.is_empty() {
                let wait_ep = if wave.requires_fence_before_load {
                    wave.wait_epoch
                } else {
                    0
                };
                if let Err(err) = load_wave_misses_into_pool(
                    &self.device,
                    enc,
                    &mut st,
                    pool_layer_idx,
                    &wave.loads,
                    wait_ep,
                    wave.wave_epoch,
                    &mut split_staging_in_flight,
                    &mut last_interleave_epoch,
                ) {
                    st.reset_layer_cache_on_io_error(pool_layer_idx);
                    return Err(err);
                }
            }

            let (w_slots, w_assign) = wave.remap_topk_ids(&st.topk_scratch, num_experts);
            st.stream_ws.write_wave_topk_ids(wave_idx, &w_slots)?;
            let ey = {
                let layer_pool = st.pool.layer(pool_layer_idx).expect("checked above");
                encode_single_moe_wave(
                    enc,
                    &regime,
                    st.stream_ws.wave_topk_buffer(wave_idx),
                    &ws.mlp_normed,
                    layer_pool.w13_view(),
                    layer_pool.w2_view(),
                    &ws.moe,
                    batch,
                    slot_count,
                    top_k,
                    w_assign,
                    d,
                    inter,
                    self.moe_activation,
                )?
            };
            if let Some(prev) = expert_y_bf16 {
                debug_assert_eq!(prev, ey);
            }
            expert_y_bf16 = Some(ey);
            if w_assign > 0 {
                st.stream_ws.encode_scatter_wave_y(
                    enc,
                    st.stream_ws.wave_topk_buffer(wave_idx),
                    &ws.moe.assign_to_grouped,
                    &ws.moe.expert_y,
                    total_assign,
                    d,
                    ey,
                )?;
            }
            st.pool.fence().signal_gpu_epoch(enc, wave.wave_epoch)?;
        }

        let ey_bf16 = expert_y_bf16.unwrap_or(false);
        encode_moe_combine_canonical(
            enc,
            &st.stream_ws.wave_expert_y,
            &st.stream_ws.identity_assign_to_grouped,
            batch,
            d,
            top_k,
            ey_bf16,
            epilogue,
        )?;
        st.try_promote_layer(&self.device, pool_layer_idx);

        if can_fuse_moe_sconv {
            if let Some(stage) = sconv_stage {
                if stage.max_lags > 0 {
                    for (ci, &rel_d) in stage.rel_depths.iter().enumerate() {
                        let avail = rel_d.min(stage.max_lags);
                        if avail > 0 {
                            let base_f = ci * stage.ckpt_stride_floats
                                + visit_idx * stage.visit_stride_floats
                                + stage.max_lags * (2 * kv_dim + d);
                            let m_dst = stage.buf.f32_rows(base_f, avail * d, 1)?;
                            encode_moe_combine_rows_canonical(
                                enc,
                                &st.stream_ws.wave_expert_y,
                                &st.stream_ws.identity_assign_to_grouped,
                                rel_d - avail,
                                avail,
                                d,
                                top_k,
                                ey_bf16,
                                &m_dst,
                            )?;
                        }
                    }
                }
            }
            return Ok(true);
        }
        Ok(false)
    }
}

enum StreamedMoeRegime<'a> {
    IndirectGemv,
    TensorW4A8(&'a MoeTensorPrefillScratch),
    TensorF16 {
        scratch: &'a MoeTensorPrefillScratch,
        x_pre_half_act: Option<RawF16Act>,
        logical_num_experts: usize,
    },
    BucketedHmma,
}

#[allow(clippy::too_many_arguments)]
fn encode_single_moe_wave(
    enc: &Encoder<'_>,
    regime: &StreamedMoeRegime<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w13: MoeExpertWeights<'_>,
    w2: MoeExpertWeights<'_>,
    ws: &MoeGroupedWorkspace,
    batch: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<bool, GpuError> {
    match regime {
        StreamedMoeRegime::IndirectGemv => encode_moe_indirect_gemv_wave(
            enc,
            topk_ids_buf,
            x,
            w13,
            w2,
            ws,
            batch,
            slot_count,
            top_k,
            wave_assign,
            hidden_size,
            intermediate_size,
            activation,
        ),
        StreamedMoeRegime::TensorW4A8(ts) => encode_moe_bucketed_gemm_tensor_w4a8_wave(
            enc,
            topk_ids_buf,
            x,
            w13,
            w2,
            ws,
            ts,
            batch,
            slot_count,
            top_k,
            wave_assign,
            hidden_size,
            intermediate_size,
            activation,
        ),
        StreamedMoeRegime::TensorF16 {
            scratch,
            x_pre_half_act,
            logical_num_experts,
        } => encode_moe_bucketed_gemm_tensor_wave_with_options(
            enc,
            topk_ids_buf,
            x,
            x_pre_half_act.clone(),
            w13,
            w2,
            ws,
            scratch,
            batch,
            slot_count,
            top_k,
            wave_assign,
            hidden_size,
            intermediate_size,
            activation,
            MoeTensorDispatchOptions {
                logical_num_experts: Some(*logical_num_experts),
                allow_only_m16_up_to_63: false,
                chained_counters: None,
            },
        ),
        StreamedMoeRegime::BucketedHmma => encode_moe_bucketed_gemm_wave(
            enc,
            topk_ids_buf,
            x,
            w13,
            w2,
            ws,
            batch,
            slot_count,
            top_k,
            wave_assign,
            hidden_size,
            intermediate_size,
            activation,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn load_wave_misses_into_pool<'a>(
    device: &'a Device,
    enc: &mut Encoder<'a>,
    st: &mut Inkling2MoeStreamState,
    pool_layer_idx: usize,
    loads: &[(u32, u32)],
    wait_epoch: u64,
    wave_epoch: u64,
    split_staging_in_flight: &mut bool,
    last_interleave_epoch: &mut u64,
) -> Result<(), ModelError> {
    if loads.is_empty() {
        return Ok(());
    }
    let w13_is_split = st.disk_index[pool_layer_idx].w13_is_split;

    if !w13_is_split {
        let sub = {
            let Inkling2MoeStreamState {
                ref disk_index,
                ref pool,
                ref transport,
                #[cfg(test)]
                ref mut fault_countdown,
                ..
            } = *st;
            let layer_idx_meta = &disk_index[pool_layer_idx];
            let layer_pool = pool.layer(pool_layer_idx).ok_or_else(|| {
                ModelError::InvalidRollback(format!("missing layer pool {pool_layer_idx}"))
            })?;
            let wait = pool.fence().io_wait_fence(wait_epoch);
            let mut ops = Vec::with_capacity(loads.len() * 6);
            for &(eid, dst_slot) in loads {
                let ExpertW13Spans::Fused(w13_sp) = layer_idx_meta.expert_w13(eid as usize)? else {
                    unreachable!("non-split checkpoint")
                };
                let w2_sp = layer_idx_meta.expert_w2(eid as usize)?;
                push_weight_span_ops(
                    &mut ops,
                    w13_sp,
                    layer_pool.w13_slot_target(dst_slot as usize)?,
                )?;
                push_weight_span_ops(
                    &mut ops,
                    w2_sp,
                    layer_pool.w2_slot_target(dst_slot as usize)?,
                )?;
            }
            submit_checked_io_batch(
                transport,
                #[cfg(test)]
                fault_countdown,
                &ops,
                wait,
            )?
        };
        sub.wait_until_completed()?;
        return Ok(());
    }

    if st.is_pread {
        // 1. Load all `w2` slices directly into `layer_pool.w2`.
        let w2_sub = {
            let Inkling2MoeStreamState {
                ref disk_index,
                ref pool,
                ref transport,
                #[cfg(test)]
                ref mut fault_countdown,
                ..
            } = *st;
            let layer_idx_meta = &disk_index[pool_layer_idx];
            let layer_pool = pool.layer(pool_layer_idx).ok_or_else(|| {
                ModelError::InvalidRollback(format!("missing layer pool {pool_layer_idx}"))
            })?;
            let wait = pool.fence().io_wait_fence(wait_epoch);
            let mut ops = Vec::with_capacity(loads.len() * 3);
            for &(eid, dst_slot) in loads {
                let w2_sp = layer_idx_meta.expert_w2(eid as usize)?;
                push_weight_span_ops(
                    &mut ops,
                    w2_sp,
                    layer_pool.w2_slot_target(dst_slot as usize)?,
                )?;
            }
            submit_checked_io_batch(
                transport,
                #[cfg(test)]
                fault_countdown,
                &ops,
                wait,
            )?
        };
        w2_sub.wait_until_completed()?;

        // 2. Interleave split `gate`/`up` one expert at a time using `pread_interleave_scratch`.
        for &(eid, dst_slot) in loads {
            let (offsets, half_rows, packed_row_bytes, sb_row_bytes) = {
                let Inkling2MoeStreamState {
                    ref disk_index,
                    ref pool,
                    ref transport,
                    #[cfg(test)]
                    ref mut fault_countdown,
                    ..
                } = *st;
                let layer_idx_meta = &disk_index[pool_layer_idx];
                let ExpertW13Spans::Split {
                    gate,
                    up,
                    half_rows,
                    packed_row_bytes,
                    sb_row_bytes,
                } = layer_idx_meta.expert_w13(eid as usize)?
                else {
                    unreachable!("split checkpoint")
                };
                let staging = pool.staging().ok_or_else(|| {
                    GpuError::Encode("missing MoeSplitStagingBuffer for Pread split MoE".into())
                })?;
                let offsets = staging.expert_staging_offsets(
                    1,
                    0,
                    half_rows,
                    packed_row_bytes,
                    sb_row_bytes,
                )?;
                let mut ops = Vec::with_capacity(6);
                push_split_staging_ops(&mut ops, staging.staging_buffer(), gate, up, offsets)?;
                let sub = submit_checked_io_batch(
                    transport,
                    #[cfg(test)]
                    fault_countdown,
                    &ops,
                    None,
                )?;
                sub.wait_until_completed()?;
                (offsets, half_rows, packed_row_bytes, sb_row_bytes)
            };

            let Inkling2MoeStreamState {
                ref pool,
                ref mut pread_interleave_scratch,
                ..
            } = *st;
            let staging_bytes = pool
                .staging()
                .expect("checked above")
                .staging_buffer()
                .as_bytes();
            let layer_pool = pool.layer(pool_layer_idx).expect("checked above");
            let w13_target = layer_pool.w13_slot_target(dst_slot as usize)?;
            match (offsets, w13_target) {
                (
                    MoeSplitExpertOffsets::Affine {
                        gate_packed_offset,
                        up_packed_offset,
                        packed_bytes,
                        gate_scales_offset,
                        up_scales_offset,
                        gate_biases_offset,
                        up_biases_offset,
                        sb_bytes,
                    },
                    MoeSlotWriteTarget::Affine {
                        packed: dst_p,
                        packed_offset,
                        scales: dst_s,
                        scales_offset,
                        biases: dst_b,
                        biases_offset,
                        ..
                    },
                ) => {
                    interleave_single_expert_rows(
                        &staging_bytes[gate_packed_offset..gate_packed_offset + packed_bytes],
                        &staging_bytes[up_packed_offset..up_packed_offset + packed_bytes],
                        half_rows,
                        packed_row_bytes,
                        pread_interleave_scratch,
                    );
                    dst_p.clone().write_range(
                        packed_offset,
                        &pread_interleave_scratch[..2 * packed_bytes],
                    )?;

                    interleave_single_expert_rows(
                        &staging_bytes[gate_scales_offset..gate_scales_offset + sb_bytes],
                        &staging_bytes[up_scales_offset..up_scales_offset + sb_bytes],
                        half_rows,
                        sb_row_bytes,
                        pread_interleave_scratch,
                    );
                    dst_s
                        .clone()
                        .write_range(scales_offset, &pread_interleave_scratch[..2 * sb_bytes])?;

                    interleave_single_expert_rows(
                        &staging_bytes[gate_biases_offset..gate_biases_offset + sb_bytes],
                        &staging_bytes[up_biases_offset..up_biases_offset + sb_bytes],
                        half_rows,
                        sb_row_bytes,
                        pread_interleave_scratch,
                    );
                    dst_b
                        .clone()
                        .write_range(biases_offset, &pread_interleave_scratch[..2 * sb_bytes])?;
                }
                (
                    MoeSplitExpertOffsets::Dense {
                        gate_weight_offset,
                        up_weight_offset,
                        weight_bytes,
                    },
                    MoeSlotWriteTarget::Dense {
                        weight: dst_w,
                        weight_offset,
                        ..
                    },
                ) => {
                    interleave_single_expert_rows(
                        &staging_bytes[gate_weight_offset..gate_weight_offset + weight_bytes],
                        &staging_bytes[up_weight_offset..up_weight_offset + weight_bytes],
                        half_rows,
                        packed_row_bytes,
                        pread_interleave_scratch,
                    );
                    dst_w.clone().write_range(
                        weight_offset,
                        &pread_interleave_scratch[..2 * weight_bytes],
                    )?;
                }
                _ => {
                    return Err(GpuError::Encode(
                        "Pread split staging and slot target format mismatch".into(),
                    )
                    .into());
                }
            }
        }
        return Ok(());
    }

    // `MetalIoTransport` split `gate_proj` + `up_proj`: DMA `w2` directly into `layer_pool`
    // and chunk `gate`/`up` through the shared `K_stage`-expert `MoeSplitStagingBuffer`.
    let staging_cap = st
        .pool
        .staging()
        .ok_or_else(|| {
            GpuError::Encode("missing MoeSplitStagingBuffer for split MoE checkpoint".into())
        })?
        .capacity_experts();

    for (chunk_idx, chunk) in loads.chunks(staging_cap.max(1)).enumerate() {
        if chunk_idx > 0 {
            flush_and_wait_encoder(device, enc)?;
        }
        let mut split_geom = (0usize, 0usize, 0usize);
        let sub = {
            let Inkling2MoeStreamState {
                ref disk_index,
                ref pool,
                ref transport,
                #[cfg(test)]
                ref mut fault_countdown,
                ..
            } = *st;
            let layer_idx_meta = &disk_index[pool_layer_idx];
            let layer_pool = pool.layer(pool_layer_idx).ok_or_else(|| {
                ModelError::InvalidRollback(format!("missing layer pool {pool_layer_idx}"))
            })?;
            let staging = pool.staging().expect("checked above");
            let wait = if chunk_idx == 0 {
                pool.fence().io_wait_fence(wait_epoch)
            } else {
                None
            };
            let mut ops = Vec::with_capacity(
                if chunk_idx == 0 { loads.len() * 3 } else { 0 } + chunk.len() * 6,
            );
            if chunk_idx == 0 {
                for &(eid, dst_slot) in loads {
                    let w2_sp = layer_idx_meta.expert_w2(eid as usize)?;
                    push_weight_span_ops(
                        &mut ops,
                        w2_sp,
                        layer_pool.w2_slot_target(dst_slot as usize)?,
                    )?;
                }
            }
            for (ci, &(eid, _)) in chunk.iter().enumerate() {
                let ExpertW13Spans::Split {
                    gate,
                    up,
                    half_rows,
                    packed_row_bytes,
                    sb_row_bytes,
                } = layer_idx_meta.expert_w13(eid as usize)?
                else {
                    unreachable!("split checkpoint")
                };
                split_geom = (half_rows, packed_row_bytes, sb_row_bytes);
                let offsets = staging.expert_staging_offsets(
                    chunk.len(),
                    ci,
                    half_rows,
                    packed_row_bytes,
                    sb_row_bytes,
                )?;
                push_split_staging_ops(&mut ops, staging.staging_buffer(), gate, up, offsets)?;
            }
            submit_checked_io_batch(
                transport,
                #[cfg(test)]
                fault_countdown,
                &ops,
                wait,
            )?
        };
        sub.wait_until_completed()?;

        let chunk_slots: Vec<u32> = chunk.iter().map(|&(_, s)| s).collect();
        st.pool
            .staging_mut()
            .expect("checked above")
            .write_dst_slots(&chunk_slots)?;
        let (half_rows, packed_row_bytes, sb_row_bytes) = split_geom;
        let layer_pool = st.pool.layer(pool_layer_idx).expect("checked above");
        let staging = st.pool.staging().expect("checked above");
        staging.encode_interleave_into_pool(
            enc,
            layer_pool,
            chunk.len(),
            half_rows,
            packed_row_bytes,
            sb_row_bytes,
        )?;
        *split_staging_in_flight = true;
        *last_interleave_epoch = wave_epoch;
    }
    Ok(())
}

#[cfg(all(test, feature = "device-tests"))]
mod zero_copy_mmap_tests {
    use super::{upload_tensor_slice_tracked, ShardBuffers};
    use crate::weights::Inkling2Weights;
    use metal::nn::Device;

    fn write_test_shard(tag: &str) -> (std::path::PathBuf, Vec<u8>, Vec<u8>) {
        let dir = std::env::temp_dir().join(format!(
            "genie-inkling2-zero-copy-{}-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test dir");

        let aligned_bytes: Vec<u8> = (0u8..64).collect();
        let unaligned_bytes: Vec<u8> = (100u8..132).collect();

        // Pad header JSON length so `8 + header_len` hits a 16-byte boundary.
        let mut pad_spaces = 0usize;
        let header_bytes = loop {
            let extra = " ".repeat(pad_spaces);
            let raw = format!(
                r#"{{"aligned_w":{{"dtype":"BF16","shape":[4,8],"data_offsets":[0,64]}},"unaligned_w":{{"dtype":"U32","shape":[2,4],"data_offsets":[68,100]}}}}{extra}"#
            );
            if (8 + raw.len()).is_multiple_of(16) {
                break raw.into_bytes();
            }
            pad_spaces += 1;
        };

        let mut payload = vec![0u8; 100];
        payload[0..64].copy_from_slice(&aligned_bytes);
        payload[68..100].copy_from_slice(&unaligned_bytes);

        let mut shard = (header_bytes.len() as u64).to_le_bytes().to_vec();
        shard.extend_from_slice(&header_bytes);
        shard.extend_from_slice(&payload);
        std::fs::write(dir.join("model.safetensors"), shard).expect("write shard");

        (dir, aligned_bytes, unaligned_bytes)
    }

    #[test]
    fn aligned_tensors_use_zero_copy_views_and_survive_shard_drop() {
        let device = Device::open(&[]).expect("open Metal device");
        let (dir, aligned_expected, unaligned_expected) = write_test_shard("aligned");

        let (buf_aligned, used_zc_aligned, buf_unaligned, used_zc_unaligned) = {
            let weights = Inkling2Weights::open(&dir).expect("open weights");
            let shards = ShardBuffers::from_weights(&device, &weights);
            assert!(
                shards.shards.first().and_then(Option::as_ref).is_some(),
                "expected page-aligned zero-copy Metal shard buffer"
            );

            let aligned_meta = weights.tensor("aligned_w").expect("aligned_w meta");
            assert_eq!(aligned_meta.file_offset % 16, 0);
            let (buf_a, zc_a) = upload_tensor_slice_tracked(
                &device,
                &shards,
                &weights,
                aligned_meta,
                aligned_meta.byte_len,
                16,
            )
            .expect("upload aligned tensor");

            let unaligned_meta = weights.tensor("unaligned_w").expect("unaligned_w meta");
            assert_eq!(unaligned_meta.file_offset % 16, 4);
            let (buf_u, zc_u) = upload_tensor_slice_tracked(
                &device,
                &shards,
                &weights,
                unaligned_meta,
                unaligned_meta.byte_len,
                16,
            )
            .expect("upload unaligned tensor");

            // Drop `shards` and `weights` before reading buffers to prove the
            // Metal zero-copy deallocator keeps `Arc<MmapMut>` alive.
            (buf_a, zc_a, buf_u, zc_u)
        };

        assert!(
            used_zc_aligned,
            "16-byte aligned tensor should take zero-copy path"
        );
        assert!(
            !used_zc_unaligned,
            "4-byte offset tensor requesting 16-byte alignment must fall back to copy"
        );
        assert_eq!(buf_aligned.read_bytes(), aligned_expected);
        assert_eq!(buf_unaligned.read_bytes(), unaligned_expected);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unaligned_split_moe_uses_zero_copy_and_falls_back_safely() {
        use super::{interleave_3d_bytes, GpuExperts3d};
        use crate::weights::{ExpertLinear3d, QuantBits, Quantized3d};

        let dir = std::env::temp_dir().join(format!(
            "genie-inkling2-zero-copy-split-unaligned-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create test dir");

        // 2 experts, 2 intermediate rows, 64 in_features -> Q4G64 packed: [2, 2, 8] U32 (128 B),
        // scales/biases: [2, 2, 1] BF16 (8 B). Pad JSON header so `data_start % 16 == 9`.
        let gate_p: Vec<u8> = (0u8..128).collect();
        let gate_s: Vec<u8> = (10u8..18).collect();
        let gate_b: Vec<u8> = (20u8..28).collect();
        let up_p: Vec<u8> = (128u8..=255).collect();
        let up_s: Vec<u8> = (30u8..38).collect();
        let up_b: Vec<u8> = (40u8..48).collect();
        let down_p: Vec<u8> = (50u8..178).collect();
        let down_s: Vec<u8> = (60u8..68).collect();
        let down_b: Vec<u8> = (70u8..78).collect();

        let mut payload = Vec::new();
        let mut entries = Vec::new();
        for (name, dtype, shape, bytes) in [
            ("gate.weight", "U32", "[2,2,8]", &gate_p),
            ("gate.scales", "BF16", "[2,2,1]", &gate_s),
            ("gate.biases", "BF16", "[2,2,1]", &gate_b),
            ("up.weight", "U32", "[2,2,8]", &up_p),
            ("up.scales", "BF16", "[2,2,1]", &up_s),
            ("up.biases", "BF16", "[2,2,1]", &up_b),
            ("down.weight", "U32", "[2,2,8]", &down_p),
            ("down.scales", "BF16", "[2,2,1]", &down_s),
            ("down.biases", "BF16", "[2,2,1]", &down_b),
        ] {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            entries.push(format!(
                r#""{name}":{{"dtype":"{dtype}","shape":{shape},"data_offsets":[{start},{end}]}}"#
            ));
        }
        let body = entries.join(",");
        let mut pad_spaces = 0usize;
        let header_bytes = loop {
            let extra = " ".repeat(pad_spaces);
            let raw = format!("{{{body}}}{extra}");
            if (8 + raw.len()) % 16 == 9 {
                break raw.into_bytes();
            }
            pad_spaces += 1;
        };
        let mut shard = (header_bytes.len() as u64).to_le_bytes().to_vec();
        shard.extend_from_slice(&header_bytes);
        shard.extend_from_slice(&payload);
        std::fs::write(dir.join("model.safetensors"), shard).expect("write shard");

        let weights = Inkling2Weights::open(&dir).expect("open weights");
        let make_q = |prefix: &str| {
            ExpertLinear3d::Quantized(Quantized3d {
                packed: weights.tensor(&format!("{prefix}.weight")).unwrap().clone(),
                scales: weights.tensor(&format!("{prefix}.scales")).unwrap().clone(),
                biases: weights.tensor(&format!("{prefix}.biases")).unwrap().clone(),
                bits: QuantBits::Q4,
                shape: (2, 2, 64),
            })
        };
        let split_w13 = ExpertLinear3d::SplitInterleaved {
            gate: Box::new(make_q("gate")),
            up: Box::new(make_q("up")),
        };
        let w2_spec = make_q("down");
        assert_eq!(weights.tensor("gate.weight").unwrap().file_offset % 16, 9);
        assert_eq!(weights.tensor("down.weight").unwrap().file_offset % 16, 9);

        // 1. Device with split MoE kernels: zero-copy views at mod16=9 survive shard drop.
        let split_dev =
            Device::open(metal::metallib::MOE_SPLIT_GROUPED_KERNELS).expect("open split device");
        assert!(split_dev.supports_split_moe());
        let (gpu_w13, gpu_w2) = {
            let shards = ShardBuffers::from_weights(&split_dev, &weights);
            let w13 = GpuExperts3d::upload(&split_dev, &shards, &weights, &split_w13, false)
                .expect("upload split w13");
            let w2 = GpuExperts3d::upload(&split_dev, &shards, &weights, &w2_spec, true)
                .expect("upload unaligned w2");
            (w13, w2)
        };
        match gpu_w13 {
            GpuExperts3d::SplitAffine {
                bits: 4,
                gate_packed,
                gate_scales,
                gate_biases,
                up_packed,
                up_scales,
                up_biases,
            } => {
                assert_eq!(gate_packed.gpu_address() % 16, 9);
                assert_eq!(gate_packed.read_bytes(), gate_p);
                assert_eq!(gate_scales.read_bytes(), gate_s);
                assert_eq!(gate_biases.read_bytes(), gate_b);
                assert_eq!(up_packed.read_bytes(), up_p);
                assert_eq!(up_scales.read_bytes(), up_s);
                assert_eq!(up_biases.read_bytes(), up_b);
            }
            _ => panic!("expected zero-copy SplitAffine when split MoE kernels are loaded"),
        }
        match gpu_w2 {
            GpuExperts3d::Affine {
                bits: 4,
                packed,
                scales,
                biases,
            } => {
                assert_eq!(packed.gpu_address() % 16, 9);
                assert_eq!(packed.read_bytes(), down_p);
                assert_eq!(scales.read_bytes(), down_s);
                assert_eq!(biases.read_bytes(), down_b);
            }
            _ => panic!("expected unaligned zero-copy Affine for w2"),
        }

        // 2. Device without split MoE kernels: falls back cleanly to aligned interleaved copy.
        let basic_dev = Device::open(&[]).expect("open basic device");
        assert!(!basic_dev.supports_split_moe());
        let shards = ShardBuffers::from_weights(&basic_dev, &weights);
        let fb_w13 = GpuExperts3d::upload(&basic_dev, &shards, &weights, &split_w13, false)
            .expect("fallback split w13");
        let fb_w2 = GpuExperts3d::upload(&basic_dev, &shards, &weights, &w2_spec, true)
            .expect("fallback unaligned w2");
        match fb_w13 {
            GpuExperts3d::Affine {
                bits: 4,
                packed,
                scales,
                biases,
            } => {
                assert_eq!(packed.gpu_address() % 16, 0);
                assert_eq!(
                    packed.read_bytes(),
                    interleave_3d_bytes(&gate_p, &up_p, 2, 2, 32)
                );
                assert_eq!(
                    scales.read_bytes(),
                    interleave_3d_bytes(&gate_s, &up_s, 2, 2, 2)
                );
                assert_eq!(
                    biases.read_bytes(),
                    interleave_3d_bytes(&gate_b, &up_b, 2, 2, 2)
                );
            }
            _ => panic!("expected interleaved Affine fallback without split MoE kernels"),
        }
        match fb_w2 {
            GpuExperts3d::Affine {
                bits: 4,
                packed,
                scales,
                biases,
            } => {
                assert_eq!(packed.gpu_address() % 16, 0);
                assert_eq!(packed.read_bytes(), down_p);
                assert_eq!(scales.read_bytes(), down_s);
                assert_eq!(biases.read_bytes(), down_b);
            }
            _ => panic!("expected aligned Affine copy fallback for w2"),
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(all(test, feature = "device-tests"))]
mod streamed_moe_tests {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    use blocks::{ExpertResidencyMode, ExpertResidencyPolicy, MoeCacheError};
    use metal::io::{AnyIoTransport, PreadTransport};
    use metal::nn::loop_ops::required_loop_ops_kernels;
    use metal::nn::moe_pool::MoeSplitStagingBuffer;
    use metal::nn::{ActivationFormat, Device, GpuError};
    use serde_json::json;

    use super::{
        Inkling2KvConfig, Inkling2Model, Inkling2OpenOptions, Inkling2TreeLane, ModelError,
        SCONV_TREE_SPEC_CAPACITY,
    };
    use crate::weights::{Inkling2Weights, QuantBits};

    const TOLERANCE_ABS: f32 = 1.0e-4;

    struct SplitMix64 {
        state: u64,
    }

    impl SplitMix64 {
        const fn new(seed: u64) -> Self {
            Self { state: seed | 1 }
        }

        fn next_u64(&mut self) -> u64 {
            self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn uniform_f32(&mut self, scale: f32) -> f32 {
            let unit = ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
            (unit * 2.0 - 1.0) * scale
        }

        fn vec_f32(&mut self, len: usize, scale: f32) -> Vec<f32> {
            (0..len).map(|_| self.uniform_f32(scale)).collect()
        }
    }

    fn f32_to_bf16_rne(val: f32) -> u16 {
        let bits = val.to_bits();
        let lsb = (bits >> 16) & 1;
        ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn bf16_bytes_from_f32(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| f32_to_bf16_rne(v).to_le_bytes())
            .collect()
    }

    fn pack_q4_bytes(codes: &[u8]) -> Vec<u8> {
        codes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[c0, c1]| (c0 & 0x0f) | ((c1 & 0x0f) << 4))
            .collect()
    }

    #[derive(Clone, Copy, Debug)]
    enum SyntheticPrecision {
        Q4G64,
        Bf16,
        F32,
    }

    struct ShardWriter {
        entries: BTreeMap<String, serde_json::Value>,
        payload: Vec<u8>,
    }

    impl ShardWriter {
        fn new() -> Self {
            Self {
                entries: BTreeMap::new(),
                payload: Vec::new(),
            }
        }

        fn add_bytes(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
            let start = self.payload.len();
            self.payload.extend_from_slice(bytes);
            let end = self.payload.len();
            self.entries.insert(
                name.to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }

        fn add_f32(&mut self, name: &str, shape: &[usize], rng: &mut SplitMix64, scale: f32) {
            let elems = shape.iter().product();
            self.add_bytes(name, "F32", shape, &f32_bytes(&rng.vec_f32(elems, scale)));
        }

        fn add_bf16(&mut self, name: &str, shape: &[usize], rng: &mut SplitMix64, scale: f32) {
            let elems = shape.iter().product();
            self.add_bytes(
                name,
                "BF16",
                shape,
                &bf16_bytes_from_f32(&rng.vec_f32(elems, scale)),
            );
        }

        fn add_norm(&mut self, name: &str, len: usize, rng: &mut SplitMix64) {
            let vals: Vec<f32> = (0..len).map(|_| 1.0 + rng.uniform_f32(0.25)).collect();
            self.add_bytes(name, "BF16", &[len], &bf16_bytes_from_f32(&vals));
        }

        fn add_q4_2d(
            &mut self,
            base: &str,
            out_f: usize,
            in_f: usize,
            rng: &mut SplitMix64,
            w_scale: f32,
        ) {
            assert_eq!(in_f % 64, 0);
            let groups = in_f / 64;
            let mut codes = Vec::with_capacity(out_f * in_f);
            let mut scales = Vec::with_capacity(out_f * groups * 2);
            let mut biases = Vec::with_capacity(out_f * groups * 2);
            for _ in 0..out_f {
                for _ in 0..groups {
                    let s = f32_to_bf16_rne((0.5 + rng.uniform_f32(0.4).abs()) * w_scale / 7.5);
                    let b = f32_to_bf16_rne(rng.uniform_f32(0.3) * w_scale);
                    scales.extend_from_slice(&s.to_le_bytes());
                    biases.extend_from_slice(&b.to_le_bytes());
                    for _ in 0..64 {
                        codes.push(((rng.next_u64() >> 16) & 0x0f) as u8);
                    }
                }
            }
            let packed = pack_q4_bytes(&codes);
            let words = QuantBits::Q4.packed_words(in_f);
            self.add_bytes(&format!("{base}.weight"), "U32", &[out_f, words], &packed);
            self.add_bytes(&format!("{base}.scales"), "BF16", &[out_f, groups], &scales);
            self.add_bytes(&format!("{base}.biases"), "BF16", &[out_f, groups], &biases);
        }

        fn add_q4_3d(
            &mut self,
            base: &str,
            num_exp: usize,
            out_f: usize,
            in_f: usize,
            rng: &mut SplitMix64,
            w_scale: f32,
        ) {
            assert_eq!(in_f % 64, 0);
            let groups = in_f / 64;
            let total_rows = num_exp * out_f;
            let mut codes = Vec::with_capacity(total_rows * in_f);
            let mut scales = Vec::with_capacity(total_rows * groups * 2);
            let mut biases = Vec::with_capacity(total_rows * groups * 2);
            for _ in 0..total_rows {
                for _ in 0..groups {
                    let s = f32_to_bf16_rne((0.5 + rng.uniform_f32(0.4).abs()) * w_scale / 7.5);
                    let b = f32_to_bf16_rne(rng.uniform_f32(0.3) * w_scale);
                    scales.extend_from_slice(&s.to_le_bytes());
                    biases.extend_from_slice(&b.to_le_bytes());
                    for _ in 0..64 {
                        codes.push(((rng.next_u64() >> 16) & 0x0f) as u8);
                    }
                }
            }
            let packed = pack_q4_bytes(&codes);
            let words = QuantBits::Q4.packed_words(in_f);
            self.add_bytes(
                &format!("{base}.weight"),
                "U32",
                &[num_exp, out_f, words],
                &packed,
            );
            self.add_bytes(
                &format!("{base}.scales"),
                "BF16",
                &[num_exp, out_f, groups],
                &scales,
            );
            self.add_bytes(
                &format!("{base}.biases"),
                "BF16",
                &[num_exp, out_f, groups],
                &biases,
            );
        }

        fn write_with_mod16(&self, path: &Path, align_target: Option<(&str, u64)>) -> Vec<String> {
            let keys: Vec<String> = self.entries.keys().cloned().collect();
            let raw_hdr = serde_json::to_vec(&self.entries).unwrap();
            let hdr_bytes = match align_target {
                None => raw_hdr,
                Some((key, want_mod16)) => {
                    let rel_start = self.entries[key]["data_offsets"][0].as_u64().unwrap();
                    let mut pad = 0usize;
                    loop {
                        let mut padded = raw_hdr.clone();
                        padded.resize(raw_hdr.len() + pad, b' ');
                        if (8 + padded.len() as u64 + rel_start) % 16 == want_mod16 {
                            break padded;
                        }
                        pad += 1;
                    }
                }
            };
            let mut out = (hdr_bytes.len() as u64).to_le_bytes().to_vec();
            out.extend_from_slice(&hdr_bytes);
            out.extend_from_slice(&self.payload);
            std::fs::write(path, out).unwrap();
            keys
        }
    }

    /// Build a synthetic 6-physical -> 10-virtual-layer looped `Inkling2Loop` checkpoint
    /// (`[2..4) x 3` passes, `hd = 128`, `GQA = 2`, `E = 20`, `top_k = 4`) supporting
    /// both fused single-shard and split `gate_proj`/`up_proj` cross-shard (`mod 16 == 9`
    /// unaligned) safetensors layouts across `Q4G64`, `BF16`, and `F32`.
    fn write_synthetic_moe_checkpoint(
        tag: &str,
        prec: SyntheticPrecision,
        split_cross_shard: bool,
        seed: u64,
    ) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "genie-inkling2-streamed-moe-{tag}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let d = 128usize;
        let inter = 64usize;
        let h_q = 2usize;
        let h_kv = 1usize;
        let hd = 128usize;
        let d_rel = 16usize;
        let gate_rank = 16usize;
        let num_layers = 6usize;
        let vocab_pad = 64usize;
        let vocab_eff = 52usize;
        let num_experts = 20usize;
        let top_k = 4usize;

        let mut cfg_doc = json!({
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "eos_token_id": 51,
            "text_config": {
                "model_type": "inkling2_loop_text",
                "model_max_length": 512,
                "hidden_size": d,
                "num_hidden_layers": num_layers,
                "vocab_size": vocab_pad,
                "unpadded_vocab_size": vocab_eff,
                "num_attention_heads": h_q,
                "num_key_value_heads": h_kv,
                "head_dim": hd,
                "d_rel": d_rel,
                "rel_extent": 16,
                "log_scaling_n_floor": 2,
                "log_scaling_alpha": 0.12,
                "rms_norm_eps": 1e-6,
                "qk_l2_clip_threshold": 22.627416997969522,
                "rel_l2_clip_threshold": 8.0,
                "local_layer_ids": [0, 2, 3, 4],
                "sconv_kernel_size": 4,
                "final_logit_softcapping": 30.0,
                "sliding_window_size": 16,
                "n_layers_per_attn_res_block": 2,
                "attn_res_normalize_values": true,
                "n_routed_experts": num_experts,
                "num_experts_per_tok": top_k,
                "intermediate_size": inter,
                "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0,
                "route_scale": 8.0,
                "use_gate_bias": true,
                "loop_config": {
                    "core_start": 2,
                    "core_end": 4,
                    "num_passes": 3,
                    "gate_rank": gate_rank,
                    "is_varloop": false
                }
            }
        });
        if matches!(prec, SyntheticPrecision::Q4G64) {
            cfg_doc["quantization"] = json!({"mode": "affine", "bits": 4, "group_size": 64});
        }
        std::fs::write(dir.join("config.json"), cfg_doc.to_string()).unwrap();

        let mut rng = SplitMix64::new(seed);
        let mut shard0 = ShardWriter::new();
        let mut shard1 = ShardWriter::new();
        let mut first_shard1_key: Option<String> = None;

        let w_scale = 1.0 / (d as f32).sqrt();
        let q_dim = h_q * hd;
        let kv_dim = h_kv * hd;
        let r_dim = h_q * d_rel;

        let add_lin2d = |sw: &mut ShardWriter,
                         base: &str,
                         out_f: usize,
                         in_f: usize,
                         rng: &mut SplitMix64,
                         sc: f32| {
            match prec {
                SyntheticPrecision::Q4G64 if in_f.is_multiple_of(64) => {
                    sw.add_q4_2d(base, out_f, in_f, rng, sc);
                }
                SyntheticPrecision::F32 => {
                    sw.add_f32(&format!("{base}.weight"), &[out_f, in_f], rng, sc);
                }
                _ => {
                    sw.add_bf16(&format!("{base}.weight"), &[out_f, in_f], rng, sc);
                }
            }
        };

        add_lin2d(
            &mut shard0,
            "model.language_model.embed_tokens",
            vocab_pad,
            d,
            &mut rng,
            0.4,
        );
        shard0.add_norm("model.language_model.embed_norm.weight", d, &mut rng);
        shard0.add_norm("model.language_model.norm.weight", d, &mut rng);
        add_lin2d(&mut shard0, "lm_head", vocab_pad, d, &mut rng, w_scale);
        shard0.add_f32(
            "model.language_model.final_input.query",
            &[d],
            &mut rng,
            0.4,
        );
        shard0.add_f32(
            "model.language_model.message_input.query",
            &[2, 4, d],
            &mut rng,
            0.4,
        );

        for l in 0..num_layers {
            let local = matches!(l, 0 | 2 | 3 | 4);
            let p = format!("model.language_model.layers.{l}");
            if local {
                shard0.add_norm(&format!("{p}.input_layernorm.weight"), d, &mut rng);
                if l > 0 {
                    shard0.add_f32(&format!("{p}.attention_input.query"), &[d], &mut rng, 0.4);
                }
                shard0.add_bf16(
                    &format!("{p}.self_attn.k_sconv.conv1d.weight"),
                    &[kv_dim, 4, 1],
                    &mut rng,
                    0.45,
                );
                shard0.add_bf16(
                    &format!("{p}.self_attn.v_sconv.conv1d.weight"),
                    &[kv_dim, 4, 1],
                    &mut rng,
                    0.45,
                );
            } else {
                shard0.add_norm(&format!("{p}.q_input_layernorm.weight"), d, &mut rng);
                shard0.add_norm(&format!("{p}.k_input_layernorm.weight"), d, &mut rng);
                shard0.add_norm(&format!("{p}.v_input_layernorm.weight"), d, &mut rng);
                shard0.add_f32(
                    &format!("{p}.attention_input.query"),
                    &[3, d],
                    &mut rng,
                    0.4,
                );
                shard0.add_bf16(
                    &format!("{p}.self_attn.k_sconv.static_weight"),
                    &[4, kv_dim],
                    &mut rng,
                    0.45,
                );
                add_lin2d(
                    &mut shard0,
                    &format!("{p}.self_attn.k_sconv.weight_proj"),
                    h_kv * 4,
                    d,
                    &mut rng,
                    w_scale,
                );
                shard0.add_bf16(
                    &format!("{p}.self_attn.v_sconv.static_weight"),
                    &[4, kv_dim],
                    &mut rng,
                    0.45,
                );
                add_lin2d(
                    &mut shard0,
                    &format!("{p}.self_attn.v_sconv.weight_proj"),
                    h_kv * 4,
                    d,
                    &mut rng,
                    w_scale,
                );
            }

            shard0.add_f32(&format!("{p}.mlp_input.query"), &[d], &mut rng, 0.4);
            add_lin2d(
                &mut shard0,
                &format!("{p}.self_attn.q_proj"),
                q_dim,
                d,
                &mut rng,
                w_scale,
            );
            add_lin2d(
                &mut shard0,
                &format!("{p}.self_attn.k_proj"),
                kv_dim,
                d,
                &mut rng,
                w_scale,
            );
            add_lin2d(
                &mut shard0,
                &format!("{p}.self_attn.v_proj"),
                kv_dim,
                d,
                &mut rng,
                w_scale,
            );
            add_lin2d(
                &mut shard0,
                &format!("{p}.self_attn.r_proj"),
                r_dim,
                d,
                &mut rng,
                w_scale,
            );
            add_lin2d(
                &mut shard0,
                &format!("{p}.self_attn.sink_proj"),
                h_q,
                d,
                &mut rng,
                w_scale,
            );
            add_lin2d(
                &mut shard0,
                &format!("{p}.self_attn.gate_proj"),
                q_dim,
                d,
                &mut rng,
                w_scale,
            );
            add_lin2d(
                &mut shard0,
                &format!("{p}.self_attn.o_proj"),
                d,
                q_dim,
                &mut rng,
                w_scale,
            );

            shard0.add_norm(&format!("{p}.self_attn.q_l2_clip.scale"), q_dim, &mut rng);
            shard0.add_norm(&format!("{p}.self_attn.rel_l2_clip.scale"), r_dim, &mut rng);
            shard0.add_bf16(
                &format!("{p}.self_attn.rel_logits_proj.proj"),
                &[d_rel, 16],
                &mut rng,
                0.3,
            );
            shard0.add_bf16(
                &format!("{p}.post_attention_convolution.conv1d.weight"),
                &[d, 4, 1],
                &mut rng,
                0.45,
            );
            shard0.add_bf16(
                &format!("{p}.post_mlp_convolution.conv1d.weight"),
                &[d, 4, 1],
                &mut rng,
                0.45,
            );
            shard0.add_norm(&format!("{p}.post_attention_layernorm.weight"), d, &mut rng);
            shard0.add_f32(
                &format!("{p}.mlp.gate.weight"),
                &[num_experts, d],
                &mut rng,
                w_scale,
            );
            shard0.add_f32(
                &format!("{p}.mlp.gate.e_score_correction_bias"),
                &[num_experts],
                &mut rng,
                0.12,
            );

            let down_sc = 1.0 / (inter as f32).sqrt();
            if split_cross_shard {
                // Place `gate_proj` in shard 1 (with `mod 16 == 9` unaligned offsets) and
                // `up_proj` + `down_proj` in shard 0 so every layer spans two shards!
                let sw_base = format!("{p}.mlp.switch_mlp");
                let gate_base = format!("{sw_base}.gate_proj");
                let up_base = format!("{sw_base}.up_proj");
                let down_base = format!("{sw_base}.down_proj");
                if first_shard1_key.is_none() {
                    first_shard1_key = Some(format!("{gate_base}.weight"));
                }
                match prec {
                    SyntheticPrecision::Q4G64 => {
                        shard1.add_q4_3d(&gate_base, num_experts, inter, d, &mut rng, w_scale);
                        shard0.add_q4_3d(&up_base, num_experts, inter, d, &mut rng, w_scale);
                        shard0.add_q4_3d(&down_base, num_experts, d, inter, &mut rng, down_sc);
                    }
                    SyntheticPrecision::Bf16 => {
                        shard1.add_bf16(
                            &format!("{gate_base}.weight"),
                            &[num_experts, inter, d],
                            &mut rng,
                            w_scale,
                        );
                        shard0.add_bf16(
                            &format!("{up_base}.weight"),
                            &[num_experts, inter, d],
                            &mut rng,
                            w_scale,
                        );
                        shard0.add_bf16(
                            &format!("{down_base}.weight"),
                            &[num_experts, d, inter],
                            &mut rng,
                            down_sc,
                        );
                    }
                    SyntheticPrecision::F32 => {
                        shard1.add_f32(
                            &format!("{gate_base}.weight"),
                            &[num_experts, inter, d],
                            &mut rng,
                            w_scale,
                        );
                        shard0.add_f32(
                            &format!("{up_base}.weight"),
                            &[num_experts, inter, d],
                            &mut rng,
                            w_scale,
                        );
                        shard0.add_f32(
                            &format!("{down_base}.weight"),
                            &[num_experts, d, inter],
                            &mut rng,
                            down_sc,
                        );
                    }
                }
            } else {
                let gu_base = format!("{p}.mlp.experts.gate_up_proj");
                let dn_base = format!("{p}.mlp.experts.down_proj");
                match prec {
                    SyntheticPrecision::Q4G64 => {
                        shard0.add_q4_3d(&gu_base, num_experts, 2 * inter, d, &mut rng, w_scale);
                        shard0.add_q4_3d(&dn_base, num_experts, d, inter, &mut rng, down_sc);
                    }
                    SyntheticPrecision::Bf16 => {
                        shard0.add_bf16(
                            &format!("{gu_base}.weight"),
                            &[num_experts, 2 * inter, d],
                            &mut rng,
                            w_scale,
                        );
                        shard0.add_bf16(
                            &format!("{dn_base}.weight"),
                            &[num_experts, d, inter],
                            &mut rng,
                            down_sc,
                        );
                    }
                    SyntheticPrecision::F32 => {
                        shard0.add_f32(
                            &format!("{gu_base}.weight"),
                            &[num_experts, 2 * inter, d],
                            &mut rng,
                            w_scale,
                        );
                        shard0.add_f32(
                            &format!("{dn_base}.weight"),
                            &[num_experts, d, inter],
                            &mut rng,
                            down_sc,
                        );
                    }
                }
            }

            if (2..4).contains(&l) {
                for role in [
                    "q_message_gate",
                    "k_message_gate",
                    "v_message_gate",
                    "mlp_message_gate",
                ] {
                    add_lin2d(
                        &mut shard0,
                        &format!("{p}.{role}.down_proj"),
                        gate_rank,
                        2 * d,
                        &mut rng,
                        w_scale,
                    );
                    match prec {
                        SyntheticPrecision::F32 => {
                            shard0.add_f32(
                                &format!("{p}.{role}.forget_gate_proj.weight"),
                                &[d, gate_rank],
                                &mut rng,
                                0.3,
                            );
                            shard0.add_f32(
                                &format!("{p}.{role}.message_gate_proj.weight"),
                                &[d, gate_rank],
                                &mut rng,
                                0.3,
                            );
                        }
                        _ => {
                            shard0.add_bf16(
                                &format!("{p}.{role}.forget_gate_proj.weight"),
                                &[d, gate_rank],
                                &mut rng,
                                0.3,
                            );
                            shard0.add_bf16(
                                &format!("{p}.{role}.message_gate_proj.weight"),
                                &[d, gate_rank],
                                &mut rng,
                                0.3,
                            );
                        }
                    }
                }
            }
        }

        if split_cross_shard {
            let s0_name = "model-00001-of-00002.safetensors";
            let s1_name = "model-00002-of-00002.safetensors";
            let keys0 = shard0.write_with_mod16(&dir.join(s0_name), None);
            let k1_ref = first_shard1_key.as_deref().unwrap();
            let keys1 = shard1.write_with_mod16(&dir.join(s1_name), Some((k1_ref, 9)));
            let mut wm = BTreeMap::new();
            for k in keys0 {
                wm.insert(k, s0_name.to_string());
            }
            for k in keys1 {
                wm.insert(k, s1_name.to_string());
            }
            std::fs::write(
                dir.join("model.safetensors.index.json"),
                json!({ "weight_map": wm }).to_string(),
            )
            .unwrap();
        } else {
            let first_exp_key = match prec {
                SyntheticPrecision::Q4G64 => {
                    "model.language_model.layers.0.mlp.experts.gate_up_proj.weight"
                }
                _ => "model.language_model.layers.0.mlp.experts.gate_up_proj.weight",
            };
            shard0.write_with_mod16(&dir.join("model.safetensors"), Some((first_exp_key, 9)));
        }

        dir
    }

    fn has_metal_device() -> bool {
        match Device::open(&required_loop_ops_kernels()) {
            Ok(_) => true,
            Err(GpuError::NoDevice) => false,
            Err(err) => panic!("failed to open Metal device: {err}"),
        }
    }

    fn small_kv_config() -> Inkling2KvConfig {
        Inkling2KvConfig {
            context_limit: 256,
            global_pages: Some(16),
            local_pages: Some(16),
            ..Inkling2KvConfig::default()
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn argmax(logits: &[f32]) -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(idx, _)| idx as u32)
            .unwrap()
    }

    fn assert_logits_and_greedy_parity(got: &[f32], expected: &[f32], vocab_eff: usize, ctx: &str) {
        let diff = max_abs_diff(got, expected);
        assert!(
            diff <= TOLERANCE_ABS,
            "{ctx}: max_abs_diff={diff} exceeded {TOLERANCE_ABS}"
        );
        for (row, (g_row, e_row)) in got
            .chunks_exact(vocab_eff)
            .zip(expected.chunks_exact(vocab_eff))
            .enumerate()
        {
            assert_eq!(
                argmax(g_row),
                argmax(e_row),
                "{ctx}: greedy token mismatch at row {row} (max_abs_diff={diff})"
            );
        }
    }

    fn total_pinned_slots(model: &Inkling2Model) -> usize {
        model.moe_stream.as_ref().map_or(0, |st| {
            st.borrow()
                .caches
                .iter()
                .map(|c| c.pinned_slot_count())
                .sum()
        })
    }

    fn verify_parity_and_budgets_for_checkpoint(
        dir: &Path,
        prec: SyntheticPrecision,
        split_cross_shard: bool,
        force_pread: bool,
    ) {
        let weights = Inkling2Weights::open(dir).unwrap();
        let total_expert_bytes = weights.total_routed_expert_bytes().unwrap();
        let max_split_bytes = weights.max_split_expert_staging_bytes().unwrap();
        let staging_bytes = if max_split_bytes > 0 {
            MoeSplitStagingBuffer::required_bytes(4, max_split_bytes).unwrap()
        } else {
            0
        };
        assert_eq!(split_cross_shard, staging_bytes > 0);

        let kv_cfg = small_kv_config();
        let (mut full_model, _) = Inkling2Model::open_with_options(
            dir,
            Inkling2OpenOptions::new()
                .with_kv_config(kv_cfg)
                .with_residency_policy(ExpertResidencyPolicy::ForceResident),
        )
        .unwrap();
        assert_eq!(
            full_model.expert_residency_mode(),
            ExpertResidencyMode::FullResident,
            "ForceResident policy must select FullResident"
        );
        assert!(full_model.moe_stream.is_none());
        assert!(full_model.is_fully_promoted_resident());

        // Exercise Context-First Auto lazy open (`0` cold reads), Identity-Slot promotion
        // transition (`Auto` -> `promoted_resident == true`), and `with_auto_expert_pool_cap_bytes`
        // once per split mode so we stay well below macOS's per-process MTLIO thread soft limit.
        if !split_cross_shard {
            let (mut auto_model, _) = Inkling2Model::open_with_options(
                dir,
                Inkling2OpenOptions::new().with_kv_config(kv_cfg),
            )
            .unwrap();
            assert!(
                auto_model.residency_plan().is_identity_full_capacity(),
                "Context-First Auto policy on ample UMA must select demand-paged Identity-Slot Streamed"
            );
            assert_eq!(
                auto_model.stream_bytes_read(),
                0,
                "Context-First Auto open must read 0 cold expert bytes"
            );
            assert!(!auto_model.is_fully_promoted_resident());
            assert!(
                !auto_model.supports_lookahead_decode(),
                "unpromoted Auto model must not report supports_lookahead_decode()"
            );

            let v_eff_check = full_model.config().text.effective_vocab_size();
            let promo_prompt: Vec<u32> = (0..24)
                .map(|i| ((i * 5 + 1) % v_eff_check) as u32)
                .collect();
            let mut s_full_promo = full_model.new_session().unwrap();
            let mut s_auto_promo = auto_model.new_session().unwrap();
            let pf_f = full_model
                .prefill(&mut s_full_promo, &promo_prompt)
                .unwrap();
            let pf_a = auto_model
                .prefill(&mut s_auto_promo, &promo_prompt)
                .unwrap();
            assert_logits_and_greedy_parity(&pf_a, &pf_f, v_eff_check, "auto_identity_prefill");
            assert!(auto_model.stream_bytes_read() > 0);
            let mut promo_tok = argmax(&pf_f[23 * v_eff_check..24 * v_eff_check]);
            for step in 0..4 {
                let df = full_model
                    .decode_step(&mut s_full_promo, promo_tok)
                    .unwrap();
                let da = auto_model
                    .decode_step(&mut s_auto_promo, promo_tok)
                    .unwrap();
                assert_logits_and_greedy_parity(
                    &da,
                    &df,
                    v_eff_check,
                    &format!("auto_identity_decode_{step}"),
                );
                promo_tok = argmax(&df);
            }
            if !auto_model.is_fully_promoted_resident() {
                let (n_layers, n_experts) = auto_model.expert_hotset_geometry().unwrap();
                let all_eids: Vec<u32> = (0..n_experts as u32).collect();
                let full_profile = super::ExpertHotsetProfile {
                    version: super::EXPERT_HOTSET_VERSION,
                    weights_digest: "promo-complete".to_owned(),
                    num_layers: n_layers,
                    num_experts: n_experts,
                    layers: (0..n_layers)
                        .map(|layer| super::LayerHotset {
                            layer,
                            hot_experts: all_eids.clone(),
                            sorted_mass: Vec::new(),
                        })
                        .collect(),
                };
                let _ = auto_model.prewarm_expert_hotset(&full_profile);
            }
            assert!(
                auto_model.is_fully_promoted_resident(),
                "Identity-Slot Auto model should promote to FullResident once all experts are populated"
            );
            assert!(
                auto_model.supports_lookahead_decode(),
                "Identity-Slot Auto model must restore supports_lookahead_decode() after promotion"
            );
            let df_post = full_model
                .decode_step(&mut s_full_promo, promo_tok)
                .unwrap();
            let da_post = auto_model
                .decode_step(&mut s_auto_promo, promo_tok)
                .unwrap();
            assert_logits_and_greedy_parity(
                &da_post,
                &df_post,
                v_eff_check,
                "auto_promoted_decode",
            );
            drop(auto_model);

            let half_auto_cap = staging_bytes + total_expert_bytes / 2;
            let (auto_capped, _) = Inkling2Model::open_with_options(
                dir,
                Inkling2OpenOptions::new()
                    .with_kv_config(kv_cfg)
                    .with_auto_expert_pool_cap_bytes(Some(half_auto_cap)),
            )
            .unwrap();
            assert!(auto_capped.residency_plan().total_streamed_bytes() <= half_auto_cap);
            assert_eq!(auto_capped.stream_bytes_read(), 0);
            drop(auto_capped);

            // Verify v2 `ExpertHotsetProfile` (`sorted_mass`) concave slot distribution flows
            // into `residency_plan().layer_slots` via `Inkling2OpenOptions::with_hotset_profile`.
            let n_layers = 6usize;
            let n_experts = 20usize;
            let flat_mass = vec![1.0f32 / n_experts as f32; n_experts];
            let mut sharp_mass = vec![0.001f32; n_experts];
            sharp_mass[0] = 0.981;
            let skewed_profile = super::ExpertHotsetProfile {
                version: super::EXPERT_HOTSET_VERSION,
                weights_digest: "inkling2-concave-test".to_owned(),
                num_layers: n_layers,
                num_experts: n_experts,
                layers: (0..n_layers)
                    .map(|layer| super::LayerHotset {
                        layer,
                        hot_experts: (0..n_experts as u32).collect(),
                        sorted_mass: if layer % 2 == 0 {
                            flat_mass.clone()
                        } else {
                            sharp_mass.clone()
                        },
                    })
                    .collect(),
            };
            let (concave_model, _) = Inkling2Model::open_with_options(
                dir,
                Inkling2OpenOptions::new()
                    .with_kv_config(kv_cfg)
                    .with_residency_policy(ExpertResidencyPolicy::CappedBytes(half_auto_cap))
                    .with_hotset_profile(Some(&skewed_profile)),
            )
            .unwrap();
            let slots = &concave_model.residency_plan().layer_slots;
            assert_eq!(slots.len(), n_layers);
            // Layer 0 (flat, weight=1) vs Layer 5 (sharp, weight=1) have equal visit weight;
            // concave marginal-miss-bytes allocation must give strictly more slots to the flat layer.
            assert!(
                slots[0] > slots[n_layers - 1],
                "expected flat layer 0 ({}) to receive more slots than sharp layer {} ({}) under v2 sorted_mass: {:?}",
                slots[0],
                n_layers - 1,
                slots[n_layers - 1],
                slots
            );
            drop(concave_model);
        }

        let v_eff = full_model.config().text.effective_vocab_size();
        let bytes_per_layer_expert = total_expert_bytes / (6 * 20);
        let min_pool_bytes = 6 * 4 * bytes_per_layer_expert;

        // Fail-fast check when cap cannot fit minimum `top_k` slots + staging:
        let too_small_cap = staging_bytes + min_pool_bytes - 1;
        let err = match Inkling2Model::open_with_options(
            dir,
            Inkling2OpenOptions::new()
                .with_kv_config(kv_cfg)
                .with_residency_policy(ExpertResidencyPolicy::CappedBytes(too_small_cap)),
        ) {
            Err(e) => e,
            Ok(_) => panic!("expected InsufficientUma when cap < min_required"),
        };
        assert!(
            matches!(
                err,
                ModelError::MoeCache(MoeCacheError::InsufficientUma { .. })
            ),
            "expected MoeCacheError::InsufficientUma, got {err}"
        );

        let non_expert_gpu_bytes = full_model.resident_weight_bytes() - total_expert_bytes;

        // Test 50%, 25%, and extreme `slots == top_k` thrash budgets!
        let caps = [
            ("50pct", staging_bytes + total_expert_bytes / 2),
            ("25pct", staging_bytes + total_expert_bytes / 4),
            ("slots_eq_topk", staging_bytes + min_pool_bytes),
        ];

        let act_formats: &[ActivationFormat] = match prec {
            SyntheticPrecision::Q4G64 if !force_pread => {
                &[ActivationFormat::Bf16, ActivationFormat::Int8]
            }
            _ => &[ActivationFormat::Bf16],
        };

        // Share a single `MetalIoTransport` (`MTLIOCommandQueue`) across the 3 residency tiers
        // of the same synthetic checkpoint so multi-checkpoint unit test binaries stay well
        // below macOS libdispatch's 90-thread `com.Metal.IOThreads` soft limit.
        let mut reused_metal_tx: Option<AnyIoTransport> = None;

        for (tier_idx, &(tier_label, cap)) in caps.iter().enumerate() {
            let open_with_pread = force_pread || tier_idx > 0;
            let (mut stream_model, _) = Inkling2Model::open_with_options(
                dir,
                Inkling2OpenOptions::new()
                    .with_kv_config(kv_cfg)
                    .with_residency_policy(ExpertResidencyPolicy::CappedBytes(cap))
                    .with_pread_transport(open_with_pread),
            )
            .unwrap();
            if !force_pread {
                if let Some(metal_tx) = reused_metal_tx.take() {
                    let mut st = stream_model.moe_stream.as_ref().unwrap().borrow_mut();
                    st.transport = metal_tx;
                    st.is_pread = false;
                }
            }

            let plan = stream_model.residency_plan().clone();
            assert!(plan.is_streamed());
            let pool_plus_staging = stream_model
                .moe_stream
                .as_ref()
                .unwrap()
                .borrow()
                .pool
                .resident_bytes();
            assert!(
                pool_plus_staging <= cap,
                "{tier_label}: pool + staging ({pool_plus_staging}) exceeded cap ({cap})"
            );
            assert_eq!(
                stream_model.resident_weight_bytes(),
                non_expert_gpu_bytes + pool_plus_staging,
                "{tier_label}: resident_weight_bytes must report non_expert + pool + staging"
            );
            assert!(stream_model.resident_weight_bytes() < full_model.resident_weight_bytes());

            if tier_label == "50pct" {
                // Core looped layers [2, 3] (`visit_weight = 3`) must receive strictly more slots
                // than single-visit prelude/coda layers [0, 1, 4, 5].
                assert!(plan.layer_slots[2] > plan.layer_slots[0]);
                assert!(plan.layer_slots[3] > plan.layer_slots[5]);
            } else if tier_label == "slots_eq_topk" {
                assert_eq!(plan.layer_slots, vec![4; 6]);
            }

            for &act_fmt in act_formats {
                full_model.set_activation_format(act_fmt);
                stream_model.set_activation_format(act_fmt);
                let ctx = format!(
                    "prec={prec:?} split={split_cross_shard} pread={force_pread} tier={tier_label} act={act_fmt:?}"
                );

                // 1. Multi-token prefill (`M = 32`) + greedy decode (`M = 1` x 6 steps):
                let prompt32: Vec<u32> = (0..32).map(|i| ((i * 7 + 3) % v_eff) as u32).collect();
                let mut sess_full = full_model
                    .new_session_with_spec_capacity(SCONV_TREE_SPEC_CAPACITY)
                    .unwrap();
                let mut sess_stream = stream_model
                    .new_session_with_spec_capacity(SCONV_TREE_SPEC_CAPACITY)
                    .unwrap();

                let logits_full_32 = full_model.prefill(&mut sess_full, &prompt32).unwrap();
                let logits_stream_32 = stream_model.prefill(&mut sess_stream, &prompt32).unwrap();
                assert_logits_and_greedy_parity(
                    &logits_stream_32,
                    &logits_full_32,
                    v_eff,
                    &format!("{ctx} prefill32"),
                );

                let mut next_tok = argmax(&logits_full_32[31 * v_eff..32 * v_eff]);
                for step in 0..6 {
                    let lf = full_model.decode_step(&mut sess_full, next_tok).unwrap();
                    let ls = stream_model
                        .decode_step(&mut sess_stream, next_tok)
                        .unwrap();
                    assert_logits_and_greedy_parity(
                        &ls,
                        &lf,
                        v_eff,
                        &format!("{ctx} decode_step={step}"),
                    );
                    next_tok = argmax(&lf);
                }

                // 2. Branching causal-tree verify (`forward_trees_with`) + `compact_accepted_tree`:
                let tree_tokens = [
                    next_tok,
                    ((next_tok + 1) as usize % v_eff) as u32,
                    ((next_tok + 2) as usize % v_eff) as u32,
                    ((next_tok + 5) as usize % v_eff) as u32,
                    ((next_tok + 7) as usize % v_eff) as u32,
                    ((next_tok + 11) as usize % v_eff) as u32,
                ];
                let tree_parent = [-1i32, 0, 1, 0, 3, 1];
                let snap_f = sess_full.snapshot_for_draft(tree_tokens.len());
                let snap_s = sess_stream.snapshot_for_draft(tree_tokens.len());
                let (tree_logits_f, tree_logits_s) = {
                    let mut lane_f = [Inkling2TreeLane {
                        session: &mut sess_full,
                        tokens: &tree_tokens,
                        parent: &tree_parent,
                    }];
                    full_model
                        .forward_trees_with(&mut lane_f, |_, _| Ok(()))
                        .unwrap();
                    let tf = full_model
                        .logits_buffer_rows(tree_tokens.len())
                        .unwrap()
                        .read_f32()
                        .unwrap();

                    let mut lane_s = [Inkling2TreeLane {
                        session: &mut sess_stream,
                        tokens: &tree_tokens,
                        parent: &tree_parent,
                    }];
                    stream_model
                        .forward_trees_with(&mut lane_s, |_, _| Ok(()))
                        .unwrap();
                    let ts = stream_model
                        .logits_buffer_rows(tree_tokens.len())
                        .unwrap()
                        .read_f32()
                        .unwrap();
                    (tf, ts)
                };
                assert_logits_and_greedy_parity(
                    &tree_logits_s,
                    &tree_logits_f,
                    v_eff,
                    &format!("{ctx} forward_trees_with"),
                );
                assert_eq!(total_pinned_slots(&stream_model), 0);

                // Compact non-contiguous accepted branch `[0, 3, 4]` and verify post-compaction decode!
                let accepted = [0usize, 3, 4];
                full_model
                    .compact_accepted_tree(&mut sess_full, &snap_f, &accepted)
                    .unwrap();
                stream_model
                    .compact_accepted_tree(&mut sess_stream, &snap_s, &accepted)
                    .unwrap();
                let post_tok = argmax(&tree_logits_f[4 * v_eff..5 * v_eff]);
                let lf_post = full_model.decode_step(&mut sess_full, post_tok).unwrap();
                let ls_post = stream_model
                    .decode_step(&mut sess_stream, post_tok)
                    .unwrap();
                assert_logits_and_greedy_parity(
                    &ls_post,
                    &lf_post,
                    v_eff,
                    &format!("{ctx} post_tree_compact_decode"),
                );

                // 3. Wide prefill (`M = 64`) + intra-chunk `ShortConv` checkpoint staging & restore:
                let prompt64: Vec<u32> = (0..64).map(|i| ((i * 11 + 5) % v_eff) as u32).collect();
                let mut ckpt_sess_f = full_model.new_session().unwrap();
                let mut ckpt_sess_s = stream_model.new_session().unwrap();
                ckpt_sess_f.set_checkpoint_holdback_tokens(64);
                ckpt_sess_s.set_checkpoint_holdback_tokens(64);

                let (last_f, ckpts_f) = full_model
                    .forward_visual_last_logit_with_checkpoints(
                        &mut ckpt_sess_f,
                        &prompt64,
                        &[],
                        &[32, 64],
                    )
                    .unwrap();
                let (last_s, ckpts_s) = stream_model
                    .forward_visual_last_logit_with_checkpoints(
                        &mut ckpt_sess_s,
                        &prompt64,
                        &[],
                        &[32, 64],
                    )
                    .unwrap();
                assert_logits_and_greedy_parity(
                    &last_s.read_f32().unwrap(),
                    &last_f.read_f32().unwrap(),
                    v_eff,
                    &format!("{ctx} prefill64_last_logit"),
                );

                // Restore both sessions to the intra-chunk `seq_len = 32` checkpoint and decode!
                let g_pages_f = ckpt_sess_f.export_global_pages(1).unwrap();
                let (l_base_f, l_pages_f) = ckpt_sess_f.export_local_window_pages(32).unwrap();
                let g_pages_s = ckpt_sess_s.export_global_pages(1).unwrap();
                let (l_base_s, l_pages_s) = ckpt_sess_s.export_local_window_pages(32).unwrap();

                let mut restored_f = full_model.new_session().unwrap();
                let mut restored_s = stream_model.new_session().unwrap();
                restored_f
                    .restore_paged_prefix(
                        &full_model,
                        32,
                        &g_pages_f,
                        l_base_f,
                        &l_pages_f,
                        &ckpts_f[0],
                    )
                    .unwrap();
                restored_s
                    .restore_paged_prefix(
                        &stream_model,
                        32,
                        &g_pages_s,
                        l_base_s,
                        &l_pages_s,
                        &ckpts_s[0],
                    )
                    .unwrap();

                let cont_tokens = [7u32, 13, 19];
                let lf_restored = full_model.prefill(&mut restored_f, &cont_tokens).unwrap();
                let ls_restored = stream_model.prefill(&mut restored_s, &cont_tokens).unwrap();
                assert_logits_and_greedy_parity(
                    &ls_restored,
                    &lf_restored,
                    v_eff,
                    &format!("{ctx} restored_ckpt32_continuation"),
                );
            }

            if !force_pread {
                let dummy_pread =
                    AnyIoTransport::Pread(PreadTransport::open(weights.shard_paths()).unwrap());
                let mut st = stream_model.moe_stream.as_ref().unwrap().borrow_mut();
                reused_metal_tx = Some(std::mem::replace(&mut st.transport, dummy_pread));
            }
        }
    }

    #[test]
    fn streamed_moe_fused_and_split_cross_shard_parity_and_residency_caps() {
        if !has_metal_device() {
            return;
        }

        // 1. Fused single-shard (`mod 16 == 9` unaligned) across Q4G64 (Bf16 + Int8), BF16, and F32:
        for (idx, prec) in [
            SyntheticPrecision::Q4G64,
            SyntheticPrecision::Bf16,
            SyntheticPrecision::F32,
        ]
        .into_iter()
        .enumerate()
        {
            let tag = format!("fused-{idx}");
            let dir = write_synthetic_moe_checkpoint(&tag, prec, false, 0x5100 + idx as u64);
            verify_parity_and_budgets_for_checkpoint(&dir, prec, false, false);
            let _ = std::fs::remove_dir_all(&dir);
        }

        // 2. Split `gate_proj`/`up_proj` cross-shard (`mod 16 == 9` unaligned) across Q4G64, BF16,
        //    and F32 — including explicit `PreadTransport` 1-expert host interleave verification!
        for (idx, prec) in [
            SyntheticPrecision::Q4G64,
            SyntheticPrecision::Bf16,
            SyntheticPrecision::F32,
        ]
        .into_iter()
        .enumerate()
        {
            let tag = format!("split-{idx}");
            let dir = write_synthetic_moe_checkpoint(&tag, prec, true, 0x6200 + idx as u64);
            verify_parity_and_budgets_for_checkpoint(&dir, prec, true, false);
            verify_parity_and_budgets_for_checkpoint(&dir, prec, true, true);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn streamed_moe_mid_forward_io_error_releases_all_pins_and_recovers_cleanly() {
        if !has_metal_device() {
            return;
        }

        let dir = write_synthetic_moe_checkpoint(
            "fault-recovery",
            SyntheticPrecision::Q4G64,
            true,
            0x7300,
        );
        let weights = Inkling2Weights::open(&dir).unwrap();
        let total_expert_bytes = weights.total_routed_expert_bytes().unwrap();
        let max_split_bytes = weights.max_split_expert_staging_bytes().unwrap();
        let staging_bytes = MoeSplitStagingBuffer::required_bytes(4, max_split_bytes).unwrap();
        let cap = staging_bytes + total_expert_bytes / 4;

        let kv_cfg = small_kv_config();
        let (mut full_model, _) = Inkling2Model::open_with_options(
            &dir,
            Inkling2OpenOptions::new().with_kv_config(kv_cfg),
        )
        .unwrap();
        let (mut stream_model, _) = Inkling2Model::open_with_options(
            &dir,
            Inkling2OpenOptions::new()
                .with_kv_config(kv_cfg)
                .with_residency_policy(ExpertResidencyPolicy::CappedBytes(cap)),
        )
        .unwrap();
        let v_eff = full_model.config().text.effective_vocab_size();

        // A. Inject mid-forward I/O failure on the 3rd transport batch (after Layers 0 and 1
        //    have already loaded and pinned GPU slots in the same forward pass!).
        stream_model
            .moe_stream
            .as_ref()
            .unwrap()
            .borrow_mut()
            .fault_countdown = Some(2);
        let mut bad_sess = stream_model.new_session().unwrap();
        let err = stream_model
            .prefill(&mut bad_sess, &[1, 5, 9, 13])
            .expect_err("injected mid-forward I/O fault must fail");
        assert!(
            matches!(err, ModelError::Io(_)),
            "expected ModelError::Io, got {err}"
        );
        assert_eq!(
            total_pinned_slots(&stream_model),
            0,
            "all layer slot pins must be released after mid-forward IoError drain"
        );
        assert_eq!(
            bad_sess.seq_len(),
            0,
            "failed forward must not advance session seq_len"
        );

        // B. Also inject a mid-forward I/O fault inside `forward_trees_with` (after Layer 0
        //    pinned GPU slots), verify zero leaked pins, and confirm subsequent requests on the
        //    SAME `MetalIoTransport` `stream_model` match `FullResident` 100%!
        stream_model
            .moe_stream
            .as_ref()
            .unwrap()
            .borrow_mut()
            .fault_countdown = Some(1);
        let mut bad_tree_sess = stream_model
            .new_session_with_spec_capacity(SCONV_TREE_SPEC_CAPACITY)
            .unwrap();
        let tree_err = {
            let mut tree_lane = [Inkling2TreeLane {
                session: &mut bad_tree_sess,
                tokens: &[2, 4, 6],
                parent: &[-1, 0, 0],
            }];
            stream_model
                .forward_trees_with(&mut tree_lane, |_, _| Ok(()))
                .expect_err("injected tree I/O fault must fail")
        };
        assert!(
            matches!(tree_err, ModelError::Io(_)),
            "expected ModelError::Io on tree fault, got {tree_err}"
        );
        assert_eq!(
            total_pinned_slots(&stream_model),
            0,
            "forward_trees_with error exit must release all pins"
        );

        let prompt: Vec<u32> = (0..24).map(|i| ((i * 5 + 2) % v_eff) as u32).collect();
        let mut sess_f = full_model.new_session().unwrap();
        let mut sess_s = stream_model.new_session().unwrap();
        let lf = full_model.prefill(&mut sess_f, &prompt).unwrap();
        let ls = stream_model.prefill(&mut sess_s, &prompt).unwrap();
        assert_logits_and_greedy_parity(&ls, &lf, v_eff, "post_metal_fault_recovery_prefill");

        let tok = argmax(&lf[23 * v_eff..24 * v_eff]);
        let df = full_model.decode_step(&mut sess_f, tok).unwrap();
        let ds = stream_model.decode_step(&mut sess_s, tok).unwrap();
        assert_logits_and_greedy_parity(&ds, &df, v_eff, "post_metal_fault_recovery_decode");
        assert_eq!(total_pinned_slots(&stream_model), 0);

        // C. Inject a real OS truncated-shard error on disk (`File::set_len(64)`) against
        //    `PreadTransport`, verify `ModelError::Io` + zero leaked pins, restore the shard
        //    bytes in place, and verify 100.0% parity on the subsequent request!
        let (mut pread_model, _) = Inkling2Model::open_with_options(
            &dir,
            Inkling2OpenOptions::new()
                .with_kv_config(kv_cfg)
                .with_residency_policy(ExpertResidencyPolicy::CappedBytes(cap))
                .with_pread_transport(true),
        )
        .unwrap();

        let shard1_path = dir.join("model-00002-of-00002.safetensors");
        let saved_shard1 = std::fs::read(&shard1_path).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&shard1_path)
            .unwrap()
            .set_len(64)
            .unwrap();

        let mut trunc_tree_sess = pread_model
            .new_session_with_spec_capacity(SCONV_TREE_SPEC_CAPACITY)
            .unwrap();
        let trunc_err = {
            let mut tree_lane = [Inkling2TreeLane {
                session: &mut trunc_tree_sess,
                tokens: &[2, 4, 6],
                parent: &[-1, 0, 0],
            }];
            pread_model
                .forward_trees_with(&mut tree_lane, |_, _| Ok(()))
                .expect_err("truncated shard must fail with IoError")
        };
        assert!(
            matches!(trunc_err, ModelError::Io(_)),
            "expected ModelError::Io on truncated shard, got {trunc_err}"
        );
        assert_eq!(
            total_pinned_slots(&pread_model),
            0,
            "PreadTransport truncated-shard error exit must release all pins"
        );

        {
            use std::io::{Seek, SeekFrom, Write};
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .open(&shard1_path)
                .unwrap();
            f.seek(SeekFrom::Start(0)).unwrap();
            f.write_all(&saved_shard1).unwrap();
            f.sync_all().unwrap();
        }

        let mut sess_p = pread_model.new_session().unwrap();
        let lp = pread_model.prefill(&mut sess_p, &prompt).unwrap();
        assert_logits_and_greedy_parity(&lp, &lf, v_eff, "post_pread_trunc_recovery_prefill");
        let dp = pread_model.decode_step(&mut sess_p, tok).unwrap();
        assert_logits_and_greedy_parity(&dp, &df, v_eff, "post_pread_trunc_recovery_decode");
        assert_eq!(total_pinned_slots(&pread_model), 0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn streamed_moe_expert_hotset_prewarm_parity_and_fault_rollback() {
        if !has_metal_device() {
            return;
        }

        for &(is_split, force_pread) in &[(false, false), (true, false), (true, true)] {
            let tag = format!("hotset-split{is_split}-pread{force_pread}");
            let dir =
                write_synthetic_moe_checkpoint(&tag, SyntheticPrecision::Q4G64, is_split, 0x8400);
            let weights = Inkling2Weights::open(&dir).unwrap();
            let total_expert_bytes = weights.total_routed_expert_bytes().unwrap();
            let max_split_bytes = weights.max_split_expert_staging_bytes().unwrap();
            let staging_bytes = if is_split {
                MoeSplitStagingBuffer::required_bytes(4, max_split_bytes).unwrap()
            } else {
                0
            };
            let cap = staging_bytes + total_expert_bytes / 2;
            let kv_cfg = small_kv_config();

            let (mut full_model, _) = Inkling2Model::open_with_options(
                &dir,
                Inkling2OpenOptions::new()
                    .with_kv_config(kv_cfg)
                    .with_residency_policy(ExpertResidencyPolicy::ForceResident),
            )
            .unwrap();
            assert!(!full_model.is_expert_streamed());
            assert!(full_model.expert_hotset_geometry().is_none());
            assert_eq!(full_model.expert_hotset_routed_tokens(), 0);
            assert!(full_model.export_expert_hotset("digest-1", 1).is_none());

            // 1. Warm a streamed model on a prompt + decode workload and export its hotset profile.
            let (mut warm_model, _) = Inkling2Model::open_with_options(
                &dir,
                Inkling2OpenOptions::new()
                    .with_kv_config(kv_cfg)
                    .with_residency_policy(ExpertResidencyPolicy::CappedBytes(cap))
                    .with_pread_transport(force_pread),
            )
            .unwrap();
            assert!(warm_model.is_expert_streamed());
            let (num_layers, num_experts) = warm_model
                .expert_hotset_geometry()
                .expect("streamed geometry");
            assert_eq!(num_layers, full_model.config().text.num_hidden_layers);
            assert_eq!(num_experts, full_model.router_config.num_experts);

            let v_eff = full_model.config().text.effective_vocab_size();
            let prompt: Vec<u32> = (0..16).map(|i| ((i * 7 + 3) % v_eff) as u32).collect();
            let mut warm_sess = warm_model.new_session().unwrap();
            let warm_logits = warm_model.prefill(&mut warm_sess, &prompt).unwrap();
            let first_tok = argmax(&warm_logits[15 * v_eff..16 * v_eff]);
            let _ = warm_model.decode_step(&mut warm_sess, first_tok).unwrap();
            assert_eq!(warm_model.expert_hotset_routed_tokens(), 17);
            assert!(warm_model.export_expert_hotset("digest-1", 100).is_none());

            let profile = warm_model
                .export_expert_hotset("digest-1", 16)
                .expect("hotset profile exported once threshold met");
            assert_eq!(profile.version, super::EXPERT_HOTSET_VERSION);
            assert!(
                profile
                    .layers
                    .iter()
                    .all(|lh| lh.sorted_mass.len() == num_experts),
                "Hotset v2 must persist full-length sorted_mass per layer"
            );
            let profile_path = dir.join(super::EXPERT_HOTSET_FILENAME);
            profile.save_atomic(&profile_path).unwrap();
            let loaded_profile = super::ExpertHotsetProfile::load_validated(
                &profile_path,
                "digest-1",
                num_layers,
                num_experts,
            )
            .expect("validated hotset roundtrip");

            // 2. Open a fresh streamed model, prewarm from the saved profile, and verify:
            //    - All prewarmed slots sit in Probation (NOT Protected) with 0 pins.
            //    - 100.0% bit-exact greedy parity vs FullResident on prefill + multi-step decode!
            let (mut prewarmed_model, _) = Inkling2Model::open_with_options(
                &dir,
                Inkling2OpenOptions::new()
                    .with_kv_config(kv_cfg)
                    .with_residency_policy(ExpertResidencyPolicy::CappedBytes(cap))
                    .with_pread_transport(force_pread),
            )
            .unwrap();
            let prewarmed_count = prewarmed_model.prewarm_expert_hotset(&loaded_profile);
            assert!(prewarmed_count > 0, "expected prewarmed experts for {tag}");
            assert_eq!(total_pinned_slots(&prewarmed_model), 0);
            {
                let st = prewarmed_model.moe_stream.as_ref().unwrap().borrow();
                for cache in &st.caches {
                    for eid in 0..cache.num_experts() as u32 {
                        assert!(
                            !cache.is_protected(eid),
                            "prewarmed expert {eid} must start in Probation, not Protected"
                        );
                    }
                }
            }

            let mut sess_f = full_model.new_session().unwrap();
            let mut sess_p = prewarmed_model.new_session().unwrap();
            let lf = full_model.prefill(&mut sess_f, &prompt).unwrap();
            let lp = prewarmed_model.prefill(&mut sess_p, &prompt).unwrap();
            assert_logits_and_greedy_parity(&lp, &lf, v_eff, &format!("{tag} prewarmed_prefill"));

            let mut tok = argmax(&lf[15 * v_eff..16 * v_eff]);
            for step in 0..4 {
                let df = full_model.decode_step(&mut sess_f, tok).unwrap();
                let dp = prewarmed_model.decode_step(&mut sess_p, tok).unwrap();
                assert_logits_and_greedy_parity(
                    &dp,
                    &df,
                    v_eff,
                    &format!("{tag} prewarmed_decode_step{step}"),
                );
                tok = argmax(&df);
            }
            assert_eq!(total_pinned_slots(&prewarmed_model), 0);

            // 3. Inject an I/O fault during prewarm and verify failing layer rolls back cleanly
            //    with zero dangling uninitialized slots and 100% parity on subsequent forward!
            if is_split && !force_pread {
                let (mut fault_model, _) = Inkling2Model::open_with_options(
                    &dir,
                    Inkling2OpenOptions::new()
                        .with_kv_config(kv_cfg)
                        .with_residency_policy(ExpertResidencyPolicy::CappedBytes(cap)),
                )
                .unwrap();
                fault_model
                    .moe_stream
                    .as_ref()
                    .unwrap()
                    .borrow_mut()
                    .fault_countdown = Some(0);
                let _ = fault_model.prewarm_expert_hotset(&loaded_profile);
                assert_eq!(
                    fault_model.moe_stream.as_ref().unwrap().borrow().caches[0].resident_count(),
                    0,
                    "failed prewarm layer 0 must roll back to 0 resident slots"
                );
                let mut sess_fault = fault_model.new_session().unwrap();
                let lf2 = fault_model.prefill(&mut sess_fault, &prompt).unwrap();
                assert_logits_and_greedy_parity(&lf2, &lf, v_eff, "post_prewarm_fault_prefill");
            }

            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn hot_global_pages_scales_with_prefix_budget_and_context() {
        // Inkling-2-Mini Int8 global page slot = 8 visits x 32 tokens x 2112 B = 540,672 B.
        let slot_bytes = 540_672usize;
        let gib = 1024usize * 1024 * 1024;

        // Zero budget or zero global visits -> 0 pages.
        assert_eq!(super::compute_hot_global_pages(8, 0, slot_bytes, 4096), 0);
        assert_eq!(
            super::compute_hot_global_pages(0, 6 * gib, slot_bytes, 4096),
            0
        );

        // Long context (131K = 4096 pages) with 6 GiB prefix budget -> scales up to ~5958 pages
        // (up to `2 * base_ctx_pages = 8192` so two concurrent/branching 100K sessions stay hot).
        let long_6g = super::compute_hot_global_pages(8, 6 * gib, slot_bytes, 4096);
        assert!(
            (5800..=6100).contains(&long_6g),
            "expected ~5958 pages for 6 GiB budget, got {long_6g}"
        );
        let long_10g = super::compute_hot_global_pages(8, 10 * gib, slot_bytes, 4096);
        assert_eq!(long_10g, 8192);

        // Long context (131K) with 1.5 GiB prefix budget -> ~1489 extra pages (~768 MiB).
        let long_1_5g = super::compute_hot_global_pages(8, (3 * gib) / 2, slot_bytes, 4096);
        assert!(
            (1400..=1600).contains(&long_1_5g),
            "expected ~1489 pages for 1.5 GiB budget, got {long_1_5g}"
        );

        // Short context (4K = 128 pages) stays compact (clamped to base_ctx_pages = 128).
        let short_4k = super::compute_hot_global_pages(8, (3 * gib) / 2, slot_bytes, 128);
        assert_eq!(short_4k, 128);
    }

    #[test]
    fn gpu_forward_tree_batched_from_gpu_tree_with_matches_cpu_tree_and_fused_compaction() {
        use super::{
            Inkling2GpuTreeBuffers, Inkling2GpuTreeCompaction, Inkling2GpuTreeLane,
            Inkling2TreeCompaction,
        };
        use metal::kv_pool::KvFormat;
        use metal::nn::draft_select_tree::DRAFT_SELECT_MAX_WIDTH;
        use serde_json::json;

        struct MiniWriter {
            meta: serde_json::Map<String, serde_json::Value>,
            payload: Vec<u8>,
        }
        impl MiniWriter {
            fn new() -> Self {
                Self {
                    meta: serde_json::Map::new(),
                    payload: Vec::new(),
                }
            }
            fn add_bf16(&mut self, name: &str, shape: &[usize], seed: u64, scale: f32) {
                let n: usize = shape.iter().product();
                let start = self.payload.len();
                let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                for _ in 0..n {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    let u = ((s >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
                    let v = (u * 2.0 - 1.0) * scale;
                    let bits = ((v.to_bits().wrapping_add(0x7FFF)) >> 16) as u16;
                    self.payload.extend_from_slice(&bits.to_le_bytes());
                }
                let end = self.payload.len();
                self.meta.insert(
                    name.to_owned(),
                    json!({ "dtype": "BF16", "shape": shape, "data_offsets": [start, end] }),
                );
            }
            fn add_f32_const(&mut self, name: &str, shape: &[usize], val: f32) {
                let n: usize = shape.iter().product();
                let start = self.payload.len();
                for _ in 0..n {
                    self.payload.extend_from_slice(&val.to_le_bytes());
                }
                let end = self.payload.len();
                self.meta.insert(
                    name.to_owned(),
                    json!({ "dtype": "F32", "shape": shape, "data_offsets": [start, end] }),
                );
            }
            fn add_norm(&mut self, name: &str, d: usize) {
                self.add_f32_const(name, &[d], 1.0);
            }
            fn save(&self, path: &std::path::Path) {
                let hdr =
                    serde_json::to_vec(&serde_json::Value::Object(self.meta.clone())).unwrap();
                let mut out = (hdr.len() as u64).to_le_bytes().to_vec();
                out.extend_from_slice(&hdr);
                out.extend_from_slice(&self.payload);
                std::fs::write(path, out).unwrap();
            }
        }

        let dir = std::env::temp_dir().join(format!(
            "genie-inkling2-gpu-tree-1sync-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let d = 128usize;
        let h_q = 2usize;
        let h_kv = 1usize;
        let hd = 128usize;
        let q_dim = h_q * hd;
        let kv_dim = h_kv * hd;
        let d_rel = 16usize;
        let r_dim = h_q * d_rel;
        let vocab_pad = 64usize;
        let vocab_eff = 52usize;
        let num_layers = 4usize;

        let cfg = json!({
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "eos_token_id": 51,
            "text_config": {
                "model_type": "inkling2_loop_text",
                "model_max_length": 256,
                "hidden_size": d,
                "num_hidden_layers": num_layers,
                "vocab_size": vocab_pad,
                "unpadded_vocab_size": vocab_eff,
                "num_attention_heads": h_q,
                "num_key_value_heads": h_kv,
                "head_dim": hd,
                "d_rel": d_rel,
                "rel_extent": 16,
                "log_scaling_n_floor": 2,
                "log_scaling_alpha": 0.12,
                "rms_norm_eps": 1e-6,
                "qk_l2_clip_threshold": 22.627416997969522,
                "rel_l2_clip_threshold": 8.0,
                "local_layer_ids": [0, 2],
                "sconv_kernel_size": 4,
                "final_logit_softcapping": 30.0,
                "sliding_window_size": 16,
                "n_layers_per_attn_res_block": 2,
                "attn_res_normalize_values": true,
                "n_routed_experts": 4,
                "num_experts_per_tok": 2,
                "intermediate_size": 64,
                "mlp_gate_softcap": 4.0,
                "mlp_up_softcap": 25.0,
                "route_scale": 8.0,
                "use_gate_bias": true,
                "loop_config": {
                    "core_start": 1,
                    "core_end": 3,
                    "num_passes": 2,
                    "gate_rank": 16,
                    "is_varloop": false
                }
            }
        });
        std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();

        let mut sw = MiniWriter::new();
        sw.add_bf16(
            "model.language_model.embed_tokens.weight",
            &[vocab_pad, d],
            10,
            0.3,
        );
        sw.add_norm("model.language_model.embed_norm.weight", d);
        sw.add_norm("model.language_model.norm.weight", d);
        sw.add_bf16("lm_head.weight", &[vocab_pad, d], 20, 0.3);
        sw.add_f32_const("model.language_model.final_input.query", &[d], 0.1);
        sw.add_f32_const("model.language_model.message_input.query", &[2, 4, d], 0.1);
        for l in 0..num_layers {
            let p = format!("model.language_model.layers.{l}");
            let is_local = l == 0 || l == 2;
            if is_local {
                sw.add_norm(&format!("{p}.input_layernorm.weight"), d);
                if l > 0 {
                    sw.add_f32_const(&format!("{p}.attention_input.query"), &[d], 0.1);
                }
                sw.add_bf16(
                    &format!("{p}.self_attn.k_sconv.conv1d.weight"),
                    &[kv_dim, 4, 1],
                    30 + l as u64,
                    0.2,
                );
                sw.add_bf16(
                    &format!("{p}.self_attn.v_sconv.conv1d.weight"),
                    &[kv_dim, 4, 1],
                    40 + l as u64,
                    0.2,
                );
            } else {
                sw.add_norm(&format!("{p}.q_input_layernorm.weight"), d);
                sw.add_norm(&format!("{p}.k_input_layernorm.weight"), d);
                sw.add_norm(&format!("{p}.v_input_layernorm.weight"), d);
                sw.add_f32_const(&format!("{p}.attention_input.query"), &[3, d], 0.1);
                sw.add_bf16(
                    &format!("{p}.self_attn.k_sconv.static_weight"),
                    &[4, kv_dim],
                    50 + l as u64,
                    0.2,
                );
                sw.add_bf16(
                    &format!("{p}.self_attn.v_sconv.static_weight"),
                    &[4, kv_dim],
                    60 + l as u64,
                    0.2,
                );
                sw.add_bf16(
                    &format!("{p}.self_attn.k_sconv.weight_proj.weight"),
                    &[4 * h_kv, d],
                    70 + l as u64,
                    0.2,
                );
                sw.add_bf16(
                    &format!("{p}.self_attn.v_sconv.weight_proj.weight"),
                    &[4 * h_kv, d],
                    80 + l as u64,
                    0.2,
                );
            }
            sw.add_f32_const(&format!("{p}.mlp_input.query"), &[d], 0.1);
            sw.add_bf16(
                &format!("{p}.self_attn.q_proj.weight"),
                &[q_dim, d],
                100 + l as u64,
                0.2,
            );
            sw.add_bf16(
                &format!("{p}.self_attn.k_proj.weight"),
                &[kv_dim, d],
                110 + l as u64,
                0.2,
            );
            sw.add_bf16(
                &format!("{p}.self_attn.v_proj.weight"),
                &[kv_dim, d],
                120 + l as u64,
                0.2,
            );
            sw.add_bf16(
                &format!("{p}.self_attn.r_proj.weight"),
                &[r_dim, d],
                130 + l as u64,
                0.2,
            );
            sw.add_bf16(
                &format!("{p}.self_attn.sink_proj.weight"),
                &[h_q, d],
                140 + l as u64,
                0.2,
            );
            sw.add_bf16(
                &format!("{p}.self_attn.gate_proj.weight"),
                &[q_dim, d],
                150 + l as u64,
                0.2,
            );
            sw.add_bf16(
                &format!("{p}.self_attn.o_proj.weight"),
                &[d, q_dim],
                160 + l as u64,
                0.2,
            );
            sw.add_f32_const(&format!("{p}.self_attn.q_l2_clip.scale"), &[q_dim], 1.0);
            sw.add_f32_const(&format!("{p}.self_attn.rel_l2_clip.scale"), &[r_dim], 1.0);
            sw.add_bf16(
                &format!("{p}.self_attn.rel_logits_proj.proj"),
                &[d_rel, 16],
                170 + l as u64,
                0.2,
            );
            sw.add_bf16(
                &format!("{p}.post_attention_convolution.conv1d.weight"),
                &[d, 4, 1],
                180 + l as u64,
                0.2,
            );
            sw.add_bf16(
                &format!("{p}.post_mlp_convolution.conv1d.weight"),
                &[d, 4, 1],
                190 + l as u64,
                0.2,
            );
            sw.add_norm(&format!("{p}.post_attention_layernorm.weight"), d);
            sw.add_bf16(
                &format!("{p}.mlp.gate.weight"),
                &[4, d],
                200 + l as u64,
                0.2,
            );
            sw.add_f32_const(&format!("{p}.mlp.gate.e_score_correction_bias"), &[4], 0.0);
            sw.add_bf16(
                &format!("{p}.mlp.experts.gate_up_proj.weight"),
                &[4, 128, d],
                210 + l as u64,
                0.2,
            );
            sw.add_bf16(
                &format!("{p}.mlp.experts.down_proj.weight"),
                &[4, d, 64],
                220 + l as u64,
                0.2,
            );
            if (1..3).contains(&l) {
                for role in [
                    "q_message_gate",
                    "k_message_gate",
                    "v_message_gate",
                    "mlp_message_gate",
                ] {
                    sw.add_bf16(
                        &format!("{p}.{role}.down_proj.weight"),
                        &[16, 2 * d],
                        230 + l as u64,
                        0.2,
                    );
                    sw.add_bf16(
                        &format!("{p}.{role}.forget_gate_proj.weight"),
                        &[d, 16],
                        240 + l as u64,
                        0.2,
                    );
                    sw.add_bf16(
                        &format!("{p}.{role}.message_gate_proj.weight"),
                        &[d, 16],
                        250 + l as u64,
                        0.2,
                    );
                }
            }
        }
        sw.save(&dir.join("model.safetensors"));

        let kv_cfg = Inkling2KvConfig {
            kv_format: KvFormat::Int8,
            page_size: 32,
            context_limit: 128,
            max_concurrency: 4,
            global_pages: Some(32),
            local_pages: Some(32),
            prefix_hot_bytes: 0,
        };
        let Ok((mut model, _)) = Inkling2Model::open_with_options(
            &dir,
            Inkling2OpenOptions::new().with_kv_config(kv_cfg),
        ) else {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        if !model.device().supports_pack_relpos_gpu_tree_inputs() {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        model.configure_capture(&[0, 3, 6], 64).unwrap();

        let mut ref_s0 = model.new_session_with_spec_capacity(36).unwrap();
        let mut ref_s1 = model.new_session_with_spec_capacity(36).unwrap();
        let mut gpu_s0 = model.new_session_with_spec_capacity(36).unwrap();
        let mut gpu_s1 = model.new_session_with_spec_capacity(36).unwrap();
        assert!(gpu_s0.has_sconv_arena() && gpu_s1.has_sconv_arena());

        let p0 = [1u32, 2, 3, 4, 5, 6];
        let p1 = [10u32, 11, 12, 13, 14, 15, 16, 17];
        let _ = model.prefill(&mut ref_s0, &p0).unwrap();
        let _ = model.prefill(&mut ref_s1, &p1).unwrap();
        let _ = model.prefill(&mut gpu_s0, &p0).unwrap();
        let _ = model.prefill(&mut gpu_s1, &p1).unwrap();

        // Round 1: identical 2-lane branching verify followed by NON-CONTIGUOUS acceptances
        // (`[0, 3, 5]` on lane 0, `[0, 2, 4]` on lane 1).
        let r1_toks0 = [7u32, 8, 9, 10, 11, 12, 13];
        let r1_par0 = [-1i32, 0, 1, 0, 3, 3, 1];
        let r1_toks1 = [18u32, 19, 20, 21, 22, 23];
        let r1_par1 = [-1i32, 0, 0, 1, 2, 2];

        let ref_snap0 = ref_s0.snapshot_for_draft(r1_toks0.len());
        let ref_snap1 = ref_s1.snapshot_for_draft(r1_toks1.len());
        model
            .forward_trees_with(
                &mut [
                    Inkling2TreeLane {
                        session: &mut ref_s0,
                        tokens: &r1_toks0,
                        parent: &r1_par0,
                    },
                    Inkling2TreeLane {
                        session: &mut ref_s1,
                        tokens: &r1_toks1,
                        parent: &r1_par1,
                    },
                ],
                |_, _| Ok(()),
            )
            .unwrap();
        let gpu_snap0 = gpu_s0.snapshot_for_draft(r1_toks0.len());
        let gpu_snap1 = gpu_s1.snapshot_for_draft(r1_toks1.len());
        model
            .forward_trees_with(
                &mut [
                    Inkling2TreeLane {
                        session: &mut gpu_s0,
                        tokens: &r1_toks0,
                        parent: &r1_par0,
                    },
                    Inkling2TreeLane {
                        session: &mut gpu_s1,
                        tokens: &r1_toks1,
                        parent: &r1_par1,
                    },
                ],
                |_, _| Ok(()),
            )
            .unwrap();

        let acc0 = [0usize, 3, 5];
        let acc1 = [0usize, 2, 4];

        // Reference path: explicit compact_accepted_trees + forward_trees_with (2 syncs).
        model
            .compact_accepted_trees(&mut [
                Inkling2TreeCompaction {
                    session: &mut ref_s0,
                    snapshot: &ref_snap0,
                    accepted_rows: &acc0,
                    capture_row_offset: 0,
                },
                Inkling2TreeCompaction {
                    session: &mut ref_s1,
                    snapshot: &ref_snap1,
                    accepted_rows: &acc1,
                    capture_row_offset: r1_toks0.len(),
                },
            ])
            .unwrap();

        let r2_toks0 = [20u32, 21, 22, 23, 24]; // actual_w = 5 (< fixed_w = 16!)
        let r2_par0 = [-1i32, 0, 1, 0, 3];
        let r2_toks1 = [30u32, 31, 32, 33, 34, 35, 36]; // actual_w = 7 (< fixed_w = 12!)
        let r2_par1 = [-1i32, 0, 1, 2, 0, 4, 1];
        model
            .forward_trees_with(
                &mut [
                    Inkling2TreeLane {
                        session: &mut ref_s0,
                        tokens: &r2_toks0,
                        parent: &r2_par0,
                    },
                    Inkling2TreeLane {
                        session: &mut ref_s1,
                        tokens: &r2_toks1,
                        parent: &r2_par1,
                    },
                ],
                |_, _| Ok(()),
            )
            .unwrap();
        let ref_logits = model
            .logits_buffer_rows(r2_toks0.len() + r2_toks1.len())
            .unwrap()
            .read_f32()
            .unwrap();

        // 1-sync path: fused compaction + before_verify + padded GPU tree (fixed_w = 16, 12) in ONE CB!
        let mut vt = [0u32; 2 * DRAFT_SELECT_MAX_WIDTH];
        let mut vp = [-1i32; 2 * DRAFT_SELECT_MAX_WIDTH];
        let mut vd = [0u32; 2 * DRAFT_SELECT_MAX_WIDTH];
        let mut vm = [0u32; 2 * DRAFT_SELECT_MAX_WIDTH];
        let vw = [r2_toks0.len() as u32, r2_toks1.len() as u32];
        for (li, &(toks, pars)) in [(&r2_toks0[..], &r2_par0[..]), (&r2_toks1[..], &r2_par1[..])]
            .iter()
            .enumerate()
        {
            let mut dep = vec![0u32; toks.len()];
            let mut msk = vec![0u32; toks.len()];
            msk[0] = 1;
            for r in 1..toks.len() {
                let p = pars[r] as usize;
                dep[r] = dep[p] + 1;
                msk[r] = msk[p] | (1u32 << r);
            }
            for r in 0..toks.len() {
                let idx = li * DRAFT_SELECT_MAX_WIDTH + r;
                vt[idx] = toks[r];
                vp[idx] = pars[r];
                vd[idx] = dep[r];
                vm[idx] = msk[r];
            }
        }
        let dev = model.device();
        let mut vt_buf = dev.buffer(vt.len() * 4).unwrap();
        let mut vp_buf = dev.buffer(vp.len() * 4).unwrap();
        let mut vd_buf = dev.buffer(vd.len() * 4).unwrap();
        let mut vm_buf = dev.buffer(vm.len() * 4).unwrap();
        let mut vw_buf = dev.buffer(vw.len() * 4).unwrap();
        vt_buf.write_u32(&vt).unwrap();
        let vp_u32: Vec<u32> = vp.iter().map(|&x| x as u32).collect();
        vp_buf.write_u32(&vp_u32).unwrap();
        vd_buf.write_u32(&vd).unwrap();
        vm_buf.write_u32(&vm).unwrap();
        vw_buf.write_u32(&vw).unwrap();

        let mut gpu_exact_s0 = model.new_session_with_spec_capacity(36).unwrap();
        let mut gpu_exact_s1 = model.new_session_with_spec_capacity(36).unwrap();
        let _ = model.prefill(&mut gpu_exact_s0, &p0).unwrap();
        let _ = model.prefill(&mut gpu_exact_s1, &p1).unwrap();
        let gpu_exact_snap0 = gpu_exact_s0.snapshot_for_draft(r1_toks0.len());
        let gpu_exact_snap1 = gpu_exact_s1.snapshot_for_draft(r1_toks1.len());
        model
            .forward_trees_with(
                &mut [
                    Inkling2TreeLane {
                        session: &mut gpu_exact_s0,
                        tokens: &r1_toks0,
                        parent: &r1_par0,
                    },
                    Inkling2TreeLane {
                        session: &mut gpu_exact_s1,
                        tokens: &r1_toks1,
                        parent: &r1_par1,
                    },
                ],
                |_, _| Ok(()),
            )
            .unwrap();

        let exact_snaps = model
            .forward_tree_batched_from_gpu_tree_with(
                &mut [
                    Inkling2GpuTreeLane {
                        session: &mut gpu_exact_s0,
                        width: r2_toks0.len(),
                        pending_compaction: Some(Inkling2GpuTreeCompaction {
                            snapshot: &gpu_exact_snap0,
                            accepted_rows: &acc0,
                            capture_row_offset: 0,
                        }),
                    },
                    Inkling2GpuTreeLane {
                        session: &mut gpu_exact_s1,
                        width: r2_toks1.len(),
                        pending_compaction: Some(Inkling2GpuTreeCompaction {
                            snapshot: &gpu_exact_snap1,
                            accepted_rows: &acc1,
                            capture_row_offset: r1_toks0.len(),
                        }),
                    },
                ],
                Inkling2GpuTreeBuffers {
                    verify_tokens: &vt_buf,
                    verify_parent: &vp_buf,
                    verify_depths: &vd_buf,
                    verify_anc_masks: &vm_buf,
                    verify_width: &vw_buf,
                },
                |_enc, _vocab, _cap| Ok(()),
                |_enc, _logits| Ok(()),
            )
            .unwrap();
        assert_eq!(exact_snaps[0].seq_len(), p0.len() + acc0.len());
        assert_eq!(exact_snaps[1].seq_len(), p1.len() + acc1.len());
        let exact_logits = model
            .logits_buffer_rows(r2_toks0.len() + r2_toks1.len())
            .unwrap()
            .read_f32()
            .unwrap();
        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()))
        };
        let exact_diff = max_diff(&ref_logits, &exact_logits);
        assert_eq!(
            exact_diff, 0.0,
            "same-width 1-sync fused compaction + GPU tree forward must be bit-identical to 2-sync CPU tree (diff={exact_diff:.6})"
        );

        let fixed_w0 = 16usize;
        let fixed_w1 = 12usize;
        let mut before_called = false;
        let mut after_called = false;
        let gpu_snaps = model
            .forward_tree_batched_from_gpu_tree_with(
                &mut [
                    Inkling2GpuTreeLane {
                        session: &mut gpu_s0,
                        width: fixed_w0,
                        pending_compaction: Some(Inkling2GpuTreeCompaction {
                            snapshot: &gpu_snap0,
                            accepted_rows: &acc0,
                            capture_row_offset: 0,
                        }),
                    },
                    Inkling2GpuTreeLane {
                        session: &mut gpu_s1,
                        width: fixed_w1,
                        pending_compaction: Some(Inkling2GpuTreeCompaction {
                            snapshot: &gpu_snap1,
                            accepted_rows: &acc1,
                            capture_row_offset: r1_toks0.len(),
                        }),
                    },
                ],
                Inkling2GpuTreeBuffers {
                    verify_tokens: &vt_buf,
                    verify_parent: &vp_buf,
                    verify_depths: &vd_buf,
                    verify_anc_masks: &vm_buf,
                    verify_width: &vw_buf,
                },
                |_enc, _vocab, cap| {
                    before_called = true;
                    assert!(cap.is_some());
                    Ok(())
                },
                |_enc, logits| {
                    after_called = true;
                    assert!(logits.len() >= (fixed_w0 + fixed_w1) * vocab_eff * 4);
                    Ok(())
                },
            )
            .unwrap();
        assert!(before_called && after_called);
        assert_eq!(gpu_snaps[0].seq_len(), p0.len() + acc0.len());
        assert_eq!(gpu_snaps[1].seq_len(), p1.len() + acc1.len());
        assert_eq!(gpu_s0.seq_len(), p0.len() + acc0.len() + fixed_w0);
        assert_eq!(gpu_s1.seq_len(), p1.len() + acc1.len() + fixed_w1);

        let gpu_logits = model
            .logits_buffer_rows(fixed_w0 + fixed_w1)
            .unwrap()
            .read_f32()
            .unwrap();

        let d0 = max_diff(
            &ref_logits[..r2_toks0.len() * vocab_eff],
            &gpu_logits[..r2_toks0.len() * vocab_eff],
        );
        let d1 = max_diff(
            &ref_logits[r2_toks0.len() * vocab_eff..(r2_toks0.len() + r2_toks1.len()) * vocab_eff],
            &gpu_logits[fixed_w0 * vocab_eff..(fixed_w0 + r2_toks1.len()) * vocab_eff],
        );
        // Padded batch (`total_rows = 28`) routes across the `M <= 16` -> `M > 16` BF16 TensorOps
        // tile boundary relative to `total_rows = 12`; verify tight FP16/BF16 tolerance + exact argmax.
        assert!(
            d0 <= 2.5e-2 && d1 <= 2.5e-2,
            "padded 1-sync GPU tree logits drifted from 2-sync CPU tree (d0={d0:.6}, d1={d1:.6})"
        );
        let argmax = |row: &[f32]| -> usize {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(idx, _)| idx)
        };
        for r in 0..r2_toks0.len() {
            assert_eq!(
                argmax(&ref_logits[r * vocab_eff..(r + 1) * vocab_eff]),
                argmax(&gpu_logits[r * vocab_eff..(r + 1) * vocab_eff]),
                "lane 0 padded row {r} argmax mismatch"
            );
        }
        for r in 0..r2_toks1.len() {
            let ref_off = (r2_toks0.len() + r) * vocab_eff;
            let gpu_off = (fixed_w0 + r) * vocab_eff;
            assert_eq!(
                argmax(&ref_logits[ref_off..ref_off + vocab_eff]),
                argmax(&gpu_logits[gpu_off..gpu_off + vocab_eff]),
                "lane 1 padded row {r} argmax mismatch"
            );
        }

        // Rewind padded tails back to accepted prefix and verify next-token decode parity!
        ref_s0
            .rewind_keep(&ref_s0.snapshot_for_draft(0), 0)
            .unwrap();
        gpu_s0.rewind_keep(&gpu_snaps[0], r2_toks0.len()).unwrap();
        gpu_s1.rewind_keep(&gpu_snaps[1], r2_toks1.len()).unwrap();
        assert_eq!(gpu_s0.seq_len(), ref_s0.seq_len());
        assert_eq!(gpu_s1.seq_len(), ref_s1.seq_len());
        let next_ref = model.decode_step(&mut ref_s0, 42).unwrap();
        let next_gpu = model.decode_step(&mut gpu_s0, 42).unwrap();
        let d_next = max_diff(&next_ref, &next_gpu);
        assert!(
            d_next <= 2.5e-2,
            "post-rewind decode drifted after 1-sync fused compaction (d_next={d_next:.6})"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod attribution_bench {
    use std::path::PathBuf;
    use std::sync::Arc;

    use metal::attribution::{self, ForwardKind, Instrument, Setting, Split};
    use metal::kv_pool::{KvFormat, KvPoolLayout};
    use metal::nn::loop_ops::required_loop_ops_kernels;
    use metal::nn::{ActivationFormat, Buffer, Device, Encoder, GpuError};

    use super::{
        Inkling2BatchLane, Inkling2GpuSession, Inkling2KvConfig, Inkling2Model,
        Inkling2OpenOptions, Inkling2TreeLane, InklingTokenInput, LaneExecSpec, LogitMode,
    };

    fn has_metal_device() -> bool {
        let req = required_loop_ops_kernels();
        Device::open(&req).is_ok()
    }

    fn build_realistic_int8_page(layout: KvPoolLayout, seed: u64) -> Vec<u8> {
        let mut page = vec![0u8; layout.slot_bytes()];
        let kv_dim = layout.kv_heads * layout.head_dim;
        let mut state = seed | 1;
        let mut next_u32 = || -> u32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as u32
        };
        for layer in 0..layout.num_attn_layers {
            let k_off = layout.k_offset(layer) as usize;
            let k_sc_off = layout.k_scale_offset(layer) as usize;
            let v_off = layout.v_offset(layer) as usize;
            let v_sc_off = layout.v_scale_offset(layer) as usize;
            for in_pg in 0..layout.page_size {
                for kvh in 0..layout.kv_heads {
                    let ks = 0.005f32 + ((next_u32() & 0xFF) as f32) * (0.006f32 / 255.0f32);
                    let vs = 0.006f32 + ((next_u32() & 0xFF) as f32) * (0.007f32 / 255.0f32);
                    let sc_idx = (in_pg * layout.kv_heads + kvh) * 4;
                    page[k_sc_off + sc_idx..k_sc_off + sc_idx + 4]
                        .copy_from_slice(&ks.to_le_bytes());
                    page[v_sc_off + sc_idx..v_sc_off + sc_idx + 4]
                        .copy_from_slice(&vs.to_le_bytes());
                    let elem_base = in_pg * kv_dim + kvh * layout.head_dim;
                    for d in 0..layout.head_dim {
                        let r = next_u32();
                        let kc = (((r & 0xFF) as i32) - 128).clamp(-120, 120) as i8;
                        let vc = ((((r >> 8) & 0xFF) as i32) - 128).clamp(-120, 120) as i8;
                        page[k_off + elem_base + d] = kc as u8;
                        page[v_off + elem_base + d] = vc as u8;
                    }
                }
            }
        }
        page
    }

    fn seed_session_at_kv_len(
        model: &Inkling2Model,
        session: &mut Inkling2GpuSession,
        target_seq_len: usize,
        global_page_template: &[u8],
        local_page_template: &[u8],
    ) {
        session.global_kv.truncate_to_position(target_seq_len);
        if target_seq_len > 0 && model.num_global_visits > 0 {
            let prev_pages = session.global_kv.pages.len();
            session
                .global_kv
                .ensure_for_write_slot(&model.device, 0, target_seq_len, 0)
                .unwrap();
            for page in &session.global_kv.pages[prev_pages..] {
                page.write_bytes(global_page_template).unwrap();
            }
            session
                .global_kv
                .sync_page_table_slot(&model.device, 1)
                .unwrap();
        }

        session.local_kv.reset();
        if target_seq_len > 0 && model.num_local_visits > 0 {
            let retain = session.local_kv.retain_tokens;
            let min_live = target_seq_len.saturating_sub(retain);
            let base_page = min_live / session.local_kv.pool.layout().page_size;
            session.local_kv.base_page = base_page;
            session.local_kv.slot_ids.resize(base_page, 0);
            session.local_kv.mark_dirty();
            let live_start = base_page * session.local_kv.pool.layout().page_size;
            let live_rows = target_seq_len - live_start;
            session
                .local_kv
                .ensure_for_write_slot(&model.device, live_start, live_rows, 0)
                .unwrap();
            for p in &session.local_kv.pages {
                p.write_bytes(local_page_template).unwrap();
            }
            session
                .local_kv
                .sync_page_table_slot(&model.device, 1)
                .unwrap();
        }

        session.seq_len = target_seq_len;
        for visit in &mut session.visits {
            visit.k_sconv_meta.step_count = target_seq_len;
            visit.v_sconv_meta.step_count = target_seq_len;
            visit.attn_sconv_meta.step_count = target_seq_len;
            visit.mlp_sconv_meta.step_count = target_seq_len;
        }
    }

    fn rewind_seeded_session(
        model: &Inkling2Model,
        session: &mut Inkling2GpuSession,
        target_seq_len: usize,
    ) {
        session.global_kv.truncate_to_position(target_seq_len);
        session
            .global_kv
            .sync_page_table_slot(&model.device, 0)
            .unwrap();
        session
            .global_kv
            .sync_page_table_slot(&model.device, 1)
            .unwrap();
        session.local_kv.truncate_to_position(target_seq_len);
        session
            .local_kv
            .sync_page_table_slot(&model.device, 0)
            .unwrap();
        session
            .local_kv
            .sync_page_table_slot(&model.device, 1)
            .unwrap();
        session.seq_len = target_seq_len;
        for visit in &mut session.visits {
            visit.k_sconv_meta.step_count = target_seq_len;
            visit.v_sconv_meta.step_count = target_seq_len;
            visit.attn_sconv_meta.step_count = target_seq_len;
            visit.mlp_sconv_meta.step_count = target_seq_len;
        }
    }

    #[test]
    #[ignore = "requires local Inkling-2-Mini checkpoint and Apple10 GPU slot"]
    fn bench_inkling2_mini_verify_and_delta_prefill_attribution() {
        let model_dir = std::env::var_os("GENIE_INKLING2_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                let home = std::env::var("HOME").unwrap_or_default();
                PathBuf::from(home)
                    .join(".cache/genie/models/gpustack/Inkling-2-Mini-MLX-4bit-dynamic")
            });
        if !model_dir.exists() || !has_metal_device() {
            eprintln!("skipping: model_dir or Metal device unavailable");
            return;
        }

        let kv_cfg = Inkling2KvConfig {
            kv_format: KvFormat::Int8,
            page_size: 32,
            context_limit: 81_920,
            max_concurrency: 2,
            global_pages: Some(5_200),
            local_pages: Some(256),
            prefix_hot_bytes: 0,
        };
        let t_open = std::time::Instant::now();
        let (mut model, _) = Inkling2Model::open_with_options(
            model_dir,
            Inkling2OpenOptions::new().with_kv_config(kv_cfg),
        )
        .expect("open Inkling-2-Mini-MLX-4bit-dynamic");
        model.set_activation_format(ActivationFormat::Bf16);
        model
            .configure_capture(&[5, 23, 41, 48], 2_112)
            .expect("configure capture");
        eprintln!(
            "[OPEN] Inkling-2-Mini opened in {:.2}s (streamed={})",
            t_open.elapsed().as_secs_f64(),
            model.is_expert_streamed()
        );

        let global_tpl = build_realistic_int8_page(model.global_kv_pool.layout(), 0xA11CE);
        let local_tpl = build_realistic_int8_page(model.local_kv_pool.layout(), 0xB0B55);

        let mut sess0 = model.new_session_with_spec_capacity(16).unwrap();
        let mut sess1 = model.new_session_with_spec_capacity(16).unwrap();

        let make_branching_parent = |w: usize| -> Vec<i32> {
            let mut p = Vec::with_capacity(w);
            p.push(-1);
            for i in 1..w {
                let parent = if i <= 3 {
                    (i - 1) as i32
                } else {
                    ((i - 1) / 2) as i32
                };
                p.push(parent);
            }
            p
        };
        let make_tokens = |n: usize, seed: usize| -> Vec<u32> {
            (0..n)
                .map(|i| ((i * 131 + seed + 17) % 50_000) as u32)
                .collect()
        };

        let print_attribution =
            |label: &str,
             prod_walls_ms: &mut [f64],
             unsplit: &metal::attribution::Attribution,
             ksplit: &metal::attribution::Attribution| {
                prod_walls_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med_wall = prod_walls_ms[prod_walls_ms.len() / 2];
                let min_wall = prod_walls_ms[0];
                let total_disps: usize = ksplit.kernel_dispatches.values().sum();
                eprintln!(
                "\n=== {label} ===\n  prod_wall min/med: {min_wall:.2} / {med_wall:.2} ms | unsplit_gpu: {:.2} ms (span {:.2} ms, encode {:.2} ms, cbs {}) | split_gpu_sum: {:.2} ms ({total_disps} dispatches)",
                unsplit.gpu_seconds * 1e3,
                unsplit.device_span_seconds * 1e3,
                unsplit.encode_seconds * 1e3,
                unsplit.command_buffers,
                ksplit.gpu_seconds * 1e3,
            );
                for (fam, secs) in &ksplit.family_gpu_seconds {
                    let d = ksplit.family_dispatches.get(fam).copied().unwrap_or(0);
                    eprintln!(
                        "  [family] {fam:<14}: {:>7.2} ms ({d:>4} disps)",
                        secs * 1e3
                    );
                }
                let mut klist: Vec<(&String, &f64)> = ksplit.kernel_gpu_seconds.iter().collect();
                klist.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap());
                for (kname, &secs) in klist.into_iter().take(18) {
                    let d = ksplit.kernel_dispatches.get(kname).copied().unwrap_or(0);
                    let pct = if ksplit.gpu_seconds > 0.0 {
                        100.0 * secs / ksplit.gpu_seconds
                    } else {
                        0.0
                    };
                    eprintln!(
                        "    {kname:<52} {:>7.3} ms ({pct:>5.1}%, {d:>4}x, {:>6.1} us/disp)",
                        secs * 1e3,
                        secs * 1e6 / (d.max(1) as f64)
                    );
                }
            };

        let bench_tree = |model: &mut Inkling2Model,
                          sess0: &mut Inkling2GpuSession,
                          sess1: &mut Inkling2GpuSession,
                          label: &str,
                          kv_len: usize,
                          widths: &[usize],
                          warmup: usize,
                          iters: usize| {
            seed_session_at_kv_len(model, sess0, kv_len, &global_tpl, &local_tpl);
            if widths.len() == 2 {
                seed_session_at_kv_len(model, sess1, kv_len, &global_tpl, &local_tpl);
            }
            let toks0 = make_tokens(widths[0], 11);
            let par0 = make_branching_parent(widths[0]);
            let toks1 = widths
                .get(1)
                .map(|&w| make_tokens(w, 29))
                .unwrap_or_default();
            let par1 = widths
                .get(1)
                .map(|&w| make_branching_parent(w))
                .unwrap_or_default();
            let total_rows: usize = widths.iter().sum();

            let run_once = |model: &mut Inkling2Model,
                            s0: &mut Inkling2GpuSession,
                            s1: &mut Inkling2GpuSession| {
                rewind_seeded_session(model, s0, kv_len);
                if widths.len() == 2 {
                    rewind_seeded_session(model, s1, kv_len);
                    let mut lanes = [
                        Inkling2TreeLane {
                            session: s0,
                            tokens: &toks0,
                            parent: &par0,
                        },
                        Inkling2TreeLane {
                            session: s1,
                            tokens: &toks1,
                            parent: &par1,
                        },
                    ];
                    model.forward_trees_with(&mut lanes, |_, _| Ok(())).unwrap();
                } else {
                    let mut lanes = [Inkling2TreeLane {
                        session: s0,
                        tokens: &toks0,
                        parent: &par0,
                    }];
                    model.forward_trees_with(&mut lanes, |_, _| Ok(())).unwrap();
                }
            };

            for _ in 0..warmup {
                run_once(model, sess0, sess1);
            }
            let mut walls = Vec::with_capacity(iters);
            for _ in 0..iters {
                rewind_seeded_session(model, sess0, kv_len);
                if widths.len() == 2 {
                    rewind_seeded_session(model, sess1, kv_len);
                }
                let t0 = std::time::Instant::now();
                if widths.len() == 2 {
                    let mut lanes = [
                        Inkling2TreeLane {
                            session: &mut *sess0,
                            tokens: &toks0,
                            parent: &par0,
                        },
                        Inkling2TreeLane {
                            session: &mut *sess1,
                            tokens: &toks1,
                            parent: &par1,
                        },
                    ];
                    model.forward_trees_with(&mut lanes, |_, _| Ok(())).unwrap();
                } else {
                    let mut lanes = [Inkling2TreeLane {
                        session: &mut *sess0,
                        tokens: &toks0,
                        parent: &par0,
                    }];
                    model.forward_trees_with(&mut lanes, |_, _| Ok(())).unwrap();
                }
                walls.push(t0.elapsed().as_secs_f64() * 1e3);
            }

            let inst_off = Arc::new(Instrument::new());
            inst_off.label(ForwardKind::DecodeStep, total_rows);
            attribution::with_setting(
                Setting {
                    instrument: inst_off.clone(),
                    split: Split::Off,
                    wait_each: false,
                },
                || run_once(model, sess0, sess1),
            );
            let unsplit = inst_off.take_forwards().pop().expect("unsplit record");

            let inst_k = Arc::new(Instrument::new());
            inst_k.label(ForwardKind::DecodeStep, total_rows);
            attribution::with_setting(
                Setting {
                    instrument: inst_k.clone(),
                    split: Split::Kernel,
                    wait_each: false,
                },
                || run_once(model, sess0, sess1),
            );
            let ksplit = inst_k.take_forwards().pop().expect("ksplit record");
            print_attribution(label, &mut walls, &unsplit, &ksplit);
        };

        let bench_prefill = |model: &mut Inkling2Model,
                             sess0: &mut Inkling2GpuSession,
                             label: &str,
                             kv_len: usize,
                             num_queries: usize,
                             logit_mode: LogitMode,
                             warmup: usize,
                             iters: usize| {
            seed_session_at_kv_len(model, sess0, kv_len, &global_tpl, &local_tpl);
            let toks = make_tokens(num_queries, 73);
            let logit_rows = match logit_mode {
                LogitMode::None => 0,
                LogitMode::AllRows => num_queries,
                LogitMode::LastRowPerLane => 1,
                LogitMode::LastKPerLane(k) => k,
            };

            let run_sync_prefill = |model: &mut Inkling2Model, s0: &mut Inkling2GpuSession| {
                rewind_seeded_session(model, s0, kv_len);
                model
                    .ensure_workspace_capacity(num_queries, logit_rows)
                    .unwrap();
                model
                    .ensure_session_kv_for_write_at_slot(s0, kv_len, num_queries, 0)
                    .unwrap();
                model
                    .workspace
                    .token_ids_slot_mut(0)
                    .write_u32(&toks)
                    .unwrap();
                let _guard = model.device.active_work_guard();
                let specs = [LaneExecSpec {
                    session: s0,
                    row_offset: 0,
                    rows: num_queries,
                    start_pos: kv_len,
                    page_table_slot: 0,
                }];
                let mut enc = model.device.encode().unwrap();
                model
                    .encode_forward_graph(
                        &mut enc,
                        &specs,
                        InklingTokenInput::WorkspaceSlot(0),
                        &[],
                        num_queries,
                        logit_mode,
                        None,
                        false,
                    )
                    .unwrap();
                enc.finish().unwrap();
                s0.seq_len += num_queries;
            };

            for _ in 0..warmup {
                run_sync_prefill(model, sess0);
            }
            let mut walls = Vec::with_capacity(iters);
            for _ in 0..iters {
                rewind_seeded_session(model, sess0, kv_len);
                let t0 = std::time::Instant::now();
                let mut single = [Inkling2BatchLane {
                    session: &mut *sess0,
                    tokens: &toks,
                }];
                model
                    .run_lanes_internal::<fn(&Encoder<'_>, &Buffer) -> Result<(), GpuError>>(
                        &mut single,
                        &[],
                        logit_mode,
                        None,
                        None,
                    )
                    .unwrap();
                walls.push(t0.elapsed().as_secs_f64() * 1e3);
            }

            let inst_off = Arc::new(Instrument::new());
            inst_off.label(ForwardKind::PrefillBlock, num_queries);
            attribution::with_setting(
                Setting {
                    instrument: inst_off.clone(),
                    split: Split::Off,
                    wait_each: false,
                },
                || run_sync_prefill(model, sess0),
            );
            let unsplit = inst_off.take_forwards().pop().expect("unsplit prefill");

            let inst_k = Arc::new(Instrument::new());
            inst_k.label(ForwardKind::PrefillBlock, num_queries);
            attribution::with_setting(
                Setting {
                    instrument: inst_k.clone(),
                    split: Split::Kernel,
                    wait_each: false,
                },
                || run_sync_prefill(model, sess0),
            );
            let ksplit = inst_k.take_forwards().pop().expect("ksplit prefill");
            print_attribution(label, &mut walls, &unsplit, &ksplit);
        };

        // 1. Short-KV Verify (`kv_len = 512`):
        bench_tree(
            &mut model,
            &mut sess0,
            &mut sess1,
            "VERIFY 1x8 tree @ KV=512",
            512,
            &[8],
            3,
            5,
        );
        bench_tree(
            &mut model,
            &mut sess0,
            &mut sess1,
            "VERIFY 1x9 tree @ KV=512",
            512,
            &[9],
            2,
            5,
        );
        bench_tree(
            &mut model,
            &mut sess0,
            &mut sess1,
            "VERIFY 1x16 tree @ KV=512",
            512,
            &[16],
            3,
            5,
        );
        bench_prefill(
            &mut model,
            &mut sess0,
            "VERIFY 1x16 linear @ KV=512",
            512,
            16,
            LogitMode::AllRows,
            2,
            5,
        );
        bench_tree(
            &mut model,
            &mut sess0,
            &mut sess1,
            "VERIFY 2x16 tree @ KV=512",
            512,
            &[16, 16],
            3,
            5,
        );

        // 2. Long-KV Verify (`kv_len = 75,000`):
        bench_tree(
            &mut model,
            &mut sess0,
            &mut sess1,
            "VERIFY 1x8 tree @ KV=75000",
            75_000,
            &[8],
            2,
            5,
        );
        bench_tree(
            &mut model,
            &mut sess0,
            &mut sess1,
            "VERIFY 1x16 tree @ KV=75000",
            75_000,
            &[16],
            3,
            5,
        );
        bench_tree(
            &mut model,
            &mut sess0,
            &mut sess1,
            "VERIFY 2x16 tree @ KV=75000",
            75_000,
            &[16, 16],
            2,
            4,
        );

        // 3. Target A — Long-KV Delta-Prefill (`LogitMode::LastRowPerLane`, capture disabled):
        if let Some(cap) = model.capture.as_mut() {
            cap.enabled = false;
        }
        bench_prefill(
            &mut model,
            &mut sess0,
            "DELTA-PREFILL Q=32 @ KV=71000",
            71_000,
            32,
            LogitMode::LastRowPerLane,
            2,
            4,
        );
        bench_prefill(
            &mut model,
            &mut sess0,
            "DELTA-PREFILL Q=145 @ KV=71000",
            71_000,
            145,
            LogitMode::LastRowPerLane,
            2,
            4,
        );
        bench_prefill(
            &mut model,
            &mut sess0,
            "DELTA-PREFILL Q=512 @ KV=70000",
            70_000,
            512,
            LogitMode::LastRowPerLane,
            1,
            3,
        );
        bench_prefill(
            &mut model,
            &mut sess0,
            "DELTA-PREFILL Q=1370 @ KV=68000",
            68_000,
            1_370,
            LogitMode::LastRowPerLane,
            1,
            3,
        );

        // 4. Short-Context Prefill Anchor (`8K` zero-regression check):
        bench_prefill(
            &mut model,
            &mut sess0,
            "SHORT-PREFILL Q=512 @ KV=4096",
            4_096,
            512,
            LogitMode::LastRowPerLane,
            2,
            4,
        );
        bench_prefill(
            &mut model,
            &mut sess0,
            "SHORT-PREFILL Q=1370 @ KV=2048",
            2_048,
            1_370,
            LogitMode::LastRowPerLane,
            1,
            3,
        );

        // 5. MoE Cutoff Sweep (`gemv_max_tokens = 1` vs `8` vs `16`) & Correlated Suffix Tree Check:
        if let Some(cap) = model.capture.as_mut() {
            cap.enabled = true;
        }
        model.test_gemv_max_tokens = Some(1);
        bench_tree(
            &mut model,
            &mut sess0,
            &mut sess1,
            "CUTOFF-CHECK gemv_max=1 (sk4_m16) 1x8 tree @ KV=512",
            512,
            &[8],
            2,
            5,
        );
        model.test_gemv_max_tokens = Some(16);
        bench_tree(
            &mut model,
            &mut sess0,
            &mut sess1,
            "CUTOFF-CHECK gemv_max=16 (c2_r16+hw2_bf16_r16) 1x16 tree @ KV=512",
            512,
            &[16],
            2,
            5,
        );
        model.test_gemv_max_tokens = None;

        // Correlated English/code suffix tree (`4` distinct syntax tokens across `16` tree nodes):
        seed_session_at_kv_len(&model, &mut sess0, 512, &global_tpl, &local_tpl);
        let corr_toks = [
            12u32, 45, 88, 102, 12, 45, 88, 102, 12, 45, 199, 45, 88, 12, 102, 45,
        ];
        let corr_par = make_branching_parent(16);
        for _ in 0..2 {
            rewind_seeded_session(&model, &mut sess0, 512);
            let mut lanes = [Inkling2TreeLane {
                session: &mut sess0,
                tokens: &corr_toks,
                parent: &corr_par,
            }];
            model.forward_trees_with(&mut lanes, |_, _| Ok(())).unwrap();
        }
        let mut corr_walls = Vec::with_capacity(5);
        for _ in 0..5 {
            rewind_seeded_session(&model, &mut sess0, 512);
            let t0 = std::time::Instant::now();
            let mut lanes = [Inkling2TreeLane {
                session: &mut sess0,
                tokens: &corr_toks,
                parent: &corr_par,
            }];
            model.forward_trees_with(&mut lanes, |_, _| Ok(())).unwrap();
            corr_walls.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        corr_walls.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!(
            "\n=== CORRELATED-SUFFIX 1x16 tree @ KV=512 (default gemv_max=8) ===\n  prod_wall min/med: {:.2} / {:.2} ms",
            corr_walls[0], corr_walls[2]
        );
        model.test_gemv_max_tokens = Some(16);
        let mut corr_walls_16 = Vec::with_capacity(5);
        for _ in 0..5 {
            rewind_seeded_session(&model, &mut sess0, 512);
            let t0 = std::time::Instant::now();
            let mut lanes = [Inkling2TreeLane {
                session: &mut sess0,
                tokens: &corr_toks,
                parent: &corr_par,
            }];
            model.forward_trees_with(&mut lanes, |_, _| Ok(())).unwrap();
            corr_walls_16.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        corr_walls_16.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!(
            "=== CORRELATED-SUFFIX 1x16 tree @ KV=512 (gemv_max=16) ===\n  prod_wall min/med: {:.2} / {:.2} ms",
            corr_walls_16[0], corr_walls_16[2]
        );
        model.test_gemv_max_tokens = None;
    }
}
