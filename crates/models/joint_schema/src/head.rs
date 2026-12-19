//! Hardware-tiered Metal runtime for `JointSchemaHead`.
//!
//! Supports both Apple10 Metal 4 TensorOps (`bf16_matmul_tensor*` + fused
//! `vision_layer_norm_bf16` + exact `GELU(erf)` epilogue) and portable Apple7–Apple9
//! Metal 3.1 kernels (`vision_layer_norm`, `bf16_matmul_mma` / `bf16_tile_matmul`,
//! `vision_bias`, `vision_gelu_exact`, `cross_attn_f32`), with an explicit
//! [`DispatchMode::ForceTileFallback`] toggle for verifying Apple8 parity on
//! Apple10 hardware.
//!
//! `memory` is canonicalized to BF16 (`[total_seq_len, width]`, `2 KiB/token` at
//! `width = 1024`) on **both** cold (`forward_full`) and warm-prefix
//! (`project_hidden_to_memory` + `forward_with_memory`) paths, using row-chunk-
//! invariant projection kernels so cold vs cached replay agrees within `<= 1e-4`.

use std::mem::size_of;
use std::path::Path;

use metal::nn::{
    encode_add, encode_bf16_matmul_mma, encode_bf16_matmul_tensor_epilogue,
    encode_bf16_matmul_tensor_strided, encode_bf16_tile_matmul, encode_cross_attn_f32,
    encode_f32_to_bf16, encode_state_codec_bf16_to_f32, encode_state_codec_f32_to_bf16,
    encode_vision_bias, encode_vision_gelu, encode_vision_layer_norm,
    encode_vision_layer_norm_bf16, required_cross_attn_kernels, Bf16TileShape, Buffer,
    CrossAttnArgs, Device, Encoder, HardwareTier, StateCodecShape, VisionBiasShape,
    VisionNormShape, BF16_MMA_KERNEL, BF16_MMA_MIN_ROWS, BF16_TENSOR_BIAS_BF16_KERNEL,
    BF16_TENSOR_BIAS_F32_KERNEL, BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL,
    BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL, BF16_TENSOR_KERNEL, BF16_TENSOR_M32_KERNEL,
    BF16_TILE_PARTIAL_KERNEL, BF16_TILE_REDUCE_KERNEL, F32_TO_BF16_KERNEL,
    STATE_CODEC_DECODE_BF16_KERNEL, STATE_CODEC_ENCODE_BF16_KERNEL, VISION_BIAS_KERNEL,
    VISION_GELU_EXACT_KERNEL, VISION_LAYER_NORM_BF16_KERNEL, VISION_LAYER_NORM_KERNEL,
};

use crate::config::{JointHeadConfig, JOINT_HEAD_WEIGHTS_FILE, LAYER_NORM_EPS};
use crate::encode::EncodedQuestion;
use crate::error::JointSchemaError;
use crate::weights::{
    f32_slice_to_le_bytes, f32_to_bf16_rne, JointSchemaWeights, LayerNormWeights,
    LinearBiasWeights, MultiheadAttentionWeights,
};

/// Minimum `out_features` routed to Apple10 Metal 4 `matmul2d` TensorOps
/// (matches the 16-wide Neural Accelerator matrix tile boundary).
const TENSOR_MIN_OUT_FEATURES: usize = 16;

/// Row chunk size for `memory_norm` + K/V projection inside
/// `encode_cross_attn_block`.
///
/// Power-of-two multiple of the 64-row Metal 4 TensorOps tile boundary
/// (`4096 = 64 * 64`): requests with `kv_rows <= 4096` execute in one chunk
/// (zero extra dispatches), while 64K–128K requests bound `norm_kv` and
/// `x_bf16` to 4096 rows instead of scaling linearly with `total_seq_len`.
const KV_PROJ_CHUNK_ROWS: usize = 4096;

/// Byte-size breakdown of [`JointHeadArena`]'s `HeadScratch` GPU buffers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HeadScratchBytes {
    /// Combined bytes of the sequence-length cross-attention `K` and `V` buffers.
    pub kv_bytes: usize,
    /// Combined bytes of all non-KV scratch buffers (`x_bf16`, `ff_bf16`,
    /// `ff_f32`, `norm_q`, `norm_kv`, `q`, `attn_out`, `tmp_out`, `tile_partial`).
    pub non_kv_bytes: usize,
}

impl HeadScratchBytes {
    /// Total allocated bytes across all `HeadScratch` buffers.
    pub const fn total_bytes(&self) -> usize {
        self.kv_bytes + self.non_kv_bytes
    }
}

/// Hardware dispatch policy for [`JointSchemaHead`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DispatchMode {
    /// Use Apple10 Metal 4 TensorOps when compiled and shape-eligible, falling
    /// back to portable Metal 3.1 kernels on Apple7–Apple9 and small shapes.
    #[default]
    Auto,
    /// Force portable Metal 3.1 kernels only (`vision_layer_norm`,
    /// `bf16_matmul_mma` / `bf16_tile_matmul`, `vision_bias`, `vision_gelu_exact`,
    /// `cross_attn_f32`), exercising the exact Apple8 code path on Apple10 hosts.
    ForceTileFallback,
}

/// Collect all Metal kernel names required by [`JointSchemaHead`] for `tier`.
///
/// Pass the returned list to `Device::open` or `qwen3_5::OpenOptions::with_extra_kernels`
/// (with `HardwareTier::TensorOps` when opening a shared device; `Device::open` skips
/// Apple10 TensorOps entries cleanly on Apple7–Apple9 hardware).
pub fn required_joint_schema_kernels(tier: HardwareTier) -> Vec<&'static str> {
    let mut kernels = Vec::with_capacity(24);
    let mut push_unique = |name: &'static str| {
        if !kernels.contains(&name) {
            kernels.push(name);
        }
    };

    for &name in required_cross_attn_kernels() {
        push_unique(name);
    }
    push_unique(VISION_LAYER_NORM_KERNEL);
    push_unique(VISION_BIAS_KERNEL);
    push_unique(VISION_GELU_EXACT_KERNEL);
    push_unique(BF16_TILE_PARTIAL_KERNEL);
    push_unique(BF16_TILE_REDUCE_KERNEL);
    push_unique(BF16_MMA_KERNEL);
    push_unique("add");
    push_unique("add_vec4");
    push_unique(STATE_CODEC_ENCODE_BF16_KERNEL);
    push_unique(STATE_CODEC_DECODE_BF16_KERNEL);

    if matches!(tier, HardwareTier::TensorOps) {
        push_unique(VISION_LAYER_NORM_BF16_KERNEL);
        push_unique(F32_TO_BF16_KERNEL);
        push_unique(BF16_TENSOR_KERNEL);
        push_unique(BF16_TENSOR_M32_KERNEL);
        push_unique(BF16_TENSOR_BIAS_BF16_KERNEL);
        push_unique(BF16_TENSOR_BIAS_F32_KERNEL);
        push_unique(BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL);
        push_unique(BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL);
    }

    kernels
}

/// Collect the flat sequence of option token IDs across `questions` in order,
/// plus each option's token count, for one batched backbone `encode_lm_head_gather`
/// call (zero `lm_head` matmul).
pub fn collect_option_token_ids(
    input_ids: &[u32],
    questions: &[EncodedQuestion],
) -> Result<(Vec<u32>, Vec<usize>), JointSchemaError> {
    let mut token_ids = Vec::new();
    let mut counts = Vec::new();
    for question in questions {
        for &(start, end) in &question.option_spans {
            if start >= end || end > input_ids.len() {
                return Err(JointSchemaError::ShapeMismatch(format!(
                    "option span [{start}..{end}) out of bounds for input_ids length {}",
                    input_ids.len()
                )));
            }
            token_ids.extend_from_slice(&input_ids[start..end]);
            counts.push(end - start);
        }
    }
    Ok((token_ids, counts))
}

fn pool_lexical_option_embeddings_host(
    gathered_f32: &Buffer,
    option_token_counts: &[usize],
    hidden_size: usize,
) -> Result<Vec<f32>, JointSchemaError> {
    if hidden_size == 0 || option_token_counts.is_empty() {
        return Err(JointSchemaError::ShapeMismatch(
            "pool_lexical_option_embeddings requires non-empty options and non-zero hidden_size"
                .to_owned(),
        ));
    }
    let total_tokens: usize = option_token_counts.iter().sum();
    let expected_elements = total_tokens
        .checked_mul(hidden_size)
        .ok_or_else(|| JointSchemaError::ShapeMismatch("gathered element count overflow".into()))?;
    let expected_bytes = expected_elements
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| JointSchemaError::ShapeMismatch("gathered byte count overflow".into()))?;
    if gathered_f32.len() < expected_bytes {
        return Err(JointSchemaError::ShapeMismatch(format!(
            "gathered_f32 holds {} bytes, need at least {expected_bytes}",
            gathered_f32.len()
        )));
    }
    let raw = gathered_f32.read_range_f32(0, expected_elements)?;
    let mut pooled = vec![0.0_f32; option_token_counts.len() * hidden_size];
    let mut token_cursor = 0usize;
    for (opt_idx, &count) in option_token_counts.iter().enumerate() {
        if count == 0 {
            return Err(JointSchemaError::ShapeMismatch(format!(
                "option {opt_idx} has zero tokens"
            )));
        }
        let inv = 1.0_f64 / (count as f64);
        let dst = &mut pooled[opt_idx * hidden_size..(opt_idx + 1) * hidden_size];
        for col in 0..hidden_size {
            let mut acc = 0.0_f64;
            for t in 0..count {
                acc += f64::from(raw[(token_cursor + t) * hidden_size + col]);
            }
            dst[col] = (acc * inv) as f32;
        }
        token_cursor += count;
    }
    Ok(pooled)
}

/// Mean-pool flat gathered option token embeddings `[sum(counts), hidden_size]`
/// (`f32`) into `[counts.len(), hidden_size]` (`f32`) for [`JointSchemaHead`].
pub fn pool_lexical_option_embeddings(
    device: &Device,
    gathered_f32: &Buffer,
    option_token_counts: &[usize],
    hidden_size: usize,
) -> Result<Buffer, JointSchemaError> {
    let pooled =
        pool_lexical_option_embeddings_host(gathered_f32, option_token_counts, hidden_size)?;
    let bytes = f32_slice_to_le_bytes(&pooled);
    Ok(device.buffer_from_bytes(&bytes)?)
}

/// Mean-pool flat gathered option token embeddings `[sum(counts), hidden_size]`
/// (`f32`) into `arena.lexical_options_buf()` (`[counts.len(), hidden_size]`
/// `f32`) without allocating a new buffer after warm-up.
pub fn pool_lexical_option_embeddings_into(
    arena: &mut JointHeadArena,
    device: &Device,
    gathered_f32: &Buffer,
    option_token_counts: &[usize],
    hidden_size: usize,
) -> Result<(), JointSchemaError> {
    let pooled =
        pool_lexical_option_embeddings_host(gathered_f32, option_token_counts, hidden_size)?;
    write_f32_into_arena(
        &mut arena.lexical_options_buf,
        device,
        &pooled,
        &mut arena.allocation_count,
    )
}

/// Reusable grow-only Metal buffer arena for [`JointSchemaHead`] and
/// [`pool_lexical_option_embeddings_into`].
///
/// After the first warm-up request, steady-state and smaller requests perform
/// zero per-request `MTLBuffer` allocations (`allocation_count()` stays flat).
/// Note that [`JointSchemaHead::forward_into`] still performs bounded GPU→CPU
/// readbacks and host `Vec` staging at Stages 1, 3, and 5 (span mean-pooling,
/// softmax-weighted option summaries, and final FP64/FP32 scoring); the arena
/// eliminates GPU buffer allocation churn rather than host synchronization.
#[derive(Default)]
pub struct JointHeadArena {
    allocation_count: usize,
    scratch: Option<HeadScratch>,
    chunk_norm: Option<Buffer>,
    chunk_tile_partial: Option<Buffer>,
    chunk_mem_f32: Option<Buffer>,
    memory_f32: Option<Buffer>,
    norm_tail: Option<Buffer>,
    lexical_options_buf: Option<Buffer>,
    global_buf: Option<Buffer>,
    q_vec_buf: Option<Buffer>,
    opt_ctx_buf: Option<Buffer>,
    opt_q_exp_buf: Option<Buffer>,
    base_fields_buf: Option<Buffer>,
    global_proj_buf: Option<Buffer>,
    routed_options_buf: Option<Buffer>,
    opt_lex_proj_buf: Option<Buffer>,
    opt_q_proj_buf: Option<Buffer>,
    option_summaries_buf: Option<Buffer>,
    pre_added_fields_buf: Option<Buffer>,
    fields_buf: Option<Buffer>,
    normed_fields_buf: Option<Buffer>,
    normed_options_buf: Option<Buffer>,
    features_buf: Option<Buffer>,
    residual_mid_buf: Option<Buffer>,
    residual_out_buf: Option<Buffer>,
}

impl JointHeadArena {
    /// Create an empty grow-only arena.
    pub fn new() -> Self {
        Self::default()
    }

    /// Cumulative number of `MTLBuffer` allocations performed by this arena.
    pub const fn allocation_count(&self) -> usize {
        self.allocation_count
    }

    /// Reset the cumulative allocation counter (for steady-state verification).
    pub fn reset_allocation_count(&mut self) {
        self.allocation_count = 0;
    }

    /// Borrow the reusable normalized tail buffer `[tail_rows, hidden_size]` (`f32`).
    pub fn norm_tail(&self) -> Option<&Buffer> {
        self.norm_tail.as_ref()
    }

    /// Borrow the reusable decoded memory buffer `[total_seq_len, width]` (`f32`).
    pub fn memory_f32(&self) -> Option<&Buffer> {
        self.memory_f32.as_ref()
    }

    /// Borrow the reusable pooled lexical option embeddings buffer
    /// `[total_options, hidden_size]` (`f32`).
    pub fn lexical_options_buf(&self) -> Option<&Buffer> {
        self.lexical_options_buf.as_ref()
    }

    /// Compute the exact `HeadScratch` byte breakdown required for `config`,
    /// `kv_rows` (`total_seq_len`), and `query_rows`
    /// (`num_questions.max(total_options)`).
    pub fn planned_scratch_bytes(
        config: &JointHeadConfig,
        kv_rows: usize,
        query_rows: usize,
    ) -> Result<HeadScratchBytes, JointSchemaError> {
        Ok(HeadScratchLayout::compute(config, kv_rows, query_rows)?.bytes())
    }

    /// Byte-size breakdown of the currently allocated `HeadScratch` GPU buffers
    /// inside this arena (zero before first allocation).
    pub fn scratch_bytes(&self) -> HeadScratchBytes {
        self.scratch
            .as_ref()
            .map(HeadScratch::bytes)
            .unwrap_or_default()
    }

    /// Ensure `HeadScratch` GPU buffers are allocated/grown for `config`,
    /// `kv_rows` (`total_seq_len`), and `query_rows`
    /// (`num_questions.max(total_options)`), returning the live byte breakdown.
    pub fn ensure_scratch(
        &mut self,
        device: &Device,
        config: &JointHeadConfig,
        kv_rows: usize,
        query_rows: usize,
    ) -> Result<HeadScratchBytes, JointSchemaError> {
        let layout = HeadScratchLayout::compute(config, kv_rows, query_rows)?;
        HeadScratch::ensure_grow(
            &mut self.scratch,
            device,
            layout,
            &mut self.allocation_count,
        )?;
        Ok(self.scratch_bytes())
    }
}

fn ensure_arena_buffer<'a>(
    slot: &'a mut Option<Buffer>,
    device: &Device,
    bytes: usize,
    alloc_count: &mut usize,
) -> Result<&'a mut Buffer, JointSchemaError> {
    let bytes = bytes.max(16);
    if slot.as_ref().is_none_or(|b| b.len() < bytes) {
        *slot = Some(device.buffer_untracked(bytes)?);
        *alloc_count += 1;
    }
    Ok(slot.as_mut().expect("arena buffer ensured"))
}

fn write_f32_into_arena(
    slot: &mut Option<Buffer>,
    device: &Device,
    values: &[f32],
    alloc_count: &mut usize,
) -> Result<(), JointSchemaError> {
    let bytes = values
        .len()
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| JointSchemaError::ShapeMismatch("arena f32 byte count overflow".into()))?;
    let buf = ensure_arena_buffer(slot, device, bytes, alloc_count)?;
    buf.write_f32(values)?;
    Ok(())
}

/// Resident Metal runtime for a Clef/SystemOne `JointSchemaHead`.
pub struct JointSchemaHead {
    config: JointHeadConfig,
    weights: JointSchemaWeights,
    dispatch_mode: DispatchMode,
}

impl JointSchemaHead {
    /// Load `joint_head_config.json` and `joint_head.safetensors` from `dir`
    /// onto `device` using [`DispatchMode::Auto`].
    pub fn open(device: &Device, dir: &Path) -> Result<Self, JointSchemaError> {
        Self::open_with_mode(device, dir, DispatchMode::Auto)
    }

    /// Load `joint_head_config.json` and `joint_head.safetensors` from `dir`
    /// onto `device` with an explicit [`DispatchMode`].
    pub fn open_with_mode(
        device: &Device,
        dir: &Path,
        dispatch_mode: DispatchMode,
    ) -> Result<Self, JointSchemaError> {
        let config = JointHeadConfig::open(dir)?;
        let weights_path = dir.join(JOINT_HEAD_WEIGHTS_FILE);
        let weights = JointSchemaWeights::load(device, &config, &weights_path)?;
        Ok(Self {
            config,
            weights,
            dispatch_mode,
        })
    }

    /// Head hyperparameters from `joint_head_config.json`.
    pub const fn config(&self) -> &JointHeadConfig {
        &self.config
    }

    /// Active hardware dispatch policy.
    pub const fn dispatch_mode(&self) -> DispatchMode {
        self.dispatch_mode
    }

    /// Switch hardware dispatch policy (used by tests to verify Apple8 parity on Apple10).
    pub fn set_dispatch_mode(&mut self, mode: DispatchMode) {
        self.dispatch_mode = mode;
    }

    /// Total GPU buffer bytes resident for this head's weights.
    pub const fn resident_bytes(&self) -> usize {
        self.weights.resident_bytes
    }

    /// Canonical BF16 memory bytes per token (`width * 2`, e.g. `2048` at `width = 1024`).
    pub const fn memory_row_bytes(&self) -> usize {
        self.config.width * size_of::<u16>()
    }

    fn tensor_ops_available(&self, device: &Device) -> bool {
        self.dispatch_mode == DispatchMode::Auto
            && device.supports_bf16_tensor_matmul()
            && device
                .max_threads_per_threadgroup(VISION_LAYER_NORM_BF16_KERNEL)
                .is_some()
            && device
                .max_threads_per_threadgroup(BF16_TENSOR_BIAS_F32_KERNEL)
                .is_some()
            && device
                .max_threads_per_threadgroup(BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL)
                .is_some()
            && device
                .max_threads_per_threadgroup(BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL)
                .is_some()
    }

    fn use_tensor_ops(
        &self,
        device: &Device,
        rows: usize,
        out_features: usize,
        in_features: usize,
    ) -> bool {
        self.tensor_ops_available(device)
            && rows >= BF16_MMA_MIN_ROWS
            && out_features >= TENSOR_MIN_OUT_FEATURES
            && in_features.is_multiple_of(16)
    }

    /// Apply `hidden_norm` (`LayerNorm(eps=1e-5)`) + `memory_projection` to
    /// `hidden_f32 [rows, hidden_size]` and write canonical **BF16** `memory [rows, width]`
    /// into `dst_memory_bf16` starting at row `dst_row_offset`.
    ///
    /// Uses a row-chunk-invariant kernel choice per hardware tier so projecting
    /// `[0..prefix]` + `[prefix..total]` produces bit-identical BF16 memory to
    /// projecting `[0..total]` in one pass.
    pub fn project_hidden_to_memory(
        &self,
        device: &Device,
        hidden_f32: &Buffer,
        rows: usize,
        dst_memory_bf16: &Buffer,
        dst_row_offset: usize,
    ) -> Result<(), JointSchemaError> {
        self.project_hidden_slice_to_memory(
            device,
            hidden_f32,
            0,
            rows,
            dst_memory_bf16,
            dst_row_offset,
        )
    }

    /// Same as [`Self::project_hidden_to_memory`], reading `rows` starting at
    /// `src_row_offset` inside `hidden_f32`.
    pub fn project_hidden_slice_to_memory(
        &self,
        device: &Device,
        hidden_f32: &Buffer,
        src_row_offset: usize,
        rows: usize,
        dst_memory_bf16: &Buffer,
        dst_row_offset: usize,
    ) -> Result<(), JointSchemaError> {
        let mut arena = JointHeadArena::default();
        self.project_hidden_slice_to_memory_into(
            device,
            &mut arena,
            hidden_f32,
            src_row_offset,
            rows,
            dst_memory_bf16,
            dst_row_offset,
        )
    }

    /// Arena-backed variant of [`Self::project_hidden_slice_to_memory`], reusing
    /// `arena` scratch buffers with zero per-call `MTLBuffer` allocations after
    /// warm-up.
    #[allow(clippy::too_many_arguments)]
    pub fn project_hidden_slice_to_memory_into(
        &self,
        device: &Device,
        arena: &mut JointHeadArena,
        hidden_f32: &Buffer,
        src_row_offset: usize,
        rows: usize,
        dst_memory_bf16: &Buffer,
        dst_row_offset: usize,
    ) -> Result<(), JointSchemaError> {
        if rows == 0 {
            return Ok(());
        }
        let encoder = device.encode()?;
        let gpu_encoded = self.encode_project_hidden_slice_to_memory_inner(
            &encoder,
            arena,
            hidden_f32,
            src_row_offset,
            rows,
            dst_memory_bf16,
            dst_row_offset,
            false,
        )?;
        encoder.finish()?;

        if !gpu_encoded {
            let w = self.config.width;
            let dst_offset_bytes = dst_row_offset
                .checked_mul(w)
                .and_then(|n| n.checked_mul(size_of::<u16>()))
                .ok_or_else(|| JointSchemaError::ShapeMismatch("dst_row_offset overflow".into()))?;
            let chunk_mem_f32 = arena.chunk_mem_f32.as_ref().ok_or_else(|| {
                JointSchemaError::ShapeMismatch("arena chunk_mem_f32 not initialized".into())
            })?;
            write_f32_slice_as_bf16_to_buffer(
                device,
                chunk_mem_f32,
                rows * w,
                dst_memory_bf16,
                dst_offset_bytes,
            )?;
        }

        Ok(())
    }

    /// Pure `&Encoder` encoding of `hidden_norm` + `memory_projection` +
    /// `state_codec_f32_to_bf16` into `dst_memory_bf16`, using `arena` scratch
    /// buffers without calling `encoder.finish()`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_project_hidden_slice_to_memory(
        &self,
        encoder: &Encoder<'_>,
        arena: &mut JointHeadArena,
        hidden_f32: &Buffer,
        src_row_offset: usize,
        rows: usize,
        dst_memory_bf16: &Buffer,
        dst_row_offset: usize,
    ) -> Result<(), JointSchemaError> {
        if rows == 0 {
            return Ok(());
        }
        let gpu_encoded = self.encode_project_hidden_slice_to_memory_inner(
            encoder,
            arena,
            hidden_f32,
            src_row_offset,
            rows,
            dst_memory_bf16,
            dst_row_offset,
            false,
        )?;
        if !gpu_encoded {
            return Err(JointSchemaError::ShapeMismatch(format!(
                "encode_project_hidden_slice_to_memory requires 4-byte aligned dst_memory_bf16 span (dst_row_offset={dst_row_offset}, rows={rows}, width={})",
                self.config.width
            )));
        }
        Ok(())
    }

    /// Encode post-prefill tail setup into `encoder` in a single command buffer:
    /// 1. `hidden_norm` on `tail_hidden_f32 [tail_rows, hidden_size]` -> `arena.norm_tail()`,
    /// 2. `memory_projection` + BF16 encode -> `memory_bf16[tail_start_row..total_seq_len]`,
    /// 3. BF16 decode of full `memory_bf16[0..total_seq_len]` -> `arena.memory_f32()`.
    ///
    /// Returns `(gpu_encoded, gpu_decoded)`. When `gpu_encoded` is `false` (only
    /// possible when `width` and a row count are both odd), callers must finish
    /// the tail write with [`Self::finish_tail_memory_bf16_cpu`] after
    /// `encoder.finish()`.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tail_setup(
        &self,
        encoder: &Encoder<'_>,
        arena: &mut JointHeadArena,
        tail_hidden_f32: &Buffer,
        tail_start_row: usize,
        tail_rows: usize,
        memory_bf16: &Buffer,
        total_seq_len: usize,
    ) -> Result<(bool, bool), JointSchemaError> {
        if tail_rows == 0 || total_seq_len == 0 {
            return Err(JointSchemaError::ShapeMismatch(
                "total_seq_len and tail_rows must be greater than zero".to_owned(),
            ));
        }
        let tail_end = tail_start_row.checked_add(tail_rows).ok_or_else(|| {
            JointSchemaError::ShapeMismatch("tail_start_row + tail_rows overflow".into())
        })?;
        if tail_end != total_seq_len {
            return Err(JointSchemaError::ShapeMismatch(format!(
                "encode_tail_setup requires tail_start_row + tail_rows == total_seq_len ({tail_end} != {total_seq_len})"
            )));
        }
        let gpu_encoded = self.encode_project_hidden_slice_to_memory_inner(
            encoder,
            arena,
            tail_hidden_f32,
            0,
            tail_rows,
            memory_bf16,
            tail_start_row,
            true,
        )?;
        let w = self.config.width;
        let memory_f32_bytes = total_seq_len
            .checked_mul(w)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| JointSchemaError::ShapeMismatch("memory_f32 byte overflow".into()))?;
        let device = encoder.device();
        let gpu_decoded = gpu_encoded && (total_seq_len * w * 2).is_multiple_of(4);
        if gpu_decoded {
            let memory_f32 = ensure_arena_buffer(
                &mut arena.memory_f32,
                device,
                memory_f32_bytes,
                &mut arena.allocation_count,
            )?;
            let codec_shape = StateCodecShape::packed_bf16(1, total_seq_len * w)?;
            encode_state_codec_bf16_to_f32(encoder, codec_shape, memory_bf16, 0, memory_f32, 0)?;
        }
        Ok((gpu_encoded, gpu_decoded))
    }

    /// CPU fallback for completing tail BF16 memory writes when
    /// [`Self::encode_tail_setup`] returns `gpu_encoded == false`.
    pub fn finish_tail_memory_bf16_cpu(
        &self,
        device: &Device,
        arena: &JointHeadArena,
        tail_rows: usize,
        dst_memory_bf16: &Buffer,
        tail_start_row: usize,
    ) -> Result<(), JointSchemaError> {
        let w = self.config.width;
        let dst_offset_bytes = tail_start_row
            .checked_mul(w)
            .and_then(|n| n.checked_mul(size_of::<u16>()))
            .ok_or_else(|| JointSchemaError::ShapeMismatch("tail_start_row overflow".into()))?;
        let chunk_mem_f32 = arena.chunk_mem_f32.as_ref().ok_or_else(|| {
            JointSchemaError::ShapeMismatch("arena chunk_mem_f32 not initialized".into())
        })?;
        write_f32_slice_as_bf16_to_buffer(
            device,
            chunk_mem_f32,
            tail_rows * w,
            dst_memory_bf16,
            dst_offset_bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_project_hidden_slice_to_memory_inner(
        &self,
        encoder: &Encoder<'_>,
        arena: &mut JointHeadArena,
        hidden_f32: &Buffer,
        src_row_offset: usize,
        rows: usize,
        dst_memory_bf16: &Buffer,
        dst_row_offset: usize,
        save_norm_f32: bool,
    ) -> Result<bool, JointSchemaError> {
        if rows == 0 {
            return Ok(true);
        }
        let device = encoder.device();
        let h = self.config.hidden_size;
        let w = self.config.width;

        let src_offset_bytes = src_row_offset
            .checked_mul(h)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| JointSchemaError::ShapeMismatch("src_row_offset overflow".into()))?;
        let src_len_bytes = rows
            .checked_mul(h)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| {
                JointSchemaError::ShapeMismatch("hidden_f32 byte length overflow".into())
            })?;
        let src_view = device.buffer_view(hidden_f32, src_offset_bytes, src_len_bytes)?;

        let dst_offset_bytes = dst_row_offset
            .checked_mul(w)
            .and_then(|n| n.checked_mul(size_of::<u16>()))
            .ok_or_else(|| JointSchemaError::ShapeMismatch("dst_row_offset overflow".into()))?;
        let dst_len_bytes = rows
            .checked_mul(w)
            .and_then(|n| n.checked_mul(size_of::<u16>()))
            .ok_or_else(|| {
                JointSchemaError::ShapeMismatch("dst_memory_bf16 byte length overflow".into())
            })?;
        let dst_end = dst_offset_bytes.checked_add(dst_len_bytes).ok_or_else(|| {
            JointSchemaError::ShapeMismatch("dst_memory_bf16 end overflow".into())
        })?;
        if dst_end > dst_memory_bf16.len() {
            return Err(JointSchemaError::ShapeMismatch(format!(
                "dst_memory_bf16 holds {} bytes, need {dst_end} (dst_row_offset={dst_row_offset}, rows={rows}, width={w})",
                dst_memory_bf16.len()
            )));
        }

        let mem_f32_bytes = rows
            .checked_mul(w)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| JointSchemaError::ShapeMismatch("chunk_mem_f32 overflow".into()))?;
        ensure_arena_buffer(
            &mut arena.chunk_mem_f32,
            device,
            mem_f32_bytes,
            &mut arena.allocation_count,
        )?;
        let use_gpu_codec = dst_offset_bytes.is_multiple_of(4) && (rows * w * 2).is_multiple_of(4);

        // Keep projection strictly row-chunk-invariant on each tier so warm-prefix
        // chunks and cold full-sequence projection produce identical BF16 memory.
        let use_tensor = self.tensor_ops_available(device)
            && w >= TENSOR_MIN_OUT_FEATURES
            && h.is_multiple_of(16);

        if save_norm_f32 {
            ensure_arena_buffer(
                &mut arena.norm_tail,
                device,
                src_len_bytes,
                &mut arena.allocation_count,
            )?;
            let norm_tail = arena.norm_tail.as_ref().expect("norm_tail ensured");
            encode_vision_layer_norm(
                encoder,
                VisionNormShape::new(rows, h)?,
                &src_view,
                &self.weights.hidden_norm.weight,
                &self.weights.hidden_norm.bias,
                norm_tail,
                LAYER_NORM_EPS,
            )?;
            let chunk_mem_f32 = arena.chunk_mem_f32.as_ref().expect("chunk_mem_f32 ensured");
            if use_tensor {
                let padded_rows = rows.div_ceil(64) * 64;
                let norm_bf16 = ensure_arena_buffer(
                    &mut arena.chunk_norm,
                    device,
                    padded_rows * h * size_of::<u16>(),
                    &mut arena.allocation_count,
                )?;
                let norm_tail = arena.norm_tail.as_ref().expect("norm_tail ensured");
                let chunk_mem_f32 = arena.chunk_mem_f32.as_ref().expect("chunk_mem_f32 ensured");
                encode_f32_to_bf16(encoder, norm_tail, norm_bf16, rows, h)?;
                encode_bf16_matmul_tensor_strided(
                    encoder,
                    rows,
                    w,
                    h,
                    norm_bf16,
                    &self.weights.memory_projection,
                    chunk_mem_f32,
                    0,
                    w,
                )?;
            } else {
                let shape = Bf16TileShape::new(rows, h, w)?;
                if device.supports_bf16_mma() {
                    encode_bf16_matmul_mma(
                        encoder,
                        shape,
                        norm_tail,
                        &self.weights.memory_projection,
                        chunk_mem_f32,
                    )?;
                } else {
                    let partial = ensure_arena_buffer(
                        &mut arena.chunk_tile_partial,
                        device,
                        shape.partial_bytes()?,
                        &mut arena.allocation_count,
                    )?;
                    let norm_tail = arena.norm_tail.as_ref().expect("norm_tail ensured");
                    let chunk_mem_f32 =
                        arena.chunk_mem_f32.as_ref().expect("chunk_mem_f32 ensured");
                    encode_bf16_tile_matmul_force_portable(
                        encoder,
                        shape,
                        norm_tail,
                        &self.weights.memory_projection,
                        partial,
                        chunk_mem_f32,
                    )?;
                }
            }
        } else if use_tensor {
            let padded_rows = rows.div_ceil(64) * 64;
            let norm_bf16 = ensure_arena_buffer(
                &mut arena.chunk_norm,
                device,
                padded_rows * h * size_of::<u16>(),
                &mut arena.allocation_count,
            )?;
            let chunk_mem_f32 = arena.chunk_mem_f32.as_ref().expect("chunk_mem_f32 ensured");
            encode_vision_layer_norm_bf16(
                encoder,
                VisionNormShape::new(rows, h)?,
                &src_view,
                &self.weights.hidden_norm.weight,
                &self.weights.hidden_norm.bias,
                norm_bf16,
                LAYER_NORM_EPS,
            )?;
            encode_bf16_matmul_tensor_strided(
                encoder,
                rows,
                w,
                h,
                norm_bf16,
                &self.weights.memory_projection,
                chunk_mem_f32,
                0,
                w,
            )?;
        } else {
            let norm_f32 = ensure_arena_buffer(
                &mut arena.chunk_norm,
                device,
                rows * h * size_of::<f32>(),
                &mut arena.allocation_count,
            )?;
            encode_vision_layer_norm(
                encoder,
                VisionNormShape::new(rows, h)?,
                &src_view,
                &self.weights.hidden_norm.weight,
                &self.weights.hidden_norm.bias,
                norm_f32,
                LAYER_NORM_EPS,
            )?;
            let shape = Bf16TileShape::new(rows, h, w)?;
            let chunk_mem_f32 = arena.chunk_mem_f32.as_ref().expect("chunk_mem_f32 ensured");
            if device.supports_bf16_mma() {
                encode_bf16_matmul_mma(
                    encoder,
                    shape,
                    norm_f32,
                    &self.weights.memory_projection,
                    chunk_mem_f32,
                )?;
            } else {
                let partial = ensure_arena_buffer(
                    &mut arena.chunk_tile_partial,
                    device,
                    shape.partial_bytes()?,
                    &mut arena.allocation_count,
                )?;
                let norm_f32 = arena.chunk_norm.as_ref().expect("chunk_norm ensured");
                let chunk_mem_f32 = arena.chunk_mem_f32.as_ref().expect("chunk_mem_f32 ensured");
                encode_bf16_tile_matmul_force_portable(
                    encoder,
                    shape,
                    norm_f32,
                    &self.weights.memory_projection,
                    partial,
                    chunk_mem_f32,
                )?;
            }
        }

        if use_gpu_codec {
            let chunk_mem_f32 = arena.chunk_mem_f32.as_ref().expect("chunk_mem_f32 ensured");
            let codec_shape = StateCodecShape::packed_bf16(1, rows * w)?;
            encode_state_codec_f32_to_bf16(
                encoder,
                codec_shape,
                chunk_mem_f32,
                0,
                dst_memory_bf16,
                dst_offset_bytes,
            )?;
        }

        Ok(use_gpu_codec)
    }

    /// Execute the full `JointSchemaHead` from `[total_seq_len, hidden_size]` FP32
    /// post-`final_norm` backbone states.
    ///
    /// Projects all `total_seq_len` rows through [`Self::project_hidden_to_memory`]
    /// into canonical BF16 `memory` first, guaranteeing cold-vs-cached parity
    /// `<= 1e-4`.
    pub fn forward_full(
        &self,
        device: &Device,
        hidden_f32: &Buffer,
        total_seq_len: usize,
        lexical_options_f32: &Buffer,
        questions: &[EncodedQuestion],
    ) -> Result<Vec<Vec<f32>>, JointSchemaError> {
        if total_seq_len == 0 {
            return Err(JointSchemaError::ShapeMismatch(
                "total_seq_len must be greater than zero".to_owned(),
            ));
        }
        let memory_bytes = total_seq_len
            .checked_mul(self.config.width)
            .and_then(|n| n.checked_mul(size_of::<u16>()))
            .ok_or_else(|| JointSchemaError::ShapeMismatch("memory_bf16 byte overflow".into()))?;
        let memory_bf16 = device.buffer_untracked(memory_bytes)?;
        let mut arena = JointHeadArena::default();
        self.project_hidden_slice_to_memory_into(
            device,
            &mut arena,
            hidden_f32,
            0,
            total_seq_len,
            &memory_bf16,
            0,
        )?;

        // Only normalize the schema+suffix tail slice needed by `questions` + `global_vector`.
        let min_span_start = questions
            .iter()
            .flat_map(|q| {
                std::iter::once(q.question_span.0).chain(q.option_spans.iter().map(|&(s, _)| s))
            })
            .min()
            .unwrap_or(total_seq_len - 1)
            .min(total_seq_len - 1);
        let tail_rows = total_seq_len - min_span_start;
        let tail_offset_bytes = min_span_start * self.config.hidden_size * size_of::<f32>();
        let tail_len_bytes = tail_rows * self.config.hidden_size * size_of::<f32>();
        let tail_view = device.buffer_view(hidden_f32, tail_offset_bytes, tail_len_bytes)?;

        self.forward_with_memory_into(
            device,
            &mut arena,
            &memory_bf16,
            total_seq_len,
            &tail_view,
            min_span_start,
            tail_rows,
            lexical_options_f32,
            questions,
            None,
            None,
        )
    }

    /// Execute `JointSchemaHead` using pre-projected canonical BF16 `memory_bf16`
    /// (`[total_seq_len, width]`) and post-`final_norm` FP32 `tail_hidden_f32`
    /// (`[tail_rows, hidden_size]`, covering global rows
    /// `tail_start_row .. tail_start_row + tail_rows`).
    ///
    /// Returns one `Vec<f32>` of raw option logits per question in `questions` order.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_memory(
        &self,
        device: &Device,
        memory_bf16: &Buffer,
        total_seq_len: usize,
        tail_hidden_f32: &Buffer,
        tail_start_row: usize,
        tail_rows: usize,
        lexical_options_f32: &Buffer,
        questions: &[EncodedQuestion],
    ) -> Result<Vec<Vec<f32>>, JointSchemaError> {
        let mut arena = JointHeadArena::default();
        self.forward_with_memory_into(
            device,
            &mut arena,
            memory_bf16,
            total_seq_len,
            tail_hidden_f32,
            tail_start_row,
            tail_rows,
            lexical_options_f32,
            questions,
            None,
            None,
        )
    }

    /// Arena-backed variant of [`Self::forward_with_memory`], reusing `arena`
    /// scratch buffers across requests with zero per-request `MTLBuffer`
    /// allocations after warm-up.
    ///
    /// When `precomputed_norm_tail` and/or `precomputed_memory_f32` are
    /// supplied (for example from [`Self::encode_tail_setup`]), Stage 1 skips
    /// the corresponding GPU dispatches and GPU sync completely when both are
    /// present.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_with_memory_into(
        &self,
        device: &Device,
        arena: &mut JointHeadArena,
        memory_bf16: &Buffer,
        total_seq_len: usize,
        tail_hidden_f32: &Buffer,
        tail_start_row: usize,
        tail_rows: usize,
        lexical_options_f32: &Buffer,
        questions: &[EncodedQuestion],
        precomputed_norm_tail: Option<&Buffer>,
        precomputed_memory_f32: Option<&Buffer>,
    ) -> Result<Vec<Vec<f32>>, JointSchemaError> {
        let h = self.config.hidden_size;
        let w = self.config.width;
        let num_heads = self.config.heads;
        let head_dim = self.config.head_dim();

        if total_seq_len == 0 || tail_rows == 0 {
            return Err(JointSchemaError::ShapeMismatch(
                "total_seq_len and tail_rows must be greater than zero".to_owned(),
            ));
        }
        if questions.is_empty() {
            return Err(JointSchemaError::InvalidRequest(
                "forward_with_memory requires at least one question".to_owned(),
            ));
        }
        let tail_end_row = tail_start_row.checked_add(tail_rows).ok_or_else(|| {
            JointSchemaError::ShapeMismatch("tail_start_row + tail_rows overflow".into())
        })?;
        if tail_end_row > total_seq_len
            || total_seq_len - 1 < tail_start_row
            || total_seq_len > tail_end_row
        {
            return Err(JointSchemaError::ShapeMismatch(format!(
                "tail range [{tail_start_row}..{tail_end_row}) must contain final token {}",
                total_seq_len - 1
            )));
        }

        let memory_needed = total_seq_len
            .checked_mul(w)
            .and_then(|n| n.checked_mul(size_of::<u16>()))
            .ok_or_else(|| JointSchemaError::ShapeMismatch("memory_bf16 byte overflow".into()))?;
        if memory_bf16.len() < memory_needed {
            return Err(JointSchemaError::ShapeMismatch(format!(
                "memory_bf16 holds {} bytes, need at least {memory_needed}",
                memory_bf16.len()
            )));
        }

        let tail_needed = tail_rows
            .checked_mul(h)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| {
                JointSchemaError::ShapeMismatch("tail_hidden_f32 byte overflow".into())
            })?;
        if tail_hidden_f32.len() < tail_needed {
            return Err(JointSchemaError::ShapeMismatch(format!(
                "tail_hidden_f32 holds {} bytes, need at least {tail_needed}",
                tail_hidden_f32.len()
            )));
        }

        if let Some(norm_tail) = precomputed_norm_tail {
            if norm_tail.len() < tail_needed {
                return Err(JointSchemaError::ShapeMismatch(format!(
                    "precomputed_norm_tail holds {} bytes, need at least {tail_needed}",
                    norm_tail.len()
                )));
            }
        }
        let memory_f32_needed = total_seq_len
            .checked_mul(w)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| JointSchemaError::ShapeMismatch("memory_f32 byte overflow".into()))?;
        if let Some(mem_f32) = precomputed_memory_f32 {
            if mem_f32.len() < memory_f32_needed {
                return Err(JointSchemaError::ShapeMismatch(format!(
                    "precomputed_memory_f32 holds {} bytes, need at least {memory_f32_needed}",
                    mem_f32.len()
                )));
            }
        }

        let num_questions = questions.len();
        let mut option_counts = Vec::with_capacity(num_questions);
        let mut total_options = 0usize;
        for q in questions {
            let (qs, qe) = q.question_span;
            if qs >= qe || qs < tail_start_row || qe > tail_end_row {
                return Err(JointSchemaError::ShapeMismatch(format!(
                    "question '{}' span [{qs}..{qe}) outside tail range [{tail_start_row}..{tail_end_row})",
                    q.question_id
                )));
            }
            if q.option_spans.is_empty() || q.option_spans.len() != q.option_ids.len() {
                return Err(JointSchemaError::InvalidRequest(format!(
                    "question '{}' has invalid option_spans/option_ids",
                    q.question_id
                )));
            }
            for &(os, oe) in &q.option_spans {
                if os >= oe || os < tail_start_row || oe > tail_end_row {
                    return Err(JointSchemaError::ShapeMismatch(format!(
                        "question '{}' option span [{os}..{oe}) outside tail range [{tail_start_row}..{tail_end_row})",
                        q.question_id
                    )));
                }
            }
            option_counts.push(q.option_spans.len());
            total_options += q.option_spans.len();
        }

        let lexical_needed = total_options
            .checked_mul(h)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| {
                JointSchemaError::ShapeMismatch("lexical_options_f32 overflow".into())
            })?;
        if lexical_options_f32.len() < lexical_needed {
            return Err(JointSchemaError::ShapeMismatch(format!(
                "lexical_options_f32 holds {} bytes, need at least {lexical_needed}",
                lexical_options_f32.len()
            )));
        }

        // --- Stage 1: hidden_norm(tail_hidden_f32) -> pool global, question, and option contexts ---
        let need_norm = precomputed_norm_tail.is_none();
        let need_mem = precomputed_memory_f32.is_none();
        let use_gpu_decode = (total_seq_len * w * 2).is_multiple_of(4);
        if need_norm {
            ensure_arena_buffer(
                &mut arena.norm_tail,
                device,
                tail_needed,
                &mut arena.allocation_count,
            )?;
        }
        if need_mem {
            ensure_arena_buffer(
                &mut arena.memory_f32,
                device,
                memory_f32_needed,
                &mut arena.allocation_count,
            )?;
        }
        if need_norm || (need_mem && use_gpu_decode) {
            let encoder = device.encode()?;
            if need_norm {
                let norm_tail = arena.norm_tail.as_ref().expect("norm_tail ensured");
                encode_vision_layer_norm(
                    &encoder,
                    VisionNormShape::new(tail_rows, h)?,
                    tail_hidden_f32,
                    &self.weights.hidden_norm.weight,
                    &self.weights.hidden_norm.bias,
                    norm_tail,
                    LAYER_NORM_EPS,
                )?;
            }
            if need_mem && use_gpu_decode {
                let memory_f32 = arena.memory_f32.as_ref().expect("memory_f32 ensured");
                let codec_shape = StateCodecShape::packed_bf16(1, total_seq_len * w)?;
                encode_state_codec_bf16_to_f32(
                    &encoder,
                    codec_shape,
                    memory_bf16,
                    0,
                    memory_f32,
                    0,
                )?;
            }
            encoder.finish()?;
        }
        if need_mem && !use_gpu_decode {
            let raw = memory_bf16.read_range(0, memory_needed)?;
            let mut decoded = Vec::with_capacity(total_seq_len * w);
            for &chunk in raw.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                decoded.push(crate::weights::bf16_to_f32(bits));
            }
            arena
                .memory_f32
                .as_mut()
                .expect("memory_f32 ensured")
                .write_f32(&decoded)?;
        }

        let norm_tail_ref =
            precomputed_norm_tail.unwrap_or_else(|| arena.norm_tail.as_ref().expect("norm_tail"));
        let norm_tail_host = norm_tail_ref.read_range_f32(0, tail_rows * h)?;
        let global_local_row = (total_seq_len - 1) - tail_start_row;
        let global_vector = &norm_tail_host[global_local_row * h..(global_local_row + 1) * h];

        let mut question_vectors = vec![0.0_f32; num_questions * h];
        let mut option_contexts = vec![0.0_f32; total_options * h];
        let mut option_question_expanded = vec![0.0_f32; total_options * h];
        let mut opt_cursor = 0usize;

        for (qi, q) in questions.iter().enumerate() {
            let q_dst = &mut question_vectors[qi * h..(qi + 1) * h];
            mean_span_f32(
                &norm_tail_host,
                h,
                q.question_span.0 - tail_start_row,
                q.question_span.1 - tail_start_row,
                q_dst,
            );
            for &(os, oe) in &q.option_spans {
                let o_dst = &mut option_contexts[opt_cursor * h..(opt_cursor + 1) * h];
                mean_span_f32(
                    &norm_tail_host,
                    h,
                    os - tail_start_row,
                    oe - tail_start_row,
                    o_dst,
                );
                option_question_expanded[opt_cursor * h..(opt_cursor + 1) * h]
                    .copy_from_slice(q_dst);
                opt_cursor += 1;
            }
        }

        write_f32_into_arena(
            &mut arena.global_buf,
            device,
            global_vector,
            &mut arena.allocation_count,
        )?;
        write_f32_into_arena(
            &mut arena.q_vec_buf,
            device,
            &question_vectors,
            &mut arena.allocation_count,
        )?;
        write_f32_into_arena(
            &mut arena.opt_ctx_buf,
            device,
            &option_contexts,
            &mut arena.allocation_count,
        )?;
        write_f32_into_arena(
            &mut arena.opt_q_exp_buf,
            device,
            &option_question_expanded,
            &mut arena.allocation_count,
        )?;

        // Reusable scratch sized with decoupled sequence (`kv_rows`) vs
        // question/option (`query_rows`) dimensions.
        let query_rows = num_questions.max(total_options);
        arena.ensure_scratch(device, &self.config, total_seq_len, query_rows)?;

        // --- Stage 2: initial projections + all EvidenceRoutingLayers in one command buffer ---
        ensure_arena_buffer(
            &mut arena.base_fields_buf,
            device,
            num_questions * w * size_of::<f32>(),
            &mut arena.allocation_count,
        )?;
        ensure_arena_buffer(
            &mut arena.global_proj_buf,
            device,
            w * size_of::<f32>(),
            &mut arena.allocation_count,
        )?;
        ensure_arena_buffer(
            &mut arena.routed_options_buf,
            device,
            total_options * w * size_of::<f32>(),
            &mut arena.allocation_count,
        )?;
        ensure_arena_buffer(
            &mut arena.opt_lex_proj_buf,
            device,
            total_options * w * size_of::<f32>(),
            &mut arena.allocation_count,
        )?;
        ensure_arena_buffer(
            &mut arena.opt_q_proj_buf,
            device,
            total_options * w * size_of::<f32>(),
            &mut arena.allocation_count,
        )?;

        let memory_f32_buf = precomputed_memory_f32
            .cloned()
            .unwrap_or_else(|| arena.memory_f32.as_ref().expect("memory_f32").clone());

        {
            let scratch = arena.scratch.as_ref().expect("scratch ensured");
            let q_vec_buf = arena.q_vec_buf.as_ref().expect("q_vec_buf ensured");
            let base_fields_buf = arena
                .base_fields_buf
                .as_ref()
                .expect("base_fields_buf ensured");
            let global_buf = arena.global_buf.as_ref().expect("global_buf ensured");
            let global_proj_buf = arena
                .global_proj_buf
                .as_ref()
                .expect("global_proj_buf ensured");
            let opt_ctx_buf = arena.opt_ctx_buf.as_ref().expect("opt_ctx_buf ensured");
            let routed_options_buf = arena
                .routed_options_buf
                .as_ref()
                .expect("routed_options_buf ensured");
            let opt_lex_proj_buf = arena
                .opt_lex_proj_buf
                .as_ref()
                .expect("opt_lex_proj_buf ensured");
            let opt_q_exp_buf = arena.opt_q_exp_buf.as_ref().expect("opt_q_exp_buf ensured");
            let opt_q_proj_buf = arena
                .opt_q_proj_buf
                .as_ref()
                .expect("opt_q_proj_buf ensured");

            let encoder = device.encode()?;
            self.encode_linear(
                device,
                &encoder,
                num_questions,
                w,
                h,
                q_vec_buf,
                &self.weights.question_projection,
                None,
                base_fields_buf,
                false,
                scratch,
            )?;
            self.encode_linear(
                device,
                &encoder,
                1,
                w,
                h,
                global_buf,
                &self.weights.global_projection,
                None,
                global_proj_buf,
                false,
                scratch,
            )?;
            self.encode_linear(
                device,
                &encoder,
                total_options,
                w,
                h,
                opt_ctx_buf,
                &self.weights.option_context_projection,
                None,
                routed_options_buf,
                false,
                scratch,
            )?;
            self.encode_linear(
                device,
                &encoder,
                total_options,
                w,
                h,
                lexical_options_f32,
                &self.weights.option_lexical_projection,
                None,
                opt_lex_proj_buf,
                false,
                scratch,
            )?;
            self.encode_linear(
                device,
                &encoder,
                total_options,
                w,
                h,
                opt_q_exp_buf,
                &self.weights.option_question_projection,
                None,
                opt_q_proj_buf,
                false,
                scratch,
            )?;
            encode_add(
                &encoder,
                routed_options_buf,
                opt_lex_proj_buf,
                routed_options_buf,
                total_options * w,
            )?;
            encode_add(
                &encoder,
                routed_options_buf,
                opt_q_proj_buf,
                routed_options_buf,
                total_options * w,
            )?;

            for layer in &self.weights.evidence_layers {
                self.encode_cross_attn_block(
                    device,
                    &encoder,
                    routed_options_buf,
                    total_options,
                    &memory_f32_buf,
                    total_seq_len,
                    &layer.query_norm,
                    Some(&layer.memory_norm),
                    &layer.attention,
                    num_heads,
                    head_dim,
                    scratch,
                )?;
                self.encode_ffn_block(
                    device,
                    &encoder,
                    routed_options_buf,
                    total_options,
                    &layer.feedforward_norm,
                    &layer.ff_up,
                    &layer.ff_down,
                    scratch,
                )?;
            }

            encoder.finish()?;
        }

        // --- Stage 3: per-question softmax-weighted option_summaries -> fields init ---
        let routed_options_host = arena
            .routed_options_buf
            .as_ref()
            .expect("routed_options_buf")
            .read_range_f32(0, total_options * w)?;
        let base_fields_host = arena
            .base_fields_buf
            .as_ref()
            .expect("base_fields_buf")
            .read_range_f32(0, num_questions * w)?;
        let global_proj_host = arena
            .global_proj_buf
            .as_ref()
            .expect("global_proj_buf")
            .read_range_f32(0, w)?;

        let inv_sqrt_w = 1.0_f64 / (w as f64).sqrt();
        let mut option_summaries = vec![0.0_f32; num_questions * w];
        let mut pre_added_fields = vec![0.0_f32; num_questions * w];
        let mut opt_start = 0usize;

        for (qi, q) in questions.iter().enumerate() {
            let n_opts = option_counts[qi];
            let field = &base_fields_host[qi * w..(qi + 1) * w];
            let mut scores = Vec::with_capacity(n_opts);
            let mut max_score = f64::NEG_INFINITY;
            for oi in 0..n_opts {
                let opt = &routed_options_host[(opt_start + oi) * w..(opt_start + oi + 1) * w];
                let mut dot = 0.0_f64;
                for c in 0..w {
                    dot += f64::from(opt[c]) * f64::from(field[c]);
                }
                let s = dot * inv_sqrt_w;
                if s > max_score {
                    max_score = s;
                }
                scores.push(s);
            }
            let mut weights_sum = 0.0_f64;
            for s in &mut scores {
                *s = (*s - max_score).exp();
                weights_sum += *s;
            }
            let inv_sum = 1.0_f64 / weights_sum;
            let summary_dst = &mut option_summaries[qi * w..(qi + 1) * w];
            for c in 0..w {
                let mut acc = 0.0_f64;
                for (oi, &weight) in scores.iter().enumerate() {
                    let opt_val = routed_options_host[(opt_start + oi) * w + c];
                    acc += (weight * inv_sum) * f64::from(opt_val);
                }
                summary_dst[c] = acc as f32;
            }

            let type_idx = q.question_type.embedding_index();
            let type_emb = &self.weights.type_embedding[type_idx * w..(type_idx + 1) * w];
            let pre_dst = &mut pre_added_fields[qi * w..(qi + 1) * w];
            for c in 0..w {
                pre_dst[c] = field[c] + global_proj_host[c] + type_emb[c];
            }
            opt_start += n_opts;
        }

        write_f32_into_arena(
            &mut arena.option_summaries_buf,
            device,
            &option_summaries,
            &mut arena.allocation_count,
        )?;
        write_f32_into_arena(
            &mut arena.pre_added_fields_buf,
            device,
            &pre_added_fields,
            &mut arena.allocation_count,
        )?;
        ensure_arena_buffer(
            &mut arena.fields_buf,
            device,
            num_questions * w * size_of::<f32>(),
            &mut arena.allocation_count,
        )?;
        ensure_arena_buffer(
            &mut arena.normed_fields_buf,
            device,
            num_questions * w * size_of::<f32>(),
            &mut arena.allocation_count,
        )?;
        ensure_arena_buffer(
            &mut arena.normed_options_buf,
            device,
            total_options * w * size_of::<f32>(),
            &mut arena.allocation_count,
        )?;

        // --- Stage 4: option_summary_norm + TransformerDecoderLayers + field_norm + option_norm ---
        {
            let scratch = arena.scratch.as_ref().expect("scratch ensured");
            let option_summaries_buf = arena
                .option_summaries_buf
                .as_ref()
                .expect("option_summaries_buf ensured");
            let pre_added_fields_buf = arena
                .pre_added_fields_buf
                .as_ref()
                .expect("pre_added_fields_buf ensured");
            let fields_buf = arena.fields_buf.as_ref().expect("fields_buf ensured");
            let normed_fields_buf = arena
                .normed_fields_buf
                .as_ref()
                .expect("normed_fields_buf ensured");
            let routed_options_buf = arena
                .routed_options_buf
                .as_ref()
                .expect("routed_options_buf ensured");
            let normed_options_buf = arena
                .normed_options_buf
                .as_ref()
                .expect("normed_options_buf ensured");

            let encoder = device.encode()?;
            encode_vision_layer_norm(
                &encoder,
                VisionNormShape::new(num_questions, w)?,
                option_summaries_buf,
                &self.weights.option_summary_norm.weight,
                &self.weights.option_summary_norm.bias,
                fields_buf,
                LAYER_NORM_EPS,
            )?;
            encode_add(
                &encoder,
                fields_buf,
                pre_added_fields_buf,
                fields_buf,
                num_questions * w,
            )?;

            for layer in &self.weights.decoder_layers {
                // 1. Bidirectional self-attention over fields (`Q_rows = KV_rows = num_questions`).
                self.encode_self_attn_block(
                    device,
                    &encoder,
                    fields_buf,
                    num_questions,
                    &layer.norm1,
                    &layer.self_attn,
                    num_heads,
                    head_dim,
                    scratch,
                )?;
                // 2. Cross-attention over full `memory` (`Q_rows = num_questions, KV_rows = total_seq_len`).
                self.encode_cross_attn_block(
                    device,
                    &encoder,
                    fields_buf,
                    num_questions,
                    &memory_f32_buf,
                    total_seq_len,
                    &layer.norm2,
                    None,
                    &layer.multihead_attn,
                    num_heads,
                    head_dim,
                    scratch,
                )?;
                // 3. Pre-LN feed-forward with exact `GELU(erf)`.
                self.encode_ffn_block(
                    device,
                    &encoder,
                    fields_buf,
                    num_questions,
                    &layer.norm3,
                    &layer.linear1,
                    &layer.linear2,
                    scratch,
                )?;
            }

            encode_vision_layer_norm(
                &encoder,
                VisionNormShape::new(num_questions, w)?,
                fields_buf,
                &self.weights.field_norm.weight,
                &self.weights.field_norm.bias,
                normed_fields_buf,
                LAYER_NORM_EPS,
            )?;
            encode_vision_layer_norm(
                &encoder,
                VisionNormShape::new(total_options, w)?,
                routed_options_buf,
                &self.weights.option_norm.weight,
                &self.weights.option_norm.bias,
                normed_options_buf,
                LAYER_NORM_EPS,
            )?;

            encoder.finish()?;
        }

        // --- Stage 5: residual_scorer MLP + lexical prior + cosine + gated combination ---
        let normed_fields_host = arena
            .normed_fields_buf
            .as_ref()
            .expect("normed_fields_buf")
            .read_range_f32(0, num_questions * w)?;
        let normed_options_host = arena
            .normed_options_buf
            .as_ref()
            .expect("normed_options_buf")
            .read_range_f32(0, total_options * w)?;
        let lexical_options_host = lexical_options_f32.read_range_f32(0, total_options * h)?;

        let mut features = vec![0.0_f32; total_options * (w * 4)];
        let mut opt_idx = 0usize;
        for (qi, &n_opts) in option_counts.iter().enumerate() {
            let field = &normed_fields_host[qi * w..(qi + 1) * w];
            for _ in 0..n_opts {
                let opt = &normed_options_host[opt_idx * w..(opt_idx + 1) * w];
                let dst = &mut features[opt_idx * (w * 4)..(opt_idx + 1) * (w * 4)];
                for c in 0..w {
                    let f = field[c];
                    let o = opt[c];
                    dst[c] = f;
                    dst[w + c] = o;
                    dst[2 * w + c] = f * o;
                    dst[3 * w + c] = (f - o).abs();
                }
                opt_idx += 1;
            }
        }

        write_f32_into_arena(
            &mut arena.features_buf,
            device,
            &features,
            &mut arena.allocation_count,
        )?;
        ensure_arena_buffer(
            &mut arena.residual_mid_buf,
            device,
            total_options * w * size_of::<f32>(),
            &mut arena.allocation_count,
        )?;
        ensure_arena_buffer(
            &mut arena.residual_out_buf,
            device,
            total_options * size_of::<f32>(),
            &mut arena.allocation_count,
        )?;

        {
            let scratch = arena.scratch.as_ref().expect("scratch ensured");
            let features_buf = arena.features_buf.as_ref().expect("features_buf ensured");
            let residual_mid_buf = arena
                .residual_mid_buf
                .as_ref()
                .expect("residual_mid_buf ensured");
            let residual_out_buf = arena
                .residual_out_buf
                .as_ref()
                .expect("residual_out_buf ensured");

            let encoder = device.encode()?;
            if self.use_tensor_ops(device, total_options, w, w * 4) {
                encode_f32_to_bf16(
                    &encoder,
                    features_buf,
                    &scratch.x_bf16,
                    total_options,
                    w * 4,
                )?;
                encode_bf16_matmul_tensor_epilogue(
                    &encoder,
                    BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL,
                    total_options,
                    w,
                    w * 4,
                    &scratch.x_bf16,
                    &self.weights.residual_scorer_in.weight,
                    &self.weights.residual_scorer_in.bias,
                    &scratch.ff_bf16,
                )?;
                let codec_shape = StateCodecShape::packed_bf16(1, total_options * w)?;
                encode_state_codec_bf16_to_f32(
                    &encoder,
                    codec_shape,
                    &scratch.ff_bf16,
                    0,
                    residual_mid_buf,
                    0,
                )?;
            } else {
                self.encode_linear(
                    device,
                    &encoder,
                    total_options,
                    w,
                    w * 4,
                    features_buf,
                    &self.weights.residual_scorer_in.weight,
                    Some(&self.weights.residual_scorer_in.bias),
                    residual_mid_buf,
                    false,
                    scratch,
                )?;
                encode_vision_gelu(
                    &encoder,
                    VISION_GELU_EXACT_KERNEL,
                    total_options * w,
                    residual_mid_buf,
                    residual_mid_buf,
                )?;
            }
            // Final scalar projection `[total_options, width] -> [total_options, 1]`.
            self.encode_linear(
                device,
                &encoder,
                total_options,
                1,
                w,
                residual_mid_buf,
                &self.weights.residual_scorer_out.weight,
                Some(&self.weights.residual_scorer_out.bias),
                residual_out_buf,
                false,
                scratch,
            )?;
            encoder.finish()?;
        }

        let residuals_host = arena
            .residual_out_buf
            .as_ref()
            .expect("residual_out_buf")
            .read_range_f32(0, total_options)?;
        let prior_scale = f64::from(self.weights.prior_scale());
        let joint_scale = f64::from(self.weights.joint_scale());
        let gate = f64::from(self.weights.residual_gate_weight());

        let mut all_logits = Vec::with_capacity(num_questions);
        let mut cursor = 0usize;
        for (qi, &n_opts) in option_counts.iter().enumerate() {
            let q_vec = &question_vectors[qi * h..(qi + 1) * h];
            let anchor = normalize_sum_f64(q_vec, global_vector);
            let field = &normed_fields_host[qi * w..(qi + 1) * w];
            let mut q_logits = Vec::with_capacity(n_opts);
            for _ in 0..n_opts {
                let lex = &lexical_options_host[cursor * h..(cursor + 1) * h];
                let opt = &normed_options_host[cursor * w..(cursor + 1) * w];

                let lex_norm = normalize_f64(lex);
                let mut prior_dot = 0.0_f64;
                for c in 0..h {
                    prior_dot += lex_norm[c] * anchor[c];
                }
                let prior = prior_scale * prior_dot;
                let cosine = cosine_similarity_f64(field, opt);
                let residual = f64::from(residuals_host[cursor]);
                let joint = joint_scale * cosine + residual;
                q_logits.push((prior + gate * joint) as f32);
                cursor += 1;
            }
            all_logits.push(q_logits);
        }

        Ok(all_logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_linear(
        &self,
        device: &Device,
        encoder: &Encoder<'_>,
        rows: usize,
        out_features: usize,
        in_features: usize,
        x_f32: &Buffer,
        weight_bf16: &Buffer,
        bias_f32: Option<&Buffer>,
        out_f32: &Buffer,
        add_residual: bool,
        scratch: &HeadScratch,
    ) -> Result<(), JointSchemaError> {
        if self.use_tensor_ops(device, rows, out_features, in_features) {
            encode_f32_to_bf16(encoder, x_f32, &scratch.x_bf16, rows, in_features)?;
            match (bias_f32, add_residual) {
                (Some(bias), true) => {
                    encode_bf16_matmul_tensor_epilogue(
                        encoder,
                        BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
                        rows,
                        out_features,
                        in_features,
                        &scratch.x_bf16,
                        weight_bf16,
                        bias,
                        out_f32,
                    )?;
                }
                (Some(bias), false) => {
                    encode_bf16_matmul_tensor_epilogue(
                        encoder,
                        BF16_TENSOR_BIAS_F32_KERNEL,
                        rows,
                        out_features,
                        in_features,
                        &scratch.x_bf16,
                        weight_bf16,
                        bias,
                        out_f32,
                    )?;
                }
                (None, false) => {
                    encode_bf16_matmul_tensor_strided(
                        encoder,
                        rows,
                        out_features,
                        in_features,
                        &scratch.x_bf16,
                        weight_bf16,
                        out_f32,
                        0,
                        out_features,
                    )?;
                }
                (None, true) => {
                    encode_bf16_matmul_tensor_strided(
                        encoder,
                        rows,
                        out_features,
                        in_features,
                        &scratch.x_bf16,
                        weight_bf16,
                        &scratch.tmp_out,
                        0,
                        out_features,
                    )?;
                    encode_add(
                        encoder,
                        out_f32,
                        &scratch.tmp_out,
                        out_f32,
                        rows * out_features,
                    )?;
                }
            }
            return Ok(());
        }

        // Portable Metal 3.1 path (Apple7–Apple9, ForceTileFallback, or small rows / narrow N).
        let target = if add_residual {
            &scratch.tmp_out
        } else {
            out_f32
        };
        let shape = Bf16TileShape::new(rows, in_features, out_features)?;
        if rows >= BF16_MMA_MIN_ROWS && device.supports_bf16_mma() {
            encode_bf16_matmul_mma(encoder, shape, x_f32, weight_bf16, target)?;
        } else {
            encode_bf16_tile_matmul_force_portable(
                encoder,
                shape,
                x_f32,
                weight_bf16,
                &scratch.tile_partial,
                target,
            )?;
        }
        if let Some(bias) = bias_f32 {
            encode_vision_bias(
                encoder,
                VisionBiasShape::new(rows, out_features)?,
                target,
                bias,
                target,
            )?;
        }
        if add_residual {
            encode_add(encoder, out_f32, target, out_f32, rows * out_features)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_self_attn_block(
        &self,
        device: &Device,
        encoder: &Encoder<'_>,
        x_f32: &Buffer,
        rows: usize,
        norm: &LayerNormWeights,
        attn: &MultiheadAttentionWeights,
        num_heads: usize,
        head_dim: usize,
        scratch: &HeadScratch,
    ) -> Result<(), JointSchemaError> {
        let w = self.config.width;
        if self.use_tensor_ops(device, rows, w, w) {
            encode_vision_layer_norm_bf16(
                encoder,
                VisionNormShape::new(rows, w)?,
                x_f32,
                &norm.weight,
                &norm.bias,
                &scratch.x_bf16,
                LAYER_NORM_EPS,
            )?;
            for (proj, dst) in [
                (&attn.q, &scratch.q),
                (&attn.k, &scratch.k),
                (&attn.v, &scratch.v),
            ] {
                encode_bf16_matmul_tensor_epilogue(
                    encoder,
                    BF16_TENSOR_BIAS_F32_KERNEL,
                    rows,
                    w,
                    w,
                    &scratch.x_bf16,
                    &proj.weight,
                    &proj.bias,
                    dst,
                )?;
            }
        } else {
            encode_vision_layer_norm(
                encoder,
                VisionNormShape::new(rows, w)?,
                x_f32,
                &norm.weight,
                &norm.bias,
                &scratch.norm_q,
                LAYER_NORM_EPS,
            )?;
            let shape = Bf16TileShape::new(rows, w, w)?;
            let use_mma = rows >= BF16_MMA_MIN_ROWS && device.supports_bf16_mma();
            for (proj, dst) in [
                (&attn.q, &scratch.q),
                (&attn.k, &scratch.k),
                (&attn.v, &scratch.v),
            ] {
                if use_mma {
                    encode_bf16_matmul_mma(encoder, shape, &scratch.norm_q, &proj.weight, dst)?;
                } else {
                    encode_bf16_tile_matmul_force_portable(
                        encoder,
                        shape,
                        &scratch.norm_q,
                        &proj.weight,
                        &scratch.tile_partial,
                        dst,
                    )?;
                }
                encode_vision_bias(
                    encoder,
                    VisionBiasShape::new(rows, w)?,
                    dst,
                    &proj.bias,
                    dst,
                )?;
            }
        }

        let attn_args = CrossAttnArgs::new(rows, rows, num_heads, head_dim)?;
        encode_cross_attn_f32(
            encoder,
            attn_args,
            &scratch.q,
            &scratch.k,
            &scratch.v,
            &scratch.attn_out,
        )?;
        self.encode_linear(
            device,
            encoder,
            rows,
            w,
            w,
            &scratch.attn_out,
            &attn.out_proj.weight,
            Some(&attn.out_proj.bias),
            x_f32,
            true,
            scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_cross_attn_block(
        &self,
        device: &Device,
        encoder: &Encoder<'_>,
        queries_f32: &Buffer,
        q_rows: usize,
        memory_f32: &Buffer,
        kv_rows: usize,
        query_norm: &LayerNormWeights,
        memory_norm: Option<&LayerNormWeights>,
        attn: &MultiheadAttentionWeights,
        num_heads: usize,
        head_dim: usize,
        scratch: &HeadScratch,
    ) -> Result<(), JointSchemaError> {
        let w = self.config.width;

        // Project Q from `query_norm(queries_f32)`.
        if self.use_tensor_ops(device, q_rows, w, w) {
            encode_vision_layer_norm_bf16(
                encoder,
                VisionNormShape::new(q_rows, w)?,
                queries_f32,
                &query_norm.weight,
                &query_norm.bias,
                &scratch.x_bf16,
                LAYER_NORM_EPS,
            )?;
            encode_bf16_matmul_tensor_epilogue(
                encoder,
                BF16_TENSOR_BIAS_F32_KERNEL,
                q_rows,
                w,
                w,
                &scratch.x_bf16,
                &attn.q.weight,
                &attn.q.bias,
                &scratch.q,
            )?;
        } else {
            encode_vision_layer_norm(
                encoder,
                VisionNormShape::new(q_rows, w)?,
                queries_f32,
                &query_norm.weight,
                &query_norm.bias,
                &scratch.norm_q,
                LAYER_NORM_EPS,
            )?;
            let shape = Bf16TileShape::new(q_rows, w, w)?;
            if q_rows >= BF16_MMA_MIN_ROWS && device.supports_bf16_mma() {
                encode_bf16_matmul_mma(
                    encoder,
                    shape,
                    &scratch.norm_q,
                    &attn.q.weight,
                    &scratch.q,
                )?;
            } else {
                encode_bf16_tile_matmul_force_portable(
                    encoder,
                    shape,
                    &scratch.norm_q,
                    &attn.q.weight,
                    &scratch.tile_partial,
                    &scratch.q,
                )?;
            }
            encode_vision_bias(
                encoder,
                VisionBiasShape::new(q_rows, w)?,
                &scratch.q,
                &attn.q.bias,
                &scratch.q,
            )?;
        }

        // Project K and V from `memory_norm(memory_f32)` (or raw `memory_f32` in decoder layers)
        // in `KV_PROJ_CHUNK_ROWS` row chunks so `norm_kv` and `x_bf16` stay bounded at long
        // context while requests with `kv_rows <= KV_PROJ_CHUNK_ROWS` run in one chunk.
        let kv_use_tensor = self.use_tensor_ops(device, kv_rows, w, w);
        let mut row_start = 0usize;
        while row_start < kv_rows {
            let chunk_rows = (kv_rows - row_start).min(KV_PROJ_CHUNK_ROWS);
            let single_chunk = row_start == 0 && chunk_rows == kv_rows;
            let chunk_offset_bytes = row_start * w * size_of::<f32>();
            let chunk_len_bytes = chunk_rows * w * size_of::<f32>();

            let mem_view = if single_chunk {
                None
            } else {
                Some(device.buffer_view(memory_f32, chunk_offset_bytes, chunk_len_bytes)?)
            };
            let k_view = if single_chunk {
                None
            } else {
                Some(device.buffer_view(&scratch.k, chunk_offset_bytes, chunk_len_bytes)?)
            };
            let v_view = if single_chunk {
                None
            } else {
                Some(device.buffer_view(&scratch.v, chunk_offset_bytes, chunk_len_bytes)?)
            };
            let mem_chunk = mem_view.as_ref().unwrap_or(memory_f32);
            let k_dst = k_view.as_ref().unwrap_or(&scratch.k);
            let v_dst = v_view.as_ref().unwrap_or(&scratch.v);

            if kv_use_tensor {
                if let Some(m_norm) = memory_norm {
                    encode_vision_layer_norm_bf16(
                        encoder,
                        VisionNormShape::new(chunk_rows, w)?,
                        mem_chunk,
                        &m_norm.weight,
                        &m_norm.bias,
                        &scratch.x_bf16,
                        LAYER_NORM_EPS,
                    )?;
                } else {
                    encode_f32_to_bf16(encoder, mem_chunk, &scratch.x_bf16, chunk_rows, w)?;
                }
                encode_bf16_matmul_tensor_epilogue(
                    encoder,
                    BF16_TENSOR_BIAS_F32_KERNEL,
                    chunk_rows,
                    w,
                    w,
                    &scratch.x_bf16,
                    &attn.k.weight,
                    &attn.k.bias,
                    k_dst,
                )?;
                encode_bf16_matmul_tensor_epilogue(
                    encoder,
                    BF16_TENSOR_BIAS_F32_KERNEL,
                    chunk_rows,
                    w,
                    w,
                    &scratch.x_bf16,
                    &attn.v.weight,
                    &attn.v.bias,
                    v_dst,
                )?;
            } else {
                let kv_src = if let Some(m_norm) = memory_norm {
                    encode_vision_layer_norm(
                        encoder,
                        VisionNormShape::new(chunk_rows, w)?,
                        mem_chunk,
                        &m_norm.weight,
                        &m_norm.bias,
                        &scratch.norm_kv,
                        LAYER_NORM_EPS,
                    )?;
                    &scratch.norm_kv
                } else {
                    mem_chunk
                };
                let shape = Bf16TileShape::new(chunk_rows, w, w)?;
                let use_mma = chunk_rows >= BF16_MMA_MIN_ROWS && device.supports_bf16_mma();
                for (proj, dst) in [(&attn.k, k_dst), (&attn.v, v_dst)] {
                    if use_mma {
                        encode_bf16_matmul_mma(encoder, shape, kv_src, &proj.weight, dst)?;
                    } else {
                        encode_bf16_tile_matmul_force_portable(
                            encoder,
                            shape,
                            kv_src,
                            &proj.weight,
                            &scratch.tile_partial,
                            dst,
                        )?;
                    }
                    encode_vision_bias(
                        encoder,
                        VisionBiasShape::new(chunk_rows, w)?,
                        dst,
                        &proj.bias,
                        dst,
                    )?;
                }
            }

            row_start += chunk_rows;
        }

        // Unmasked bidirectional cross-attention `[q_rows, num_heads, head_dim] x [kv_rows, num_heads, head_dim]`.
        let attn_args = CrossAttnArgs::new(q_rows, kv_rows, num_heads, head_dim)?;
        encode_cross_attn_f32(
            encoder,
            attn_args,
            &scratch.q,
            &scratch.k,
            &scratch.v,
            &scratch.attn_out,
        )?;

        // Output projection + residual into `queries_f32`.
        self.encode_linear(
            device,
            encoder,
            q_rows,
            w,
            w,
            &scratch.attn_out,
            &attn.out_proj.weight,
            Some(&attn.out_proj.bias),
            queries_f32,
            true,
            scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_ffn_block(
        &self,
        device: &Device,
        encoder: &Encoder<'_>,
        x_f32: &Buffer,
        rows: usize,
        norm: &LayerNormWeights,
        up: &LinearBiasWeights,
        down: &LinearBiasWeights,
        scratch: &HeadScratch,
    ) -> Result<(), JointSchemaError> {
        let w = self.config.width;
        let ff = self.config.feedforward;

        if self.use_tensor_ops(device, rows, ff, w) && self.use_tensor_ops(device, rows, w, ff) {
            encode_vision_layer_norm_bf16(
                encoder,
                VisionNormShape::new(rows, w)?,
                x_f32,
                &norm.weight,
                &norm.bias,
                &scratch.x_bf16,
                LAYER_NORM_EPS,
            )?;
            encode_bf16_matmul_tensor_epilogue(
                encoder,
                BF16_TENSOR_BIAS_GELU_ERF_BF16_KERNEL,
                rows,
                ff,
                w,
                &scratch.x_bf16,
                &up.weight,
                &up.bias,
                &scratch.ff_bf16,
            )?;
            encode_bf16_matmul_tensor_epilogue(
                encoder,
                BF16_TENSOR_BIAS_RESIDUAL_F32_KERNEL,
                rows,
                w,
                ff,
                &scratch.ff_bf16,
                &down.weight,
                &down.bias,
                x_f32,
            )?;
            return Ok(());
        }

        encode_vision_layer_norm(
            encoder,
            VisionNormShape::new(rows, w)?,
            x_f32,
            &norm.weight,
            &norm.bias,
            &scratch.norm_q,
            LAYER_NORM_EPS,
        )?;
        self.encode_linear(
            device,
            encoder,
            rows,
            ff,
            w,
            &scratch.norm_q,
            &up.weight,
            Some(&up.bias),
            &scratch.ff_f32,
            false,
            scratch,
        )?;
        encode_vision_gelu(
            encoder,
            VISION_GELU_EXACT_KERNEL,
            rows * ff,
            &scratch.ff_f32,
            &scratch.ff_f32,
        )?;
        self.encode_linear(
            device,
            encoder,
            rows,
            w,
            ff,
            &scratch.ff_f32,
            &down.weight,
            Some(&down.bias),
            x_f32,
            true,
            scratch,
        )
    }
}

/// Call portable `bf16_tile_matmul_partial` + `bf16_tile_matmul_reduce` without
/// allowing `encode_bf16_tile_matmul`'s internal `rows >= 32` TensorOps shortcut
/// to fire when `ForceTileFallback` is active.
fn encode_bf16_tile_matmul_force_portable(
    encoder: &Encoder<'_>,
    shape: Bf16TileShape,
    x: &Buffer,
    weight: &Buffer,
    partial: &Buffer,
    out: &Buffer,
) -> Result<(), JointSchemaError> {
    if shape.rows < BF16_MMA_MIN_ROWS {
        encode_bf16_tile_matmul(encoder, shape, x, weight, partial, out)?;
        return Ok(());
    }
    // Chunk into slices of `BF16_MMA_MIN_ROWS - 1` (never hits TensorOps) if MMA is unavailable.
    let chunk_cap = BF16_MMA_MIN_ROWS - 1;
    let mut row = 0usize;
    while row < shape.rows {
        let rows_here = (shape.rows - row).min(chunk_cap);
        let sub_shape = Bf16TileShape::new(rows_here, shape.in_features, shape.out_features)?;
        let x_view = encoder.device().buffer_view(
            x,
            row * shape.in_features * size_of::<f32>(),
            rows_here * shape.in_features * size_of::<f32>(),
        )?;
        let out_view = encoder.device().buffer_view(
            out,
            row * shape.out_features * size_of::<f32>(),
            rows_here * shape.out_features * size_of::<f32>(),
        )?;
        encode_bf16_tile_matmul(encoder, sub_shape, &x_view, weight, partial, &out_view)?;
        row += rows_here;
    }
    Ok(())
}

fn write_f32_slice_as_bf16_to_buffer(
    device: &Device,
    src_f32: &Buffer,
    elements: usize,
    dst_bf16: &Buffer,
    dst_offset_bytes: usize,
) -> Result<(), JointSchemaError> {
    let values = src_f32.read_range_f32(0, elements)?;
    let mut bf16_bytes = Vec::with_capacity(elements * size_of::<u16>());
    for v in values {
        bf16_bytes.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
    }
    let mut dst_view =
        device.buffer_view(dst_bf16, dst_offset_bytes, elements * size_of::<u16>())?;
    dst_view.write_bytes(&bf16_bytes)?;
    Ok(())
}

fn grow_scratch_buffer(
    buf: &mut Buffer,
    device: &Device,
    needed_bytes: usize,
    alloc_count: &mut usize,
) -> Result<(), JointSchemaError> {
    let bytes = needed_bytes.max(16);
    if buf.len() < bytes {
        *buf = device.buffer_untracked(bytes)?;
        *alloc_count += 1;
    }
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct HeadScratchLayout {
    x_bf16: usize,
    ff_bf16: usize,
    ff_f32: usize,
    norm_q: usize,
    norm_kv: usize,
    q: usize,
    kv: usize,
    attn_out: usize,
    tmp_out: usize,
    tile_partial: usize,
}

impl HeadScratchLayout {
    fn compute(
        config: &JointHeadConfig,
        kv_rows: usize,
        query_rows: usize,
    ) -> Result<Self, JointSchemaError> {
        config.validate()?;
        if kv_rows == 0 || query_rows == 0 {
            return Err(JointSchemaError::ShapeMismatch(
                "HeadScratch requires kv_rows > 0 and query_rows > 0".to_owned(),
            ));
        }
        let checked_bytes = |rows: usize, cols: usize, elem_bytes: usize, label: &str| {
            rows.checked_mul(cols)
                .and_then(|n| n.checked_mul(elem_bytes))
                .map(|bytes| bytes.max(16))
                .ok_or_else(|| JointSchemaError::ShapeMismatch(format!("{label} byte overflow")))
        };

        let h = config.hidden_size;
        let w = config.width;
        let ff = config.feedforward;
        let query_max_in = h.max(w * 4).max(ff);
        let query_max_out = ff.max(w);

        let padded_query_rows = query_rows.checked_next_multiple_of(64).ok_or_else(|| {
            JointSchemaError::ShapeMismatch("padded_query_rows overflow".to_owned())
        })?;
        let kv_proj_chunk_rows = kv_rows.min(KV_PROJ_CHUNK_ROWS);
        let padded_kv_chunk_rows =
            kv_proj_chunk_rows
                .checked_next_multiple_of(64)
                .ok_or_else(|| {
                    JointSchemaError::ShapeMismatch("padded_kv_chunk_rows overflow".to_owned())
                })?;

        let x_bf16_query =
            checked_bytes(padded_query_rows, query_max_in, size_of::<u16>(), "x_bf16")?;
        let x_bf16_kv = checked_bytes(padded_kv_chunk_rows, w, size_of::<u16>(), "x_bf16_kv")?;
        let x_bf16 = x_bf16_query.max(x_bf16_kv);

        let ff_bf16 = checked_bytes(
            padded_query_rows,
            query_max_out,
            size_of::<u16>(),
            "ff_bf16",
        )?;
        let ff_f32 = checked_bytes(query_rows, query_max_out, size_of::<f32>(), "ff_f32")?;
        let norm_q = checked_bytes(query_rows, w, size_of::<f32>(), "norm_q")?;
        let norm_kv = checked_bytes(kv_proj_chunk_rows, w, size_of::<f32>(), "norm_kv")?;
        let q = checked_bytes(query_rows, w, size_of::<f32>(), "q")?;
        let kv = checked_bytes(kv_rows.max(query_rows), w, size_of::<f32>(), "kv")?;
        let attn_out = checked_bytes(query_rows, w, size_of::<f32>(), "attn_out")?;
        // `tmp_out` is used exclusively by `add_residual = true` projections, all of
        // which write width-sized `[query_rows, width]` outputs.
        let tmp_out = checked_bytes(query_rows, w, size_of::<f32>(), "tmp_out")?;
        let mut tile_partial = 16usize;
        for (in_f, out_f) in [(h, w), (w, w), (w, ff), (ff, w), (w * 4, w), (w, 1)] {
            tile_partial = tile_partial.max(Bf16TileShape::new(1, in_f, out_f)?.partial_bytes()?);
        }

        Ok(Self {
            x_bf16,
            ff_bf16,
            ff_f32,
            norm_q,
            norm_kv,
            q,
            kv,
            attn_out,
            tmp_out,
            tile_partial,
        })
    }

    const fn bytes(&self) -> HeadScratchBytes {
        HeadScratchBytes {
            kv_bytes: self.kv * 2,
            non_kv_bytes: self.x_bf16
                + self.ff_bf16
                + self.ff_f32
                + self.norm_q
                + self.norm_kv
                + self.q
                + self.attn_out
                + self.tmp_out
                + self.tile_partial,
        }
    }
}

struct HeadScratch {
    x_bf16: Buffer,
    ff_bf16: Buffer,
    ff_f32: Buffer,
    norm_q: Buffer,
    norm_kv: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn_out: Buffer,
    tmp_out: Buffer,
    tile_partial: Buffer,
}

impl HeadScratch {
    fn ensure_grow(
        slot: &mut Option<Self>,
        device: &Device,
        layout: HeadScratchLayout,
        alloc_count: &mut usize,
    ) -> Result<(), JointSchemaError> {
        if let Some(existing) = slot.as_mut() {
            grow_scratch_buffer(&mut existing.x_bf16, device, layout.x_bf16, alloc_count)?;
            grow_scratch_buffer(&mut existing.ff_bf16, device, layout.ff_bf16, alloc_count)?;
            grow_scratch_buffer(&mut existing.ff_f32, device, layout.ff_f32, alloc_count)?;
            grow_scratch_buffer(&mut existing.norm_q, device, layout.norm_q, alloc_count)?;
            grow_scratch_buffer(&mut existing.norm_kv, device, layout.norm_kv, alloc_count)?;
            grow_scratch_buffer(&mut existing.q, device, layout.q, alloc_count)?;
            grow_scratch_buffer(&mut existing.k, device, layout.kv, alloc_count)?;
            grow_scratch_buffer(&mut existing.v, device, layout.kv, alloc_count)?;
            grow_scratch_buffer(&mut existing.attn_out, device, layout.attn_out, alloc_count)?;
            grow_scratch_buffer(&mut existing.tmp_out, device, layout.tmp_out, alloc_count)?;
            grow_scratch_buffer(
                &mut existing.tile_partial,
                device,
                layout.tile_partial,
                alloc_count,
            )?;
            return Ok(());
        }

        let mut alloc = |bytes: usize| -> Result<Buffer, JointSchemaError> {
            *alloc_count += 1;
            Ok(device.buffer_untracked(bytes.max(16))?)
        };
        *slot = Some(Self {
            x_bf16: alloc(layout.x_bf16)?,
            ff_bf16: alloc(layout.ff_bf16)?,
            ff_f32: alloc(layout.ff_f32)?,
            norm_q: alloc(layout.norm_q)?,
            norm_kv: alloc(layout.norm_kv)?,
            q: alloc(layout.q)?,
            k: alloc(layout.kv)?,
            v: alloc(layout.kv)?,
            attn_out: alloc(layout.attn_out)?,
            tmp_out: alloc(layout.tmp_out)?,
            tile_partial: alloc(layout.tile_partial)?,
        });
        Ok(())
    }

    fn bytes(&self) -> HeadScratchBytes {
        HeadScratchBytes {
            kv_bytes: self.k.len() + self.v.len(),
            non_kv_bytes: self.x_bf16.len()
                + self.ff_bf16.len()
                + self.ff_f32.len()
                + self.norm_q.len()
                + self.norm_kv.len()
                + self.q.len()
                + self.attn_out.len()
                + self.tmp_out.len()
                + self.tile_partial.len(),
        }
    }
}

fn mean_span_f32(matrix: &[f32], width: usize, start: usize, end: usize, dst: &mut [f32]) {
    let count = end - start;
    let inv = 1.0_f64 / (count as f64);
    for col in 0..width {
        let mut acc = 0.0_f64;
        for row in start..end {
            acc += f64::from(matrix[row * width + col]);
        }
        dst[col] = (acc * inv) as f32;
    }
}

fn normalize_f64(values: &[f32]) -> Vec<f64> {
    let mut sq = 0.0_f64;
    for &v in values {
        let vf = f64::from(v);
        sq += vf * vf;
    }
    let denom = sq.sqrt().max(1e-12);
    values.iter().map(|&v| f64::from(v) / denom).collect()
}

fn normalize_sum_f64(lhs: &[f32], rhs: &[f32]) -> Vec<f64> {
    let mut sq = 0.0_f64;
    let mut sum = Vec::with_capacity(lhs.len());
    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
        let s = f64::from(a) + f64::from(b);
        sq += s * s;
        sum.push(s);
    }
    let denom = sq.sqrt().max(1e-12);
    for v in &mut sum {
        *v /= denom;
    }
    sum
}

fn cosine_similarity_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-8);
    dot / denom
}
