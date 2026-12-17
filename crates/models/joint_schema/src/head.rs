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

/// Mean-pool flat gathered option token embeddings `[sum(counts), hidden_size]`
/// (`f32`) into `[counts.len(), hidden_size]` (`f32`) for [`JointSchemaHead`].
pub fn pool_lexical_option_embeddings(
    device: &Device,
    gathered_f32: &Buffer,
    option_token_counts: &[usize],
    hidden_size: usize,
) -> Result<Buffer, JointSchemaError> {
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
    let bytes = f32_slice_to_le_bytes(&pooled);
    Ok(device.buffer_from_bytes(&bytes)?)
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
        if rows == 0 {
            return Ok(());
        }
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

        let mem_f32 = device.buffer_untracked(rows * w * size_of::<f32>())?;
        let use_gpu_codec = dst_offset_bytes.is_multiple_of(4) && (rows * w * 2).is_multiple_of(4);

        // Keep projection strictly row-chunk-invariant on each tier so warm-prefix
        // chunks and cold full-sequence projection produce identical BF16 memory.
        let use_tensor = self.tensor_ops_available(device)
            && w >= TENSOR_MIN_OUT_FEATURES
            && h.is_multiple_of(16);

        let encoder = device.encode()?;
        // Keep every temporary buffer bound into `encoder` alive until AFTER `encoder.finish()?`.
        let mut _keep_alive: Vec<Buffer> = Vec::with_capacity(2);
        if use_tensor {
            let padded_rows = rows.div_ceil(64) * 64;
            let norm_bf16 = device.buffer_untracked(padded_rows * h * size_of::<u16>())?;
            encode_vision_layer_norm_bf16(
                &encoder,
                VisionNormShape::new(rows, h)?,
                &src_view,
                &self.weights.hidden_norm.weight,
                &self.weights.hidden_norm.bias,
                &norm_bf16,
                LAYER_NORM_EPS,
            )?;
            encode_bf16_matmul_tensor_strided(
                &encoder,
                rows,
                w,
                h,
                &norm_bf16,
                &self.weights.memory_projection,
                &mem_f32,
                0,
                w,
            )?;
            _keep_alive.push(norm_bf16);
        } else {
            let norm_f32 = device.buffer_untracked(rows * h * size_of::<f32>())?;
            encode_vision_layer_norm(
                &encoder,
                VisionNormShape::new(rows, h)?,
                &src_view,
                &self.weights.hidden_norm.weight,
                &self.weights.hidden_norm.bias,
                &norm_f32,
                LAYER_NORM_EPS,
            )?;
            let shape = Bf16TileShape::new(rows, h, w)?;
            if device.supports_bf16_mma() {
                encode_bf16_matmul_mma(
                    &encoder,
                    shape,
                    &norm_f32,
                    &self.weights.memory_projection,
                    &mem_f32,
                )?;
            } else {
                let partial = device.buffer_untracked(shape.partial_bytes()?)?;
                encode_bf16_tile_matmul_force_portable(
                    &encoder,
                    shape,
                    &norm_f32,
                    &self.weights.memory_projection,
                    &partial,
                    &mem_f32,
                )?;
                _keep_alive.push(partial);
            }
            _keep_alive.push(norm_f32);
        }

        if use_gpu_codec {
            let codec_shape = StateCodecShape::packed_bf16(1, rows * w)?;
            encode_state_codec_f32_to_bf16(
                &encoder,
                codec_shape,
                &mem_f32,
                0,
                dst_memory_bf16,
                dst_offset_bytes,
            )?;
        }
        encoder.finish()?;
        drop(_keep_alive);

        if !use_gpu_codec {
            let values = mem_f32.read_range_f32(0, rows * w)?;
            let mut bf16_bytes = Vec::with_capacity(rows * w * 2);
            for v in values {
                bf16_bytes.extend_from_slice(&f32_to_bf16_rne(v).to_le_bytes());
            }
            let mut dst_view =
                device.buffer_view(dst_memory_bf16, dst_offset_bytes, dst_len_bytes)?;
            dst_view.write_bytes(&bf16_bytes)?;
        }

        Ok(())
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
        self.project_hidden_to_memory(device, hidden_f32, total_seq_len, &memory_bf16, 0)?;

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

        self.forward_with_memory(
            device,
            &memory_bf16,
            total_seq_len,
            &tail_view,
            min_span_start,
            tail_rows,
            lexical_options_f32,
            questions,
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
        let h = self.config.hidden_size;
        let w = self.config.width;
        let ff = self.config.feedforward;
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
        let norm_tail = device.buffer_untracked(tail_needed)?;
        let memory_f32 = device.buffer_untracked(total_seq_len * w * size_of::<f32>())?;
        let use_gpu_decode = (total_seq_len * w * 2).is_multiple_of(4);
        {
            let encoder = device.encode()?;
            encode_vision_layer_norm(
                &encoder,
                VisionNormShape::new(tail_rows, h)?,
                tail_hidden_f32,
                &self.weights.hidden_norm.weight,
                &self.weights.hidden_norm.bias,
                &norm_tail,
                LAYER_NORM_EPS,
            )?;
            if use_gpu_decode {
                let codec_shape = StateCodecShape::packed_bf16(1, total_seq_len * w)?;
                encode_state_codec_bf16_to_f32(
                    &encoder,
                    codec_shape,
                    memory_bf16,
                    0,
                    &memory_f32,
                    0,
                )?;
            }
            encoder.finish()?;
        }
        if !use_gpu_decode {
            let raw = memory_bf16.read_range(0, memory_needed)?;
            let mut decoded = Vec::with_capacity(total_seq_len * w);
            for &chunk in raw.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes(chunk);
                decoded.push(crate::weights::bf16_to_f32(bits));
            }
            let mut mem_mut = memory_f32.clone();
            mem_mut.write_f32(&decoded)?;
        }

        let norm_tail_host = norm_tail.read_range_f32(0, tail_rows * h)?;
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

        let global_buf = device.buffer_from_bytes(&f32_slice_to_le_bytes(global_vector))?;
        let q_vec_buf = device.buffer_from_bytes(&f32_slice_to_le_bytes(&question_vectors))?;
        let opt_ctx_buf = device.buffer_from_bytes(&f32_slice_to_le_bytes(&option_contexts))?;
        let opt_q_exp_buf =
            device.buffer_from_bytes(&f32_slice_to_le_bytes(&option_question_expanded))?;

        // Reusable scratch sized once for all GPU stages.
        let max_rows = total_seq_len.max(total_options).max(num_questions);
        let max_in = h.max(w * 4).max(ff);
        let max_out = ff.max(w);
        let scratch = HeadScratch::new(device, max_rows, max_in, max_out, w, total_seq_len)?;

        // --- Stage 2: initial projections + all EvidenceRoutingLayers in one command buffer ---
        let base_fields_buf = device.buffer_untracked(num_questions * w * size_of::<f32>())?;
        let global_proj_buf = device.buffer_untracked(w * size_of::<f32>())?;
        let routed_options_buf = device.buffer_untracked(total_options * w * size_of::<f32>())?;
        let opt_lex_proj_buf = device.buffer_untracked(total_options * w * size_of::<f32>())?;
        let opt_q_proj_buf = device.buffer_untracked(total_options * w * size_of::<f32>())?;

        {
            let encoder = device.encode()?;
            self.encode_linear(
                device,
                &encoder,
                num_questions,
                w,
                h,
                &q_vec_buf,
                &self.weights.question_projection,
                None,
                &base_fields_buf,
                false,
                &scratch,
            )?;
            self.encode_linear(
                device,
                &encoder,
                1,
                w,
                h,
                &global_buf,
                &self.weights.global_projection,
                None,
                &global_proj_buf,
                false,
                &scratch,
            )?;
            self.encode_linear(
                device,
                &encoder,
                total_options,
                w,
                h,
                &opt_ctx_buf,
                &self.weights.option_context_projection,
                None,
                &routed_options_buf,
                false,
                &scratch,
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
                &opt_lex_proj_buf,
                false,
                &scratch,
            )?;
            self.encode_linear(
                device,
                &encoder,
                total_options,
                w,
                h,
                &opt_q_exp_buf,
                &self.weights.option_question_projection,
                None,
                &opt_q_proj_buf,
                false,
                &scratch,
            )?;
            encode_add(
                &encoder,
                &routed_options_buf,
                &opt_lex_proj_buf,
                &routed_options_buf,
                total_options * w,
            )?;
            encode_add(
                &encoder,
                &routed_options_buf,
                &opt_q_proj_buf,
                &routed_options_buf,
                total_options * w,
            )?;

            for layer in &self.weights.evidence_layers {
                self.encode_cross_attn_block(
                    device,
                    &encoder,
                    &routed_options_buf,
                    total_options,
                    &memory_f32,
                    total_seq_len,
                    &layer.query_norm,
                    Some(&layer.memory_norm),
                    &layer.attention,
                    num_heads,
                    head_dim,
                    &scratch,
                )?;
                self.encode_ffn_block(
                    device,
                    &encoder,
                    &routed_options_buf,
                    total_options,
                    &layer.feedforward_norm,
                    &layer.ff_up,
                    &layer.ff_down,
                    &scratch,
                )?;
            }

            encoder.finish()?;
        }

        // --- Stage 3: per-question softmax-weighted option_summaries -> fields init ---
        let routed_options_host = routed_options_buf.read_range_f32(0, total_options * w)?;
        let base_fields_host = base_fields_buf.read_range_f32(0, num_questions * w)?;
        let global_proj_host = global_proj_buf.read_range_f32(0, w)?;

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

        let option_summaries_buf =
            device.buffer_from_bytes(&f32_slice_to_le_bytes(&option_summaries))?;
        let pre_added_fields_buf =
            device.buffer_from_bytes(&f32_slice_to_le_bytes(&pre_added_fields))?;
        let fields_buf = device.buffer_untracked(num_questions * w * size_of::<f32>())?;
        let normed_fields_buf = device.buffer_untracked(num_questions * w * size_of::<f32>())?;
        let normed_options_buf = device.buffer_untracked(total_options * w * size_of::<f32>())?;

        // --- Stage 4: option_summary_norm + TransformerDecoderLayers + field_norm + option_norm ---
        {
            let encoder = device.encode()?;
            encode_vision_layer_norm(
                &encoder,
                VisionNormShape::new(num_questions, w)?,
                &option_summaries_buf,
                &self.weights.option_summary_norm.weight,
                &self.weights.option_summary_norm.bias,
                &fields_buf,
                LAYER_NORM_EPS,
            )?;
            encode_add(
                &encoder,
                &fields_buf,
                &pre_added_fields_buf,
                &fields_buf,
                num_questions * w,
            )?;

            for layer in &self.weights.decoder_layers {
                // 1. Bidirectional self-attention over fields (`Q_rows = KV_rows = num_questions`).
                self.encode_self_attn_block(
                    device,
                    &encoder,
                    &fields_buf,
                    num_questions,
                    &layer.norm1,
                    &layer.self_attn,
                    num_heads,
                    head_dim,
                    &scratch,
                )?;
                // 2. Cross-attention over full `memory` (`Q_rows = num_questions, KV_rows = total_seq_len`).
                self.encode_cross_attn_block(
                    device,
                    &encoder,
                    &fields_buf,
                    num_questions,
                    &memory_f32,
                    total_seq_len,
                    &layer.norm2,
                    None,
                    &layer.multihead_attn,
                    num_heads,
                    head_dim,
                    &scratch,
                )?;
                // 3. Pre-LN feed-forward with exact `GELU(erf)`.
                self.encode_ffn_block(
                    device,
                    &encoder,
                    &fields_buf,
                    num_questions,
                    &layer.norm3,
                    &layer.linear1,
                    &layer.linear2,
                    &scratch,
                )?;
            }

            encode_vision_layer_norm(
                &encoder,
                VisionNormShape::new(num_questions, w)?,
                &fields_buf,
                &self.weights.field_norm.weight,
                &self.weights.field_norm.bias,
                &normed_fields_buf,
                LAYER_NORM_EPS,
            )?;
            encode_vision_layer_norm(
                &encoder,
                VisionNormShape::new(total_options, w)?,
                &routed_options_buf,
                &self.weights.option_norm.weight,
                &self.weights.option_norm.bias,
                &normed_options_buf,
                LAYER_NORM_EPS,
            )?;

            encoder.finish()?;
        }

        // --- Stage 5: residual_scorer MLP + lexical prior + cosine + gated combination ---
        let normed_fields_host = normed_fields_buf.read_range_f32(0, num_questions * w)?;
        let normed_options_host = normed_options_buf.read_range_f32(0, total_options * w)?;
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

        let features_buf = device.buffer_from_bytes(&f32_slice_to_le_bytes(&features))?;
        let residual_mid_buf = device.buffer_untracked(total_options * w * size_of::<f32>())?;
        let residual_out_buf = device.buffer_untracked(total_options * size_of::<f32>())?;

        {
            let encoder = device.encode()?;
            if self.use_tensor_ops(device, total_options, w, w * 4) {
                encode_f32_to_bf16(
                    &encoder,
                    &features_buf,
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
                    &residual_mid_buf,
                    0,
                )?;
            } else {
                self.encode_linear(
                    device,
                    &encoder,
                    total_options,
                    w,
                    w * 4,
                    &features_buf,
                    &self.weights.residual_scorer_in.weight,
                    Some(&self.weights.residual_scorer_in.bias),
                    &residual_mid_buf,
                    false,
                    &scratch,
                )?;
                encode_vision_gelu(
                    &encoder,
                    VISION_GELU_EXACT_KERNEL,
                    total_options * w,
                    &residual_mid_buf,
                    &residual_mid_buf,
                )?;
            }
            // Final scalar projection `[total_options, width] -> [total_options, 1]`.
            self.encode_linear(
                device,
                &encoder,
                total_options,
                1,
                w,
                &residual_mid_buf,
                &self.weights.residual_scorer_out.weight,
                Some(&self.weights.residual_scorer_out.bias),
                &residual_out_buf,
                false,
                &scratch,
            )?;
            encoder.finish()?;
        }

        let residuals_host = residual_out_buf.read_range_f32(0, total_options)?;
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

        // Project K and V from `memory_norm(memory_f32)` (or raw `memory_f32` in decoder layers).
        if self.use_tensor_ops(device, kv_rows, w, w) {
            if let Some(m_norm) = memory_norm {
                encode_vision_layer_norm_bf16(
                    encoder,
                    VisionNormShape::new(kv_rows, w)?,
                    memory_f32,
                    &m_norm.weight,
                    &m_norm.bias,
                    &scratch.x_bf16,
                    LAYER_NORM_EPS,
                )?;
            } else {
                encode_f32_to_bf16(encoder, memory_f32, &scratch.x_bf16, kv_rows, w)?;
            }
            encode_bf16_matmul_tensor_epilogue(
                encoder,
                BF16_TENSOR_BIAS_F32_KERNEL,
                kv_rows,
                w,
                w,
                &scratch.x_bf16,
                &attn.k.weight,
                &attn.k.bias,
                &scratch.k,
            )?;
            encode_bf16_matmul_tensor_epilogue(
                encoder,
                BF16_TENSOR_BIAS_F32_KERNEL,
                kv_rows,
                w,
                w,
                &scratch.x_bf16,
                &attn.v.weight,
                &attn.v.bias,
                &scratch.v,
            )?;
        } else {
            let kv_src = if let Some(m_norm) = memory_norm {
                encode_vision_layer_norm(
                    encoder,
                    VisionNormShape::new(kv_rows, w)?,
                    memory_f32,
                    &m_norm.weight,
                    &m_norm.bias,
                    &scratch.norm_kv,
                    LAYER_NORM_EPS,
                )?;
                &scratch.norm_kv
            } else {
                memory_f32
            };
            let shape = Bf16TileShape::new(kv_rows, w, w)?;
            let use_mma = kv_rows >= BF16_MMA_MIN_ROWS && device.supports_bf16_mma();
            for (proj, dst) in [(&attn.k, &scratch.k), (&attn.v, &scratch.v)] {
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
                    VisionBiasShape::new(kv_rows, w)?,
                    dst,
                    &proj.bias,
                    dst,
                )?;
            }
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
    fn new(
        device: &Device,
        max_rows: usize,
        max_in: usize,
        max_out: usize,
        width: usize,
        kv_rows: usize,
    ) -> Result<Self, JointSchemaError> {
        let padded_max_rows = max_rows.div_ceil(64) * 64;
        let max_q_rows = max_rows;
        let tile_shape = Bf16TileShape::new(1, max_in, max_out)?;
        let partial_bytes = tile_shape.partial_bytes()?;
        Ok(Self {
            x_bf16: device.buffer_untracked(padded_max_rows * max_in * size_of::<u16>())?,
            ff_bf16: device.buffer_untracked(padded_max_rows * max_out * size_of::<u16>())?,
            ff_f32: device.buffer_untracked(max_q_rows * max_out * size_of::<f32>())?,
            norm_q: device.buffer_untracked(max_q_rows * width * size_of::<f32>())?,
            norm_kv: device.buffer_untracked(kv_rows * width * size_of::<f32>())?,
            q: device.buffer_untracked(max_q_rows * width * size_of::<f32>())?,
            k: device.buffer_untracked(kv_rows.max(max_q_rows) * width * size_of::<f32>())?,
            v: device.buffer_untracked(kv_rows.max(max_q_rows) * width * size_of::<f32>())?,
            attn_out: device.buffer_untracked(max_q_rows * width * size_of::<f32>())?,
            tmp_out: device.buffer_untracked(max_rows * max_out * size_of::<f32>())?,
            tile_partial: device.buffer_untracked(partial_bytes)?,
        })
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
