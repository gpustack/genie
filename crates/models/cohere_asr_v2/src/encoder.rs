#![forbid(unsafe_code)]

//! FastConformer encoder forward pass (`encoder.pre_encode` + `encoder.layers` +
//! `encoder.final_norm`) with alignment taps and standalone forced-alignment early exit.

use std::mem::size_of;

use audio::LogMelFeatures;
use metal::nn::loop_ops::encode_bf16_matmul_f32_mma;
use metal::nn::{
    conv2d_k3s2p1_out_dim, encode_bf16_f16a_matmul_tensor_f16, encode_bias_add_scale_residual_f32,
    encode_bidir_attn_f32, encode_conformer_glu_dwconv1d_silu_f32, encode_conv2d_dw_k3s2p1_f32,
    encode_conv2d_pw_k1s1_f32, encode_conv2d_sub_k3s2p1_f32, encode_f32_to_f16,
    encode_f32_to_f16_into, encode_linear, encode_linear_typed, encode_qk_rmsnorm_rope_f32,
    encode_qkv_split_qk_rmsnorm_rope_f32, encode_rmsnorm, encode_swiglu_bias_f32,
    encode_swiglu_bias_interleaved_f32, encode_swiglu_bias_interleaved_to_f16,
    encode_swiglu_bias_to_f16, q4_tensor_padded_rows, skinny_row_sums_bytes, w4a8_codes_bytes,
    w4a8_scales_bytes, BiasResidualLaunch, BidirAttnLaunch, BidirAttnSchedule, Buffer,
    ConformerConvLaunch, Conv2dPwLaunch, Conv2dSubLaunch, Device, Encoder, GpuError, LinearInput,
    LinearParams, LinearScratch, ParamDtype, QkRmsNormRopeLaunch, QkvSplitQkRmsNormRopeLaunch,
    RawF16Act, SwigluBiasInterleavedLaunch, SwigluBiasInterleavedToF16Launch, SwigluBiasLaunch,
    SwigluBiasToF16Launch,
};

use crate::alignment::{encode_boundary_head, encode_ctc_head, BoundaryHeadScratch};
use crate::config::{CohereAsrV2Config, TimestampResolution};
use crate::weights::{
    CohereAsrV2GpuWeights, CohereLinear, GpuLinearStorage, QuantBits, StackedCohereLinear,
};

/// Encoder execution mode controlling intermediate alignment taps and early exit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderRunMode {
    /// Run all encoder layers + `encoder.final_norm`, skipping `aux_ctc` entirely.
    TranscribeOnly,
    /// Run all encoder layers + `encoder.final_norm`, tapping `aux_ctc` at layer `8`
    /// (and layer `18`/`24` for `Ms10`).
    TranscribeWithTimestamps(TimestampResolution),
    /// Standalone forced alignment: early-exit after layer `8` (`Ms80`) or
    /// `max(word_timestamp_layer, word_boundary_layer)` (`Ms10`), skipping `encoder.final_norm`.
    AlignOnly(TimestampResolution),
}

/// Compute the exact byte total allocated by [`LinearScratchPool::ensure_capacity`].
pub fn linear_scratch_bytes(
    max_rows: usize,
    max_out_features: usize,
    max_in_features: usize,
) -> usize {
    let padded_rows = q4_tensor_padded_rows(max_rows.max(1));
    let act_bytes = padded_rows
        .saturating_mul(max_in_features)
        .saturating_mul(size_of::<u16>())
        .max(
            4usize
                .saturating_mul(16)
                .saturating_mul(max_out_features)
                .saturating_mul(size_of::<f32>()),
        )
        .max(256);
    let sums_bytes = skinny_row_sums_bytes(max_in_features).max(256);
    let codes_bytes = w4a8_codes_bytes(max_rows, max_in_features).max(256);
    let scales_bytes = w4a8_scales_bytes(max_rows, max_in_features).max(256);
    act_bytes
        .saturating_add(sums_bytes)
        .saturating_add(codes_bytes)
        .saturating_add(scales_bytes)
}

/// Exact byte total of all GPU buffers allocated by [`EncoderWorkspace::allocate`].
pub fn encoder_workspace_bytes(
    cfg: &CohereAsrV2Config,
    batch_size: usize,
    padded_mel_t: usize,
    need_ctc: bool,
    need_boundary: bool,
) -> u64 {
    let b = batch_size.max(1);
    let t0 = padded_mel_t.max(8).div_ceil(8).saturating_mul(8);
    let t1 = conv2d_k3s2p1_out_dim(t0);
    let t2 = conv2d_k3s2p1_out_dim(t1);
    let t3 = conv2d_k3s2p1_out_dim(t2);
    let enc_rows = b.saturating_mul(t3);
    let mel_rows = b.saturating_mul(t0);

    let enc_d = cfg.encoder_config.hidden_size;
    let enc_i = cfg.encoder_config.intermediate_size;
    let sub_c = cfg.encoder_config.subsampling_conv_channels;
    let mel_bins = cfg.encoder_config.num_mel_bins;
    let f1 = conv2d_k3s2p1_out_dim(mel_bins);
    let f2 = conv2d_k3s2p1_out_dim(f1);
    let aln_h = cfg.alignment_head_config.hidden_size;
    let ctc_v = cfg.alignment_head_config.vocab_size;

    let f32_bytes = |elems: usize| (elems.saturating_mul(size_of::<f32>())).max(64) as u64;
    let u32_bytes = |elems: usize| (elems.saturating_mul(size_of::<u32>())).max(64) as u64;

    let sub_a_elems = b
        .saturating_mul(t1)
        .saturating_mul(sub_c)
        .saturating_mul(f1);
    let sub_b_elems = b
        .saturating_mul(t2)
        .saturating_mul(sub_c)
        .saturating_mul(f2);

    let max_lin_rows = if need_boundary { mel_rows } else { enc_rows };
    let max_lin_in = cfg
        .encoder_config
        .pre_encode_out_in_features()
        .max(enc_i)
        .max(cfg.decoder_config.intermediate_size);
    let max_lin_out = ctc_v
        .max(cfg.vocab_size)
        .max(enc_d.saturating_mul(3))
        .max(enc_i.saturating_mul(2))
        .max(aln_h.saturating_mul(8));
    let scratch_bytes = linear_scratch_bytes(max_lin_rows, max_lin_out, max_lin_in) as u64;

    let ctc_elems = if need_ctc {
        enc_rows.saturating_mul(ctc_v)
    } else {
        16
    };
    let bnd_elems = if need_boundary {
        mel_rows.saturating_mul(aln_h)
    } else {
        16
    };
    let bnd_out_elems = if need_boundary {
        mel_rows.saturating_mul(2)
    } else {
        16
    };

    let gate_up_width = enc_i.saturating_mul(2).max(enc_d.saturating_mul(3));
    let mut total = 0u64;
    total = total.saturating_add(f32_bytes(mel_rows.saturating_mul(mel_bins)));
    total = total.saturating_add(4u64.saturating_mul(u32_bytes(b)));
    total = total.saturating_add(f32_bytes(sub_a_elems));
    total = total.saturating_add(f32_bytes(sub_b_elems));
    // 9 × `[enc_rows, enc_d]` buffers + 1 × `[enc_rows, 2 * enc_d]` (`pw1_buf`).
    total = total.saturating_add(9u64.saturating_mul(f32_bytes(enc_rows.saturating_mul(enc_d))));
    total = total.saturating_add(f32_bytes(enc_rows.saturating_mul(enc_d.saturating_mul(2))));
    // `ff_gate_up` (`[enc_rows, max(2 * enc_i, 3 * enc_d)]`) + `ff_act` (`[enc_rows, enc_i]`).
    total = total.saturating_add(f32_bytes(enc_rows.saturating_mul(gate_up_width)));
    total = total.saturating_add(f32_bytes(enc_rows.saturating_mul(enc_i)));
    total = total.saturating_add(f32_bytes(ctc_elems));
    // 5 × `[mel_rows, aln_h]` boundary buffers + `boundary_logits`.
    total = total.saturating_add(5u64.saturating_mul(f32_bytes(bnd_elems)));
    total = total.saturating_add(f32_bytes(bnd_out_elems));
    total = total.saturating_add(scratch_bytes);
    total
}

/// Reusable dynamically-grown [`LinearScratch`] backing buffers for `encode_linear`.
pub struct LinearScratchPool {
    activation: Option<Buffer>,
    skinny_row_sums: Option<Buffer>,
    w4a8_codes: Option<Buffer>,
    mxu_or_w4a8_scales: Option<Buffer>,
}

impl LinearScratchPool {
    pub fn new() -> Self {
        Self {
            activation: None,
            skinny_row_sums: None,
            w4a8_codes: None,
            mxu_or_w4a8_scales: None,
        }
    }

    pub fn ensure_capacity(
        &mut self,
        device: &Device,
        max_rows: usize,
        max_out_features: usize,
        max_in_features: usize,
    ) -> Result<(), GpuError> {
        let padded_rows = q4_tensor_padded_rows(max_rows.max(1));
        // Covers BF16/F16 activation staging AND `rows <= 16` split-K partials (`4 * 16 * out * 4`).
        let act_bytes = (padded_rows * max_in_features * size_of::<u16>())
            .max(4 * 16 * max_out_features * size_of::<f32>())
            .max(256);
        ensure_buf(device, &mut self.activation, act_bytes)?;

        let sums_bytes = skinny_row_sums_bytes(max_in_features).max(256);
        ensure_buf(device, &mut self.skinny_row_sums, sums_bytes)?;

        let codes_bytes = w4a8_codes_bytes(max_rows, max_in_features).max(256);
        ensure_buf(device, &mut self.w4a8_codes, codes_bytes)?;

        let scales_bytes = w4a8_scales_bytes(max_rows, max_in_features).max(256);
        ensure_buf(device, &mut self.mxu_or_w4a8_scales, scales_bytes)?;
        Ok(())
    }

    pub fn as_linear_scratch(&self) -> LinearScratch<'_> {
        LinearScratch::new()
            .with_activation(self.activation.as_ref())
            .with_skinny_row_sums(self.skinny_row_sums.as_ref())
            .with_w4a8_codes(self.w4a8_codes.as_ref())
            .with_mxu_or_w4a8_scales(self.mxu_or_w4a8_scales.as_ref())
    }

    /// Borrow a [`LinearScratch`] without `activation` (for `LinearInput::RawF16` callers
    /// that already wrote their pre-converted FP16 activations into `activation`).
    pub fn as_linear_scratch_without_activation(&self) -> LinearScratch<'_> {
        LinearScratch::new()
            .with_skinny_row_sums(self.skinny_row_sums.as_ref())
            .with_w4a8_codes(self.w4a8_codes.as_ref())
            .with_mxu_or_w4a8_scales(self.mxu_or_w4a8_scales.as_ref())
    }

    /// Borrow the activation staging buffer (`padded_rows * max_in_features * 2` bytes).
    pub fn activation_buf(&self) -> Option<&Buffer> {
        self.activation.as_ref()
    }

    /// Total GPU bytes currently owned by this scratch pool.
    pub fn allocated_bytes(&self) -> u64 {
        [
            &self.activation,
            &self.skinny_row_sums,
            &self.w4a8_codes,
            &self.mxu_or_w4a8_scales,
        ]
        .iter()
        .filter_map(|slot| slot.as_ref().map(|b| b.len() as u64))
        .sum()
    }
}

impl Default for LinearScratchPool {
    fn default() -> Self {
        Self::new()
    }
}

/// Dispatch one 2D linear projection for [`CohereLinear`].
///
/// When `allow_bf16_tensor_act == false` and `linear` is `BF16`:
/// - For `rows >= 2`, `in_features % 32 == 0`, and Apple10 `bf16_f16a_matmul_tensor*`
///   support: converts activations to 10-bit `half` (`f32_to_f16`) and runs zero-staging
///   Metal 4 Neural Accelerator `bf16_f16a_matmul_tensor` (`3–5×` faster than FP32 MMA,
///   preserving 10-bit mantissa vs 7-bit BF16).
/// - For `rows == 1` or non-TensorOps devices: routes through `encode_bf16_matmul_f32_mma`
///   (`bf16_matmul_row_f32` / `simdgroup_float8x8`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_cohere_linear(
    encoder: &Encoder<'_>,
    rows: usize,
    input: &Buffer,
    linear: &CohereLinear,
    out: &Buffer,
    scratch: LinearScratch<'_>,
    allow_bf16_tensor_act: bool,
) -> Result<(), GpuError> {
    if !allow_bf16_tensor_act {
        if let GpuLinearStorage::Bf16(weight) = &linear.weight {
            if rows >= 2
                && linear.in_features.is_multiple_of(32)
                && encoder.supports_bf16_f16a_tensor_matmul()
            {
                if let Some(act_buf) = scratch.activation {
                    let needed_bytes =
                        q4_tensor_padded_rows(rows) * linear.in_features * size_of::<u16>();
                    if act_buf.len() >= needed_bytes {
                        encode_f32_to_f16(encoder, input, act_buf, rows, linear.in_features)?;
                        return encode_bf16_f16a_matmul_tensor_f16(
                            encoder,
                            rows,
                            linear.out_features,
                            linear.in_features,
                            act_buf,
                            weight,
                            out,
                        );
                    }
                }
            }
            return encode_bf16_matmul_f32_mma(
                encoder,
                rows,
                linear.out_features,
                linear.in_features,
                input,
                weight,
                out,
            );
        }
    }
    let _ = encode_linear(
        encoder,
        LinearParams::f32_out(rows, linear.out_features, linear.in_features),
        input,
        linear.as_linear_weight(),
        out,
        scratch,
    )?;
    Ok(())
}

/// Whether `linear` at `rows` can directly consume a pre-converted zero-padded [`RawF16Act`]
/// produced by `swiglu_bias_to_f16` (skipping the FP32 intermediate write and `f32_to_f16` cast).
fn can_consume_raw_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    linear: &CohereLinear,
    _allow_bf16_tensor_act: bool,
) -> bool {
    if rows < 2 {
        return false;
    }
    match &linear.weight {
        // For native `BF16` weights, SwiGLU `down_proj` takes an unnormalized quadratic
        // product (`SiLU(gate) * up`) whose wide dynamic range requires full 24-bit FP32
        // activations (`bf16_matmul_f32_mma`) to preserve 56/56 greedy and 0.000s 80ms
        // parity across 48 Macaron Conformer layers. Quantized `Q4/Q5/Q6/Q8` weights
        // natively consume 10-bit FP16 activations and use the direct `swiglu_bias_to_f16`
        // -> `RawF16Act` path.
        GpuLinearStorage::Bf16(_) | GpuLinearStorage::F32(_) => false,
        GpuLinearStorage::AffineG64 { bits, .. } => match bits {
            QuantBits::Q4 => encoder.supports_tensor_matmul(),
            QuantBits::Q5 => encoder.supports_q5_tensor_matmul(),
            QuantBits::Q6 => encoder.supports_q6_tensor_matmul(),
            QuantBits::Q8 => encoder.supports_q8_tensor_matmul(),
        },
    }
}

/// Whether `linear` at `rows` can directly consume a shared pre-converted
/// zero-padded [`RawF16Act`] buffer for separate sibling projections (`gate`+`up`
/// or `q`+`k`+`v`), eliminating redundant `f32_to_f16` dispatches while keeping
/// zero-copy `mmap` weight views.
fn can_share_input_raw_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    linear: &CohereLinear,
    allow_bf16_tensor_act: bool,
) -> bool {
    if rows < 2 {
        return false;
    }
    match &linear.weight {
        GpuLinearStorage::Bf16(_) => {
            !allow_bf16_tensor_act
                && linear.in_features.is_multiple_of(32)
                && encoder.supports_bf16_f16a_tensor_matmul()
        }
        GpuLinearStorage::F32(_) => false,
        GpuLinearStorage::AffineG64 { bits, .. } => match bits {
            QuantBits::Q4 => encoder.supports_tensor_matmul(),
            QuantBits::Q5 => encoder.supports_q5_tensor_matmul(),
            QuantBits::Q6 => encoder.supports_q6_tensor_matmul(),
            QuantBits::Q8 => encoder.supports_q8_tensor_matmul(),
        },
    }
}

/// Dispatch sibling linear projections sharing `input`. When all siblings consume
/// 10-bit `RawF16Act` at `rows >= 2`, converts `input` once via `f32_to_f16` and
/// reuses that staging buffer across all siblings (zero redundant conversions and
/// zero weight copying on zero-copy `mmap` shards).
#[allow(clippy::too_many_arguments)]
fn encode_cohere_siblings_shared_input(
    encoder: &Encoder<'_>,
    rows: usize,
    input: &Buffer,
    siblings: &[(&CohereLinear, &Buffer)],
    scratch_pool: &LinearScratchPool,
    allow_bf16_tensor_act: bool,
) -> Result<(), GpuError> {
    if siblings.is_empty() {
        return Ok(());
    }
    let in_features = siblings[0].0.in_features;
    let padded_rows = q4_tensor_padded_rows(rows);
    let f16_bytes = padded_rows * in_features * size_of::<u16>();
    let all_share_f16 = siblings.len() >= 2
        && siblings.iter().all(|(lin, _)| {
            lin.in_features == in_features
                && can_share_input_raw_f16(encoder, rows, lin, allow_bf16_tensor_act)
        })
        && scratch_pool
            .activation_buf()
            .is_some_and(|b| b.len() >= f16_bytes);

    if all_share_f16 {
        let act_buf = scratch_pool
            .activation_buf()
            .expect("checked activation_buf len");
        let raw_f16 = encode_f32_to_f16_into(encoder, input, act_buf, rows, in_features)?;
        let scratch_no_act = scratch_pool.as_linear_scratch_without_activation();
        for &(lin, out) in siblings {
            encode_cohere_linear_raw_f16(encoder, rows, raw_f16.clone(), lin, out, scratch_no_act)?;
        }
        return Ok(());
    }

    let scratch = scratch_pool.as_linear_scratch();
    for &(lin, out) in siblings {
        encode_cohere_linear(
            encoder,
            rows,
            input,
            lin,
            out,
            scratch,
            allow_bf16_tensor_act,
        )?;
    }
    Ok(())
}

/// Dispatch `linear` directly on a pre-converted zero-padded [`RawF16Act`].
fn encode_cohere_linear_raw_f16(
    encoder: &Encoder<'_>,
    rows: usize,
    raw_f16: RawF16Act,
    linear: &CohereLinear,
    out: &Buffer,
    scratch_no_act: LinearScratch<'_>,
) -> Result<(), GpuError> {
    if let GpuLinearStorage::Bf16(weight) = &linear.weight {
        return encode_bf16_f16a_matmul_tensor_f16(
            encoder,
            rows,
            linear.out_features,
            linear.in_features,
            raw_f16.buf(),
            weight,
            out,
        );
    }
    let _ = encode_linear_typed(
        encoder,
        LinearParams::f32_out(rows, linear.out_features, linear.in_features),
        LinearInput::RawF16(raw_f16),
        linear.as_linear_weight(),
        out,
        scratch_no_act,
    )?;
    Ok(())
}

/// Execute `gate_up -> SwiGLU(+bias) -> down_proj`, exploiting stacked `gate_up` and direct
/// `swiglu_bias_to_f16 -> RawF16Act -> down_proj` whenever `down_proj` natively consumes FP16.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_cohere_swiglu_down(
    encoder: &Encoder<'_>,
    rows: usize,
    inter: usize,
    input: &Buffer,
    gate_up: &StackedCohereLinear,
    down_proj: &CohereLinear,
    gate_up_buf: &Buffer,
    ff_act_buf: &Buffer,
    out: &Buffer,
    scratch_pool: &LinearScratchPool,
    allow_bf16_tensor_act: bool,
) -> Result<(), GpuError> {
    let scratch = scratch_pool.as_linear_scratch();
    let padded_rows = q4_tensor_padded_rows(rows);
    let f16_bytes = padded_rows * inter * size_of::<u16>();
    let use_f16_pipe = can_consume_raw_f16(encoder, rows, down_proj, allow_bf16_tensor_act)
        && scratch_pool
            .activation_buf()
            .is_some_and(|b| b.len() >= f16_bytes);

    match gate_up {
        StackedCohereLinear::Stacked {
            linear,
            sibling_biases,
            ..
        } => {
            encode_cohere_linear(
                encoder,
                rows,
                input,
                linear,
                gate_up_buf,
                scratch,
                allow_bf16_tensor_act,
            )?;
            let (gb, gdt) = sibling_biases
                .first()
                .and_then(|o| o.as_ref())
                .map_or((None, ParamDtype::F32), |(b, dt)| (Some(b), *dt));
            let (ub, udt) = sibling_biases
                .get(1)
                .and_then(|o| o.as_ref())
                .map_or((None, ParamDtype::F32), |(b, dt)| (Some(b), *dt));
            if use_f16_pipe {
                let act_buf = scratch_pool
                    .activation_buf()
                    .expect("checked activation_buf len");
                encode_swiglu_bias_interleaved_to_f16(
                    encoder,
                    &SwigluBiasInterleavedToF16Launch {
                        rows,
                        cols: inter,
                        padded_rows,
                        gate_bias_dtype: gdt,
                        up_bias_dtype: udt,
                        gate_up: gate_up_buf,
                        gate_bias: gb,
                        up_bias: ub,
                        out: act_buf,
                    },
                )?;
                let raw_f16 = RawF16Act::new(act_buf.clone(), rows, padded_rows, inter)?;
                encode_cohere_linear_raw_f16(
                    encoder,
                    rows,
                    raw_f16,
                    down_proj,
                    out,
                    scratch_pool.as_linear_scratch_without_activation(),
                )?;
            } else {
                encode_swiglu_bias_interleaved_f32(
                    encoder,
                    &SwigluBiasInterleavedLaunch {
                        rows,
                        cols: inter,
                        gate_bias_dtype: gdt,
                        up_bias_dtype: udt,
                        gate_up: gate_up_buf,
                        gate_bias: gb,
                        up_bias: ub,
                        out: ff_act_buf,
                    },
                )?;
                encode_cohere_linear(
                    encoder,
                    rows,
                    ff_act_buf,
                    down_proj,
                    out,
                    scratch_pool.as_linear_scratch_without_activation(),
                    allow_bf16_tensor_act,
                )?;
            }
        }
        StackedCohereLinear::Separate(parts) => {
            let gate_lin = &parts[0];
            let up_lin = &parts[1];
            let half_bytes = rows * inter * size_of::<f32>();
            let gate_view = gate_up_buf.byte_slice(0, half_bytes)?;
            let up_view = gate_up_buf.byte_slice(half_bytes, half_bytes)?;
            encode_cohere_siblings_shared_input(
                encoder,
                rows,
                input,
                &[(gate_lin, &gate_view), (up_lin, &up_view)],
                scratch_pool,
                allow_bf16_tensor_act,
            )?;
            let (gb, gdt) = gate_lin.bias_parts();
            let (ub, udt) = up_lin.bias_parts();
            if use_f16_pipe {
                let act_buf = scratch_pool
                    .activation_buf()
                    .expect("checked activation_buf len");
                encode_swiglu_bias_to_f16(
                    encoder,
                    &SwigluBiasToF16Launch {
                        rows,
                        cols: inter,
                        padded_rows,
                        gate_bias_dtype: gdt,
                        up_bias_dtype: udt,
                        gate: &gate_view,
                        up: &up_view,
                        gate_bias: gb,
                        up_bias: ub,
                        out: act_buf,
                    },
                )?;
                let raw_f16 = RawF16Act::new(act_buf.clone(), rows, padded_rows, inter)?;
                encode_cohere_linear_raw_f16(
                    encoder,
                    rows,
                    raw_f16,
                    down_proj,
                    out,
                    scratch_pool.as_linear_scratch_without_activation(),
                )?;
            } else {
                encode_swiglu_bias_f32(
                    encoder,
                    &SwigluBiasLaunch {
                        rows,
                        cols: inter,
                        gate_bias_dtype: gdt,
                        up_bias_dtype: udt,
                        gate: &gate_view,
                        up: &up_view,
                        gate_bias: gb,
                        up_bias: ub,
                        out: ff_act_buf,
                    },
                )?;
                encode_cohere_linear(
                    encoder,
                    rows,
                    ff_act_buf,
                    down_proj,
                    out,
                    scratch_pool.as_linear_scratch_without_activation(),
                    allow_bf16_tensor_act,
                )?;
            }
        }
    }
    Ok(())
}

/// Reusable GPU workspace for batched FastConformer encoding and dual alignment heads.
pub struct EncoderWorkspace {
    pub mel_buf: Buffer,
    pub valid_t0: Buffer,
    pub valid_t1: Buffer,
    pub valid_t2: Buffer,
    pub valid_t3: Buffer,
    pub sub_a: Buffer,
    pub sub_b: Buffer,
    pub enc_hidden: Buffer,
    pub enc_final: Buffer,
    pub normed: Buffer,
    /// Shared scratch for stacked FFN `gate_up` (`[enc_rows, 2 * enc_i]`) and stacked
    /// self-attention `qkv` (`[enc_rows, 3 * enc_d]`), sized to the larger width.
    pub ff_gate_up: Buffer,
    pub ff_act: Buffer,
    pub proj_tmp: Buffer,
    pub q_buf: Buffer,
    pub k_buf: Buffer,
    pub v_buf: Buffer,
    pub attn_out: Buffer,
    pub pw1_buf: Buffer,
    pub conv_mid: Buffer,
    pub ctc_logits: Buffer,
    pub bnd_a: Buffer,
    pub bnd_h: Buffer,
    pub bnd_norm: Buffer,
    pub bnd_conv: Buffer,
    pub bnd_pw: Buffer,
    pub boundary_logits: Buffer,
    pub linear_scratch: LinearScratchPool,
    cap_batch: usize,
    cap_mel_t: usize,
}

impl EncoderWorkspace {
    /// Allocate workspace sized for `batch_size` chunks of up to `padded_mel_t` frames.
    pub fn allocate(
        device: &Device,
        cfg: &CohereAsrV2Config,
        batch_size: usize,
        padded_mel_t: usize,
        need_ctc: bool,
        need_boundary: bool,
    ) -> Result<Self, GpuError> {
        let b = batch_size.max(1);
        let t0 = padded_mel_t.max(8).div_ceil(8) * 8;
        let t1 = conv2d_k3s2p1_out_dim(t0);
        let t2 = conv2d_k3s2p1_out_dim(t1);
        let t3 = conv2d_k3s2p1_out_dim(t2);
        let enc_rows = b * t3;
        let mel_rows = b * t0;

        let enc_d = cfg.encoder_config.hidden_size;
        let enc_i = cfg.encoder_config.intermediate_size;
        let sub_c = cfg.encoder_config.subsampling_conv_channels;
        let mel_bins = cfg.encoder_config.num_mel_bins;
        let f1 = conv2d_k3s2p1_out_dim(mel_bins);
        let f2 = conv2d_k3s2p1_out_dim(f1);
        let aln_h = cfg.alignment_head_config.hidden_size;
        let ctc_v = cfg.alignment_head_config.vocab_size;

        let f32_bytes = |elems: usize| (elems * size_of::<f32>()).max(64);
        let u32_bytes = |elems: usize| (elems * size_of::<u32>()).max(64);

        let sub_a_elems = b * t1 * sub_c * f1;
        let sub_b_elems = b * t2 * sub_c * f2;

        let mut linear_scratch = LinearScratchPool::new();
        let max_lin_rows = if need_boundary { mel_rows } else { enc_rows };
        let max_lin_in = cfg
            .encoder_config
            .pre_encode_out_in_features()
            .max(enc_i)
            .max(cfg.decoder_config.intermediate_size);
        let max_lin_out = ctc_v
            .max(cfg.vocab_size)
            .max(3 * enc_d)
            .max(2 * enc_i)
            .max(8 * aln_h);
        linear_scratch.ensure_capacity(device, max_lin_rows, max_lin_out, max_lin_in)?;

        let ctc_elems = if need_ctc { enc_rows * ctc_v } else { 16 };
        let bnd_elems = if need_boundary { mel_rows * aln_h } else { 16 };
        let bnd_out_elems = if need_boundary { mel_rows * 2 } else { 16 };
        let gate_up_width = (2 * enc_i).max(3 * enc_d);

        Ok(Self {
            mel_buf: device.buffer(f32_bytes(mel_rows * mel_bins))?,
            valid_t0: device.buffer(u32_bytes(b))?,
            valid_t1: device.buffer(u32_bytes(b))?,
            valid_t2: device.buffer(u32_bytes(b))?,
            valid_t3: device.buffer(u32_bytes(b))?,
            sub_a: device.buffer(f32_bytes(sub_a_elems))?,
            sub_b: device.buffer(f32_bytes(sub_b_elems))?,
            enc_hidden: device.buffer(f32_bytes(enc_rows * enc_d))?,
            enc_final: device.buffer(f32_bytes(enc_rows * enc_d))?,
            normed: device.buffer(f32_bytes(enc_rows * enc_d))?,
            ff_gate_up: device.buffer(f32_bytes(enc_rows * gate_up_width))?,
            ff_act: device.buffer(f32_bytes(enc_rows * enc_i))?,
            proj_tmp: device.buffer(f32_bytes(enc_rows * enc_d))?,
            q_buf: device.buffer(f32_bytes(enc_rows * enc_d))?,
            k_buf: device.buffer(f32_bytes(enc_rows * enc_d))?,
            v_buf: device.buffer(f32_bytes(enc_rows * enc_d))?,
            attn_out: device.buffer(f32_bytes(enc_rows * enc_d))?,
            pw1_buf: device.buffer(f32_bytes(enc_rows * 2 * enc_d))?,
            conv_mid: device.buffer(f32_bytes(enc_rows * enc_d))?,
            ctc_logits: device.buffer(f32_bytes(ctc_elems))?,
            bnd_a: device.buffer(f32_bytes(bnd_elems))?,
            bnd_h: device.buffer(f32_bytes(bnd_elems))?,
            bnd_norm: device.buffer(f32_bytes(bnd_elems))?,
            bnd_conv: device.buffer(f32_bytes(bnd_elems))?,
            bnd_pw: device.buffer(f32_bytes(bnd_elems))?,
            boundary_logits: device.buffer(f32_bytes(bnd_out_elems))?,
            linear_scratch,
            cap_batch: b,
            cap_mel_t: t0,
        })
    }

    /// Total GPU bytes currently owned by all buffers in this workspace.
    pub fn allocated_bytes(&self) -> u64 {
        let bufs: [&Buffer; 26] = [
            &self.mel_buf,
            &self.valid_t0,
            &self.valid_t1,
            &self.valid_t2,
            &self.valid_t3,
            &self.sub_a,
            &self.sub_b,
            &self.enc_hidden,
            &self.enc_final,
            &self.normed,
            &self.ff_gate_up,
            &self.ff_act,
            &self.proj_tmp,
            &self.q_buf,
            &self.k_buf,
            &self.v_buf,
            &self.attn_out,
            &self.pw1_buf,
            &self.conv_mid,
            &self.ctc_logits,
            &self.bnd_a,
            &self.bnd_h,
            &self.bnd_norm,
            &self.bnd_conv,
            &self.bnd_pw,
            &self.boundary_logits,
        ];
        bufs.iter().map(|b| b.len() as u64).sum::<u64>() + self.linear_scratch.allocated_bytes()
    }

    /// Grow buffers if `batch_size`, `padded_mel_t`, or alignment heads exceed current capacity.
    pub fn ensure_capacity(
        &mut self,
        device: &Device,
        cfg: &CohereAsrV2Config,
        batch_size: usize,
        padded_mel_t: usize,
        need_ctc: bool,
        need_boundary: bool,
    ) -> Result<(), GpuError> {
        let b = batch_size.max(self.cap_batch);
        let t0 = padded_mel_t.div_ceil(8) * 8;
        let t0_cap = t0.max(self.cap_mel_t);
        let enc_rows = b * (t0_cap / 8);
        let mel_rows = b * t0_cap;
        let aln_h = cfg.alignment_head_config.hidden_size;
        let ctc_v = cfg.alignment_head_config.vocab_size;

        let need_realloc = batch_size > self.cap_batch
            || t0 > self.cap_mel_t
            || (need_ctc && self.ctc_logits.len() < enc_rows * ctc_v * size_of::<f32>())
            || (need_boundary && self.bnd_h.len() < mel_rows * aln_h * size_of::<f32>());
        if need_realloc {
            let have_ctc = need_ctc || self.ctc_logits.len() >= enc_rows * ctc_v * size_of::<f32>();
            let have_bnd = need_boundary || self.bnd_h.len() >= mel_rows * aln_h * size_of::<f32>();
            *self = Self::allocate(device, cfg, b, t0_cap, have_ctc, have_bnd)?;
        }
        Ok(())
    }
}

/// Geometry summary of one batched encoder pass.
#[derive(Debug, Clone)]
pub struct EncoderBatchOutput {
    pub batch_size: usize,
    pub padded_mel_t: usize,
    pub enc_seq_len: usize,
    pub valid_mel_frames: Vec<usize>,
    pub valid_enc_frames: Vec<usize>,
    pub layers_executed: usize,
    pub has_ctc_logits: bool,
    pub has_boundary_logits: bool,
}

/// Pack `[B]` log-Mel feature tensors into `[B, padded_mel_t, num_mel_bins]` (zero-filling
/// padded frames `t >= valid_frames[b]`) and upload per-stage valid lengths.
pub fn prepare_mel_batch(
    features: &[LogMelFeatures],
    num_mel_bins: usize,
    ws: &mut EncoderWorkspace,
) -> Result<(usize, usize, Vec<usize>, Vec<usize>), GpuError> {
    let b = features.len();
    let raw_max_mel_t = features.iter().map(|f| f.total_frames).max().unwrap_or(0);
    let padded_mel_t = raw_max_mel_t.max(8).div_ceil(8) * 8;
    let enc_seq_len = padded_mel_t / 8;

    let mut packed = vec![0.0_f32; b * padded_mel_t * num_mel_bins];
    let mut valid_t0 = Vec::with_capacity(b);
    let mut valid_t1 = Vec::with_capacity(b);
    let mut valid_t2 = Vec::with_capacity(b);
    let mut valid_t3 = Vec::with_capacity(b);
    let mut valid_mel_frames = Vec::with_capacity(b);
    let mut valid_enc_frames = Vec::with_capacity(b);

    for (bi, feat) in features.iter().enumerate() {
        let vf = feat.valid_frames;
        let dst_off = bi * padded_mel_t * num_mel_bins;
        let valid_elems = vf * num_mel_bins;
        packed[dst_off..dst_off + valid_elems].copy_from_slice(&feat.data[..valid_elems]);

        let vt1 = conv2d_k3s2p1_out_dim(vf);
        let vt2 = conv2d_k3s2p1_out_dim(vt1);
        let vt3 = conv2d_k3s2p1_out_dim(vt2);
        valid_t0.push(vf as u32);
        valid_t1.push(vt1 as u32);
        valid_t2.push(vt2 as u32);
        valid_t3.push(vt3 as u32);
        valid_mel_frames.push(vf);
        valid_enc_frames.push(vt3);
    }

    write_f32_prefix(&mut ws.mel_buf, &packed)?;
    write_u32_prefix(&mut ws.valid_t0, &valid_t0)?;
    write_u32_prefix(&mut ws.valid_t1, &valid_t1)?;
    write_u32_prefix(&mut ws.valid_t2, &valid_t2)?;
    write_u32_prefix(&mut ws.valid_t3, &valid_t3)?;

    Ok((
        padded_mel_t,
        enc_seq_len,
        valid_mel_frames,
        valid_enc_frames,
    ))
}

/// Encode the 5-stage Conv2d subsampler, Macaron FastConformer layers (with optional
/// alignment taps and forced-alignment early exit), and `encoder.final_norm` into `encoder`.
#[allow(clippy::too_many_arguments)]
pub fn encode_fastconformer_batch(
    encoder: &Encoder<'_>,
    cfg: &CohereAsrV2Config,
    weights: &CohereAsrV2GpuWeights,
    ws: &EncoderWorkspace,
    batch_size: usize,
    padded_mel_t: usize,
    valid_mel_frames: Vec<usize>,
    valid_enc_frames: Vec<usize>,
    mode: EncoderRunMode,
    bidir_schedule: BidirAttnSchedule,
    allow_bf16_tensor_act: bool,
) -> Result<EncoderBatchOutput, GpuError> {
    let enc_cfg = &cfg.encoder_config;
    let aln_cfg = &cfg.alignment_head_config;
    let sub_c = enc_cfg.subsampling_conv_channels;
    let mel_bins = enc_cfg.num_mel_bins;
    let t0 = padded_mel_t;
    let f0 = mel_bins;
    let t1 = conv2d_k3s2p1_out_dim(t0);
    let f1 = conv2d_k3s2p1_out_dim(f0);
    let t2 = conv2d_k3s2p1_out_dim(t1);
    let f2 = conv2d_k3s2p1_out_dim(f1);
    let t3 = conv2d_k3s2p1_out_dim(t2);
    let f3 = conv2d_k3s2p1_out_dim(f2);
    let rows = batch_size * t3;
    let d = enc_cfg.hidden_size;
    let inter = enc_cfg.intermediate_size;
    let num_heads = enc_cfg.num_attention_heads;
    let head_dim = enc_cfg.resolved_head_dim();
    let eps = enc_cfg.rms_norm_eps as f32;
    let rope_theta = enc_cfg.rope_parameters.rope_theta as f32;
    let ff_scale = enc_cfg.feed_forward_residual_scale;
    let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();
    let linear_scratch = ws.linear_scratch.as_linear_scratch();

    // 1. 5-stage zero-transpose `[B, T, C, F]` Conv2d subsampling (`encoder.pre_encode`).
    encode_conv2d_sub_k3s2p1_f32(
        encoder,
        &Conv2dSubLaunch {
            batch_size,
            in_channels: 1,
            out_channels: sub_c,
            in_t: t0,
            in_f: f0,
            out_t: t1,
            out_f: f1,
            weight_dtype: weights.pre_encode.conv0.weight_dtype,
            bias_dtype: weights.pre_encode.conv0.bias_dtype,
            apply_silu: true,
            x: &ws.mel_buf,
            weight: &weights.pre_encode.conv0.weight,
            bias: Some(&weights.pre_encode.conv0.bias),
            valid_in_lens: Some(&ws.valid_t0),
            out: &ws.sub_a,
        },
    )?;
    encode_conv2d_dw_k3s2p1_f32(
        encoder,
        &Conv2dSubLaunch {
            batch_size,
            in_channels: sub_c,
            out_channels: sub_c,
            in_t: t1,
            in_f: f1,
            out_t: t2,
            out_f: f2,
            weight_dtype: weights.pre_encode.conv2.weight_dtype,
            bias_dtype: weights.pre_encode.conv2.bias_dtype,
            apply_silu: false,
            x: &ws.sub_a,
            weight: &weights.pre_encode.conv2.weight,
            bias: Some(&weights.pre_encode.conv2.bias),
            valid_in_lens: Some(&ws.valid_t1),
            out: &ws.sub_b,
        },
    )?;
    encode_conv2d_pw_k1s1_f32(
        encoder,
        &Conv2dPwLaunch {
            batch_size,
            seq_len: t2,
            freq_bins: f2,
            in_channels: sub_c,
            out_channels: sub_c,
            weight_dtype: weights.pre_encode.conv3.weight_dtype,
            bias_dtype: weights.pre_encode.conv3.bias_dtype,
            apply_silu: true,
            x: &ws.sub_b,
            weight: &weights.pre_encode.conv3.weight,
            bias: Some(&weights.pre_encode.conv3.bias),
            valid_lens: Some(&ws.valid_t2),
            out: &ws.sub_a,
        },
    )?;
    encode_conv2d_dw_k3s2p1_f32(
        encoder,
        &Conv2dSubLaunch {
            batch_size,
            in_channels: sub_c,
            out_channels: sub_c,
            in_t: t2,
            in_f: f2,
            out_t: t3,
            out_f: f3,
            weight_dtype: weights.pre_encode.conv5.weight_dtype,
            bias_dtype: weights.pre_encode.conv5.bias_dtype,
            apply_silu: false,
            x: &ws.sub_a,
            weight: &weights.pre_encode.conv5.weight,
            bias: Some(&weights.pre_encode.conv5.bias),
            valid_in_lens: Some(&ws.valid_t2),
            out: &ws.sub_b,
        },
    )?;
    encode_conv2d_pw_k1s1_f32(
        encoder,
        &Conv2dPwLaunch {
            batch_size,
            seq_len: t3,
            freq_bins: f3,
            in_channels: sub_c,
            out_channels: sub_c,
            weight_dtype: weights.pre_encode.conv6.weight_dtype,
            bias_dtype: weights.pre_encode.conv6.bias_dtype,
            apply_silu: true,
            x: &ws.sub_b,
            weight: &weights.pre_encode.conv6.weight,
            bias: Some(&weights.pre_encode.conv6.bias),
            valid_lens: Some(&ws.valid_t3),
            out: &ws.sub_a,
        },
    )?;

    // `pre_encode.out`: `[B * t3, sub_c * f3] -> [B * t3, d]` + bias (no post-linear zeroing,
    // matching `modeling_cohere_asr_v2.py:322`).
    encode_cohere_linear(
        encoder,
        rows,
        &ws.sub_a,
        &weights.pre_encode.out,
        &ws.enc_hidden,
        linear_scratch,
        allow_bf16_tensor_act,
    )?;
    let (pe_bias, pe_bias_dt) = weights.pre_encode.out.bias_parts();
    encode_bias_add_scale_residual_f32(
        encoder,
        &BiasResidualLaunch {
            batch_size,
            seq_len: t3,
            cols: d,
            bias_dtype: pe_bias_dt,
            scale: 1.0,
            x: &ws.enc_hidden,
            bias: pe_bias,
            residual: None,
            valid_lens: None,
            out: &ws.enc_hidden,
        },
    )?;

    // Determine early-exit layer index and active alignment taps.
    let (need_ctc, need_boundary, last_layer_inclusive, apply_final_norm) = match mode {
        EncoderRunMode::TranscribeOnly => (false, false, enc_cfg.num_hidden_layers - 1, true),
        EncoderRunMode::TranscribeWithTimestamps(TimestampResolution::Ms80) => {
            (true, false, enc_cfg.num_hidden_layers - 1, true)
        }
        EncoderRunMode::TranscribeWithTimestamps(TimestampResolution::Ms10) => {
            (true, true, enc_cfg.num_hidden_layers - 1, true)
        }
        EncoderRunMode::AlignOnly(TimestampResolution::Ms80) => {
            (true, false, aln_cfg.word_timestamp_layer, false)
        }
        EncoderRunMode::AlignOnly(TimestampResolution::Ms10) => (
            true,
            true,
            aln_cfg
                .word_timestamp_layer
                .max(aln_cfg.word_boundary_layer),
            false,
        ),
    };

    let mut has_ctc_logits = false;
    let mut has_boundary_logits = false;

    // 2. Macaron FastConformer layers `0..=last_layer_inclusive`.
    for (layer_idx, layer) in weights
        .encoder_layers
        .iter()
        .enumerate()
        .take(last_layer_inclusive + 1)
    {
        // Sub-block 1: Macaron FFN1 (`scale = 0.5`).
        encode_rmsnorm(
            encoder,
            &ws.enc_hidden,
            &layer.norm_ffn1,
            &ws.normed,
            d,
            rows,
            eps,
        )?;
        encode_cohere_swiglu_down(
            encoder,
            rows,
            inter,
            &ws.normed,
            &layer.ffn1_gate_up,
            &layer.ffn1_down,
            &ws.ff_gate_up,
            &ws.ff_act,
            &ws.proj_tmp,
            &ws.linear_scratch,
            allow_bf16_tensor_act,
        )?;
        let (d1_b, d1_dt) = layer.ffn1_down.bias_parts();
        encode_bias_add_scale_residual_f32(
            encoder,
            &BiasResidualLaunch {
                batch_size,
                seq_len: t3,
                cols: d,
                bias_dtype: d1_dt,
                scale: ff_scale,
                x: &ws.proj_tmp,
                bias: d1_b,
                residual: Some(&ws.enc_hidden),
                valid_lens: None,
                out: &ws.enc_hidden,
            },
        )?;

        // Sub-block 2: Bidirectional Self-Attention (`scale = 1.0`).
        encode_rmsnorm(
            encoder,
            &ws.enc_hidden,
            &layer.norm_self_att,
            &ws.normed,
            d,
            rows,
            eps,
        )?;
        match &layer.attn_qkv {
            StackedCohereLinear::Stacked {
                linear,
                combined_bias_f32,
                ..
            } => {
                encode_cohere_linear(
                    encoder,
                    rows,
                    &ws.normed,
                    linear,
                    &ws.ff_gate_up,
                    linear_scratch,
                    allow_bf16_tensor_act,
                )?;
                encode_qkv_split_qk_rmsnorm_rope_f32(
                    encoder,
                    &QkvSplitQkRmsNormRopeLaunch {
                        batch_size,
                        seq_len: t3,
                        num_q_heads: num_heads,
                        num_kv_heads: num_heads,
                        head_dim,
                        rotary_dim: head_dim,
                        pos_offset: 0,
                        eps,
                        rope_theta,
                        bias_dtype: ParamDtype::F32,
                        qkv: &ws.ff_gate_up,
                        qkv_bias: combined_bias_f32.as_ref(),
                        q_norm_weight: Some(&layer.attn_q_norm),
                        k_norm_weight: &layer.attn_k_norm,
                        valid_lens: Some(&ws.valid_t3),
                        q_out: Some(&ws.q_buf),
                        k_out: &ws.k_buf,
                        v_out: &ws.v_buf,
                    },
                )?;
            }
            StackedCohereLinear::Separate(parts) => {
                encode_cohere_siblings_shared_input(
                    encoder,
                    rows,
                    &ws.normed,
                    &[
                        (&parts[0], &ws.q_buf),
                        (&parts[1], &ws.k_buf),
                        (&parts[2], &ws.v_buf),
                    ],
                    &ws.linear_scratch,
                    allow_bf16_tensor_act,
                )?;
                for (lin, dst) in [
                    (&parts[0], &ws.q_buf),
                    (&parts[1], &ws.k_buf),
                    (&parts[2], &ws.v_buf),
                ] {
                    if let (Some(b), dt) = lin.bias_parts() {
                        encode_bias_add_scale_residual_f32(
                            encoder,
                            &BiasResidualLaunch {
                                batch_size,
                                seq_len: t3,
                                cols: d,
                                bias_dtype: dt,
                                scale: 1.0,
                                x: dst,
                                bias: Some(b),
                                residual: None,
                                valid_lens: None,
                                out: dst,
                            },
                        )?;
                    }
                }
                encode_qk_rmsnorm_rope_f32(
                    encoder,
                    &QkRmsNormRopeLaunch {
                        batch_size,
                        seq_len: t3,
                        num_heads,
                        head_dim,
                        rotary_dim: head_dim,
                        pos_offset: 0,
                        eps,
                        rope_theta,
                        input_dtype: ParamDtype::F32,
                        weight_dtype: ParamDtype::F32,
                        x: &ws.q_buf,
                        weight: &layer.attn_q_norm,
                        valid_lens: Some(&ws.valid_t3),
                        cu_seqlens: None,
                        pos_offsets: None,
                        out: &ws.q_buf,
                    },
                )?;
                encode_qk_rmsnorm_rope_f32(
                    encoder,
                    &QkRmsNormRopeLaunch {
                        batch_size,
                        seq_len: t3,
                        num_heads,
                        head_dim,
                        rotary_dim: head_dim,
                        pos_offset: 0,
                        eps,
                        rope_theta,
                        input_dtype: ParamDtype::F32,
                        weight_dtype: ParamDtype::F32,
                        x: &ws.k_buf,
                        weight: &layer.attn_k_norm,
                        valid_lens: Some(&ws.valid_t3),
                        cu_seqlens: None,
                        pos_offsets: None,
                        out: &ws.k_buf,
                    },
                )?;
            }
        }
        encode_bidir_attn_f32(
            encoder,
            &BidirAttnLaunch {
                batch_size,
                seq_len: t3,
                max_seq_len: t3,
                num_q_heads: num_heads,
                num_kv_heads: num_heads,
                head_dim,
                scale: attn_scale,
                schedule: bidir_schedule,
                q: &ws.q_buf,
                k: &ws.k_buf,
                v: &ws.v_buf,
                valid_lens: Some(&ws.valid_t3),
                cu_seqlens: None,
                out: &ws.attn_out,
                q_offset_bytes: 0,
                k_offset_bytes: 0,
                v_offset_bytes: 0,
                out_offset_bytes: 0,
            },
        )?;
        encode_cohere_linear(
            encoder,
            rows,
            &ws.attn_out,
            &layer.attn_out,
            &ws.proj_tmp,
            linear_scratch,
            allow_bf16_tensor_act,
        )?;
        let (ao_b, ao_dt) = layer.attn_out.bias_parts();
        encode_bias_add_scale_residual_f32(
            encoder,
            &BiasResidualLaunch {
                batch_size,
                seq_len: t3,
                cols: d,
                bias_dtype: ao_dt,
                scale: 1.0,
                x: &ws.proj_tmp,
                bias: ao_b,
                residual: Some(&ws.enc_hidden),
                valid_lens: None,
                out: &ws.enc_hidden,
            },
        )?;

        // Sub-block 3: Conformer Convolution Module (`scale = 1.0`).
        encode_rmsnorm(
            encoder,
            &ws.enc_hidden,
            &layer.norm_conv,
            &ws.normed,
            d,
            rows,
            eps,
        )?;
        encode_cohere_linear(
            encoder,
            rows,
            &ws.normed,
            &layer.conv_pw1,
            &ws.pw1_buf,
            linear_scratch,
            allow_bf16_tensor_act,
        )?;
        let (pw1_b, pw1_dt) = layer.conv_pw1.bias_parts();
        encode_conformer_glu_dwconv1d_silu_f32(
            encoder,
            &ConformerConvLaunch {
                batch_size,
                seq_len: t3,
                max_seg_len: t3,
                channels: d,
                kernel_size: enc_cfg.conv_kernel_size,
                pw1_bias_dtype: pw1_dt,
                dw_weight_dtype: ParamDtype::F32,
                dw_bias_dtype: ParamDtype::F32,
                pw1_out: &ws.pw1_buf,
                pw1_bias: pw1_b,
                dw_weight: &layer.conv_folded_dw_weight,
                dw_bias: Some(&layer.conv_folded_dw_bias),
                valid_lens: Some(&ws.valid_t3),
                cu_seqlens: None,
                out: &ws.conv_mid,
            },
        )?;
        encode_cohere_linear(
            encoder,
            rows,
            &ws.conv_mid,
            &layer.conv_pw2,
            &ws.proj_tmp,
            linear_scratch,
            allow_bf16_tensor_act,
        )?;
        let (pw2_b, pw2_dt) = layer.conv_pw2.bias_parts();
        encode_bias_add_scale_residual_f32(
            encoder,
            &BiasResidualLaunch {
                batch_size,
                seq_len: t3,
                cols: d,
                bias_dtype: pw2_dt,
                scale: 1.0,
                x: &ws.proj_tmp,
                bias: pw2_b,
                residual: Some(&ws.enc_hidden),
                valid_lens: None,
                out: &ws.enc_hidden,
            },
        )?;

        // Sub-block 4: Macaron FFN2 (`scale = 0.5`).
        encode_rmsnorm(
            encoder,
            &ws.enc_hidden,
            &layer.norm_ffn2,
            &ws.normed,
            d,
            rows,
            eps,
        )?;
        encode_cohere_swiglu_down(
            encoder,
            rows,
            inter,
            &ws.normed,
            &layer.ffn2_gate_up,
            &layer.ffn2_down,
            &ws.ff_gate_up,
            &ws.ff_act,
            &ws.proj_tmp,
            &ws.linear_scratch,
            allow_bf16_tensor_act,
        )?;
        let (d2_b, d2_dt) = layer.ffn2_down.bias_parts();
        encode_bias_add_scale_residual_f32(
            encoder,
            &BiasResidualLaunch {
                batch_size,
                seq_len: t3,
                cols: d,
                bias_dtype: d2_dt,
                scale: ff_scale,
                x: &ws.proj_tmp,
                bias: d2_b,
                residual: Some(&ws.enc_hidden),
                valid_lens: None,
                out: &ws.enc_hidden,
            },
        )?;

        // Alignment head taps immediately after layer output (BEFORE `encoder.final_norm`).
        if need_ctc && layer_idx == aln_cfg.word_timestamp_layer {
            encode_ctc_head(
                encoder,
                batch_size,
                t3,
                &ws.enc_hidden,
                &weights.ctc_head,
                &ws.ctc_logits,
                linear_scratch,
                allow_bf16_tensor_act,
            )?;
            has_ctc_logits = true;
        }
        if need_boundary && layer_idx == aln_cfg.word_boundary_layer {
            encode_boundary_head(
                encoder,
                aln_cfg,
                mel_bins,
                batch_size,
                t3,
                t0,
                &ws.enc_hidden,
                &ws.mel_buf,
                &ws.valid_t0,
                &weights.boundary_head,
                &BoundaryHeadScratch {
                    bnd_a: &ws.bnd_a,
                    bnd_h: &ws.bnd_h,
                    bnd_norm: &ws.bnd_norm,
                    bnd_conv: &ws.bnd_conv,
                    bnd_pw: &ws.bnd_pw,
                },
                &ws.boundary_logits,
                linear_scratch,
                allow_bf16_tensor_act,
            )?;
            has_boundary_logits = true;
        }
    }

    if apply_final_norm {
        encode_rmsnorm(
            encoder,
            &ws.enc_hidden,
            &weights.encoder_final_norm,
            &ws.enc_final,
            d,
            rows,
            eps,
        )?;
    }

    Ok(EncoderBatchOutput {
        batch_size,
        padded_mel_t,
        enc_seq_len: t3,
        valid_mel_frames,
        valid_enc_frames,
        layers_executed: last_layer_inclusive + 1,
        has_ctc_logits,
        has_boundary_logits,
    })
}

fn ensure_buf(device: &Device, slot: &mut Option<Buffer>, bytes: usize) -> Result<(), GpuError> {
    if slot.as_ref().is_none_or(|b| b.len() < bytes) {
        *slot = Some(device.buffer(bytes)?);
    }
    Ok(())
}

fn write_f32_prefix(buf: &mut Buffer, values: &[f32]) -> Result<(), GpuError> {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(values));
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    buf.write_range(0, &bytes)
}

fn write_u32_prefix(buf: &mut Buffer, values: &[u32]) -> Result<(), GpuError> {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(values));
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    buf.write_range(0, &bytes)
}
