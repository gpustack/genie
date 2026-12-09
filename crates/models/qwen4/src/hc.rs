#![forbid(unsafe_code)]

//! Multi-stream gated residual hyper-connections (`hc_count = 4`,
//! `hc_lowrank = 256`) for `qwen4_moe`.
//!
//! Supports all three checkpoint layouts produced by
//! [`crate::weights::Qwen4Weights`]:
//! - [`HcProjectionLayout::Separate`]: distinct `input_mix_weight_down` and
//!   `block_inject_weight` projections.
//! - [`HcProjectionLayout::Folded`]: a single fused `[hc_lowrank + hc_count, hc*H]`
//!   matrix where rows `0..hc_lowrank` are the down projection and rows
//!   `hc_lowrank..hc_lowrank + hc_count` are the injection gate projection.
//! - [`HcProjectionLayout::MixOnly`]: final `hyper_connection_mixer` before
//!   `lm_head` (no injection branch).

use std::fmt;

use metal::nn::moe::{
    encode_hc_up_gated_mix_q8_g64_m16_typed, encode_q8_matmul_sg_tensor_m16_sk8_part_typed,
    HC_UP_GATED_MIX_Q8_G64_M16_KERNEL, Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
};
use metal::nn::{
    encode_f32_to_f16_g64_into, encode_f32_to_f16_into, encode_f32_to_i8_g64_into,
    encode_grouped_rmsnorm, encode_hc_down_inject_q4_g64_r1, encode_hc_gated_mix,
    encode_hc_gated_mix_to_f16_g64_into, encode_hc_inject_gate,
    encode_hc_inject_scale_add_bf16_rows, encode_hc_inject_scale_add_rmsnorm_bf16_rows,
    encode_hc_inject_scale_add_rmsnorm_f16_g64_into, encode_hc_inject_scale_add_rmsnorm_f16_into,
    encode_hc_mxu_g64_r1, encode_hc_silu_scale, encode_hc_split_silu_inject_gate,
    encode_hc_split_silu_inject_to_f16_g64_into,
    encode_hc_split_silu_inject_to_f16_g64_splitk_into,
    encode_hc_split_silu_inject_to_f16_splitk_into, encode_hc_up_gated_mix_q4_g64_r1,
    encode_hc_up_gated_mix_w4a16_mxu_m16, encode_linear_typed, encode_q4_decode_g64_f32,
    encode_q4_gemv_mxu, encode_q4_matmul_w4a16_mxu, encode_q4_matmul_w4a16_mxu_m16_sk8_part,
    encode_q4_matmul_w4a8_mxu, encode_q4_repack_w4a8_mxu_g64, encode_q8_matmul_pair,
    hc_mxu_r1_part_bytes, mxu_q4_bytes, q4_tensor_padded_rows, required_gated_hc_kernels,
    w4a8_scales_bytes, Buffer, Device, Encoder, F32Act, GpuError, GroupedRmsNormShape,
    HcGatedMixShape, HcInjectRmsNormShape, HcSplitSiluInjectShape, HcUpGatedMixQ4Shape,
    LinearBackend, LinearInput, LinearParams, LinearScratch, LinearWeight, MxuEpilogue,
    MxuF16G64Act, MxuGroupSize, MxuQ4Weight, MxuSchedule, Q8Projection, RawF16Act,
    StridedUnaryScaleShape, HC_DOWN_INJECT_Q4_G64_R1_KERNEL,
    HC_DOWN_INJECT_Q4_MXU_PART_G64_R1_KERNEL, HC_GATED_MIX_TO_F16_G64_KERNEL,
    HC_INJECT_SCALE_ADD_RMSNORM_F16_G64_KERNEL, HC_INJECT_SCALE_ADD_RMSNORM_F16_KERNEL,
    HC_SPLIT_SILU_INJECT_TO_F16_G64_KERNEL, HC_SPLIT_SILU_INJECT_TO_F16_KERNEL,
    HC_UP_GATED_MIX_Q4_G64_R1_KERNEL, HC_UP_GATED_MIX_Q4_MXU_G64_R1_KERNEL,
    HC_UP_GATED_MIX_W4A16_MXU_M16_KERNEL, MXU_OUT_BLOCK, Q4_MATMUL_W4A16_MXU_M16_SK8_PART_KERNEL,
};

use crate::weights::{
    GpuLinearWeight, HcLayerSpec, HcProjectionLayout, QuantBits, Qwen4UploadContext,
    Qwen4WeightError, Qwen4Weights,
};

/// Errors produced by hyper-connection validation, CPU reference execution, or
/// Metal GPU encoding.
#[derive(Debug)]
pub enum HcError {
    /// Invalid geometry or mismatched slice length.
    InvalidShape {
        context: &'static str,
        detail: String,
    },
    /// Underlying weight loading or upload failure.
    Weight(Qwen4WeightError),
    /// Underlying Metal device or encoder failure.
    Gpu(GpuError),
}

impl fmt::Display for HcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape { context, detail } => {
                write!(f, "hyper-connection shape error in {context}: {detail}")
            }
            Self::Weight(err) => write!(f, "hyper-connection weight error: {err}"),
            Self::Gpu(err) => write!(f, "hyper-connection GPU error: {err}"),
        }
    }
}

impl std::error::Error for HcError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidShape { .. } => None,
            Self::Weight(err) => Some(err),
            Self::Gpu(err) => Some(err),
        }
    }
}

impl From<Qwen4WeightError> for HcError {
    fn from(err: Qwen4WeightError) -> Self {
        Self::Weight(err)
    }
}

impl From<GpuError> for HcError {
    fn from(err: GpuError) -> Self {
        Self::Gpu(err)
    }
}

/// CPU FP32 projection layout for one hyper-connection block.
#[derive(Debug, Clone)]
pub enum HcCpuLayout {
    /// Separate `down [hc_lowrank, hc*H]` and `inject [hc_count, hc*H]` matrices.
    Separate { down: Vec<f32>, inject: Vec<f32> },
    /// Folded `down_and_inject [hc_lowrank + hc_count, hc*H]` matrix.
    Folded { down_and_inject: Vec<f32> },
    /// Final mixer (`down [hc_lowrank, hc*H]` only, no injection output).
    MixOnly { down: Vec<f32> },
}

/// CPU FP32 weights for one hyper-connection module.
///
/// `hc_norm` stores the raw checkpoint zero-centered weight (`1 + w` is applied
/// inside [`hc_mix_cpu`]).
#[derive(Debug, Clone)]
pub struct HcCpuWeights {
    pub hc_count: usize,
    pub hidden_size: usize,
    pub hc_lowrank: usize,
    pub rms_norm_eps: f32,
    pub hc_norm: Vec<f32>,
    pub input_mix_up: Vec<f32>,
    pub layout: HcCpuLayout,
}

impl HcCpuWeights {
    /// Flattened multi-stream width (`hc_count * hidden_size`).
    pub const fn hc_hidden_size(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    /// Validate all matrix and norm vector dimensions.
    pub fn validate(&self) -> Result<(), HcError> {
        if self.hc_count == 0 || self.hidden_size == 0 || self.hc_lowrank == 0 {
            return Err(HcError::InvalidShape {
                context: "HcCpuWeights::validate",
                detail: format!(
                    "hc_count ({}), hidden_size ({}), and hc_lowrank ({}) must be non-zero",
                    self.hc_count, self.hidden_size, self.hc_lowrank
                ),
            });
        }
        let hc_hidden = self.hc_hidden_size();
        if self.hc_norm.len() != hc_hidden {
            return Err(HcError::InvalidShape {
                context: "hc_norm",
                detail: format!("expected {hc_hidden} elements, got {}", self.hc_norm.len()),
            });
        }
        let expected_up = hc_hidden * self.hc_lowrank;
        if self.input_mix_up.len() != expected_up {
            return Err(HcError::InvalidShape {
                context: "input_mix_up",
                detail: format!(
                    "expected {expected_up} elements, got {}",
                    self.input_mix_up.len()
                ),
            });
        }
        match &self.layout {
            HcCpuLayout::Separate { down, inject } => {
                if down.len() != self.hc_lowrank * hc_hidden {
                    return Err(HcError::InvalidShape {
                        context: "separate.down",
                        detail: format!(
                            "expected {} elements, got {}",
                            self.hc_lowrank * hc_hidden,
                            down.len()
                        ),
                    });
                }
                if inject.len() != self.hc_count * hc_hidden {
                    return Err(HcError::InvalidShape {
                        context: "separate.inject",
                        detail: format!(
                            "expected {} elements, got {}",
                            self.hc_count * hc_hidden,
                            inject.len()
                        ),
                    });
                }
            }
            HcCpuLayout::Folded { down_and_inject } => {
                let expected = (self.hc_lowrank + self.hc_count) * hc_hidden;
                if down_and_inject.len() != expected {
                    return Err(HcError::InvalidShape {
                        context: "folded.down_and_inject",
                        detail: format!(
                            "expected {expected} elements, got {}",
                            down_and_inject.len()
                        ),
                    });
                }
            }
            HcCpuLayout::MixOnly { down } => {
                if down.len() != self.hc_lowrank * hc_hidden {
                    return Err(HcError::InvalidShape {
                        context: "mix_only.down",
                        detail: format!(
                            "expected {} elements, got {}",
                            self.hc_lowrank * hc_hidden,
                            down.len()
                        ),
                    });
                }
            }
        }
        Ok(())
    }
}

/// Output of [`hc_mix_cpu`].
#[derive(Debug, Clone)]
pub struct HcMixOutput {
    /// Mixed branch input `[tokens, hidden_size]`.
    pub mixed: Vec<f32>,
    /// Per-stream injection gates `[tokens, hc_count]` (`None` for [`HcCpuLayout::MixOnly`]).
    pub inject_weights: Option<Vec<f32>>,
}

/// Expand single-stream embeddings `[tokens, hidden_size]` into
/// `[tokens, hc_count * hidden_size]` by repeating each row `hc_count` times.
pub fn expand_streams_cpu(
    hidden: &[f32],
    tokens: usize,
    hc_count: usize,
    hidden_size: usize,
) -> Result<Vec<f32>, HcError> {
    if hidden.len() != tokens * hidden_size {
        return Err(HcError::InvalidShape {
            context: "expand_streams_cpu",
            detail: format!(
                "expected {} elements for [{tokens}, {hidden_size}], got {}",
                tokens * hidden_size,
                hidden.len()
            ),
        });
    }
    let mut out = Vec::with_capacity(tokens * hc_count * hidden_size);
    for t in 0..tokens {
        let row = &hidden[t * hidden_size..(t + 1) * hidden_size];
        for _ in 0..hc_count {
            out.extend_from_slice(row);
        }
    }
    Ok(out)
}

/// Grouped RMSNorm over `[tokens, num_groups, group_dim]` with zero-centered
/// weights (`effective_weight = 1.0 + weight`).
pub(crate) fn grouped_rmsnorm_zero_centered_cpu(
    x: &[f32],
    zero_centered_weight: &[f32],
    tokens: usize,
    num_groups: usize,
    group_dim: usize,
    eps: f32,
) -> Result<Vec<f32>, HcError> {
    let total = tokens * num_groups * group_dim;
    if x.len() != total {
        return Err(HcError::InvalidShape {
            context: "grouped_rmsnorm_zero_centered_cpu.x",
            detail: format!("expected {total} elements, got {}", x.len()),
        });
    }
    if zero_centered_weight.len() != num_groups * group_dim {
        return Err(HcError::InvalidShape {
            context: "grouped_rmsnorm_zero_centered_cpu.weight",
            detail: format!(
                "expected {} elements, got {}",
                num_groups * group_dim,
                zero_centered_weight.len()
            ),
        });
    }
    let mut out = vec![0.0f32; total];
    for t in 0..tokens {
        for g in 0..num_groups {
            let row_off = (t * num_groups + g) * group_dim;
            let w_off = g * group_dim;
            let mut sum_sq = 0.0f64;
            for d in 0..group_dim {
                let v = f64::from(x[row_off + d]);
                sum_sq += v * v;
            }
            let inv_rms = 1.0f64 / (sum_sq / (group_dim as f64) + f64::from(eps)).sqrt();
            for d in 0..group_dim {
                let eff_w = 1.0f64 + f64::from(zero_centered_weight[w_off + d]);
                out[row_off + d] = (f64::from(x[row_off + d]) * inv_rms * eff_w) as f32;
            }
        }
    }
    Ok(out)
}

#[inline]
pub(crate) fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// FP64-accumulated dense linear projection `out[t, o] = sum_i x[t, i] * w[o, i]`.
pub(crate) fn matmul_nt_cpu(
    x: &[f32],
    w: &[f32],
    tokens: usize,
    out_features: usize,
    in_features: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens * out_features];
    for t in 0..tokens {
        let x_row = &x[t * in_features..(t + 1) * in_features];
        let o_row = &mut out[t * out_features..(t + 1) * out_features];
        for (o, dst) in o_row.iter_mut().enumerate() {
            let w_row = &w[o * in_features..(o + 1) * in_features];
            let mut acc = 0.0f64;
            for i in 0..in_features {
                acc += f64::from(x_row[i]) * f64::from(w_row[i]);
            }
            *dst = acc as f32;
        }
    }
    out
}

/// CPU FP64/FP32 reference for hyper-connection stream mixing and injection gate
/// computation.
pub fn hc_mix_cpu(
    weights: &HcCpuWeights,
    hyper_in: &[f32],
    tokens: usize,
) -> Result<HcMixOutput, HcError> {
    weights.validate()?;
    let hc_hidden = weights.hc_hidden_size();
    if hyper_in.len() != tokens * hc_hidden {
        return Err(HcError::InvalidShape {
            context: "hc_mix_cpu.hyper_in",
            detail: format!(
                "expected {} elements, got {}",
                tokens * hc_hidden,
                hyper_in.len()
            ),
        });
    }
    let normed = grouped_rmsnorm_zero_centered_cpu(
        hyper_in,
        &weights.hc_norm,
        tokens,
        weights.hc_count,
        weights.hidden_size,
        weights.rms_norm_eps,
    )?;

    let inv_scale = 1.0f64 / (weights.hc_count as f64);
    let (down_raw, inject_raw) = match &weights.layout {
        HcCpuLayout::Separate { down, inject } => (
            matmul_nt_cpu(&normed, down, tokens, weights.hc_lowrank, hc_hidden),
            Some(matmul_nt_cpu(
                &normed,
                inject,
                tokens,
                weights.hc_count,
                hc_hidden,
            )),
        ),
        HcCpuLayout::Folded { down_and_inject } => {
            let total_rows = weights.hc_lowrank + weights.hc_count;
            let both = matmul_nt_cpu(&normed, down_and_inject, tokens, total_rows, hc_hidden);
            let mut down = vec![0.0f32; tokens * weights.hc_lowrank];
            let mut inject = vec![0.0f32; tokens * weights.hc_count];
            for t in 0..tokens {
                let row = &both[t * total_rows..(t + 1) * total_rows];
                down[t * weights.hc_lowrank..(t + 1) * weights.hc_lowrank]
                    .copy_from_slice(&row[..weights.hc_lowrank]);
                inject[t * weights.hc_count..(t + 1) * weights.hc_count]
                    .copy_from_slice(&row[weights.hc_lowrank..]);
            }
            (down, Some(inject))
        }
        HcCpuLayout::MixOnly { down } => (
            matmul_nt_cpu(&normed, down, tokens, weights.hc_lowrank, hc_hidden),
            None,
        ),
    };

    let mut lo = vec![0.0f32; tokens * weights.hc_lowrank];
    for (dst, &src) in lo.iter_mut().zip(down_raw.iter()) {
        *dst = silu_f64(f64::from(src) * inv_scale) as f32;
    }

    let up_raw = matmul_nt_cpu(
        &lo,
        &weights.input_mix_up,
        tokens,
        hc_hidden,
        weights.hc_lowrank,
    );
    let mut mixed = vec![0.0f32; tokens * weights.hidden_size];
    for t in 0..tokens {
        for d in 0..weights.hidden_size {
            let mut sum = 0.0f64;
            for s in 0..weights.hc_count {
                let idx = (t * weights.hc_count + s) * weights.hidden_size + d;
                sum += sigmoid_f64(f64::from(up_raw[idx])) * f64::from(normed[idx]);
            }
            mixed[t * weights.hidden_size + d] = (sum * inv_scale) as f32;
        }
    }

    let inject_weights = inject_raw.map(|raw| {
        raw.into_iter()
            .map(|v| (2.0 * sigmoid_f64(f64::from(v) * inv_scale)) as f32)
            .collect()
    });

    Ok(HcMixOutput {
        mixed,
        inject_weights,
    })
}

/// CPU FP64/FP32 reference for hyper-connection residual injection:
/// `hyper_out[t, s, d] = hyper_in[t, s, d] + branch[t, d] * inject_weights[t, s]`.
pub fn hc_inject_cpu(
    hyper_in: &[f32],
    branch: &[f32],
    inject_weights: &[f32],
    tokens: usize,
    hc_count: usize,
    hidden_size: usize,
) -> Result<Vec<f32>, HcError> {
    let hc_hidden = hc_count * hidden_size;
    if hyper_in.len() != tokens * hc_hidden {
        return Err(HcError::InvalidShape {
            context: "hc_inject_cpu.hyper_in",
            detail: format!(
                "expected {} elements, got {}",
                tokens * hc_hidden,
                hyper_in.len()
            ),
        });
    }
    if branch.len() != tokens * hidden_size {
        return Err(HcError::InvalidShape {
            context: "hc_inject_cpu.branch",
            detail: format!(
                "expected {} elements, got {}",
                tokens * hidden_size,
                branch.len()
            ),
        });
    }
    if inject_weights.len() != tokens * hc_count {
        return Err(HcError::InvalidShape {
            context: "hc_inject_cpu.inject_weights",
            detail: format!(
                "expected {} elements, got {}",
                tokens * hc_count,
                inject_weights.len()
            ),
        });
    }
    let mut out = vec![0.0f32; tokens * hc_hidden];
    for t in 0..tokens {
        for s in 0..hc_count {
            let w = f64::from(inject_weights[t * hc_count + s]);
            for d in 0..hidden_size {
                let idx = (t * hc_count + s) * hidden_size + d;
                let b = f64::from(branch[t * hidden_size + d]);
                out[idx] = (f64::from(hyper_in[idx]) + b * w) as f32;
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Metal GPU linear adapter & hyper-connection GPU encoder helpers
// ---------------------------------------------------------------------------

/// Metal kernels required for hyper-connection GPU execution (excluding generic
/// linear kernels, which depend on checkpoint quantization formats).
pub fn required_hc_kernels() -> Vec<&'static str> {
    required_gated_hc_kernels()
}

/// Convert raw zero-centered checkpoint norm weights into one-centered FP32
/// weights (`1.0 + w`) expected by `metal::nn::encode_grouped_rmsnorm`.
pub fn one_centered_norm_weights(zero_centered: &[f32]) -> Vec<f32> {
    zero_centered.iter().map(|&w| 1.0f32 + w).collect()
}

pub(crate) fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(crate) fn u32_to_le_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(crate) fn buffer_from_f32(device: &Device, vals: &[f32]) -> Result<Buffer, GpuError> {
    device.buffer_from_bytes(&f32_to_le_bytes(vals))
}

pub(crate) fn buffer_from_u32(device: &Device, vals: &[u32]) -> Result<Buffer, GpuError> {
    device.buffer_from_bytes(&u32_to_le_bytes(vals))
}

pub(crate) fn read_buffer_f32(buf: &Buffer, count: usize) -> Result<Vec<f32>, GpuError> {
    buf.read_range_f32(0, count)
}

/// Encode a [`GpuLinearWeight`] (`BF16`, `Q{4,5,6,8}G64`, or Apple10 `MxuQ4`)
/// with FP32 output.
pub fn encode_gpu_linear(
    encoder: &Encoder<'_>,
    rows: usize,
    weight: &GpuLinearWeight,
    input: &Buffer,
    out: &Buffer,
    activation_scratch: Option<&Buffer>,
    row_sums_scratch: Option<&Buffer>,
) -> Result<LinearBackend, GpuError> {
    encode_gpu_linear_ext(
        encoder,
        rows,
        weight,
        input,
        out,
        activation_scratch,
        row_sums_scratch,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn encode_mxu_q4_f32(
    encoder: &Encoder<'_>,
    rows: usize,
    mxu: &MxuQ4Weight,
    input: &Buffer,
    out: &Buffer,
    activation_scratch: Option<&Buffer>,
    row_sums_scratch: Option<&Buffer>,
    w4a8_scratch: Option<(&Buffer, &Buffer)>,
) -> Result<LinearBackend, GpuError> {
    if rows == 1 {
        encode_q4_gemv_mxu(
            encoder,
            1,
            mxu.in_features,
            input,
            mxu,
            out,
            0,
            None,
            MxuEpilogue::F32,
        )?;
        return Ok(LinearBackend::Q4Row);
    }
    if rows > 16 {
        if let Some((codes, scales)) = w4a8_scratch {
            let w4a8_act =
                encode_f32_to_i8_g64_into(encoder, rows, mxu.in_features, input, codes, scales)?;
            encode_q4_matmul_w4a8_mxu(
                encoder,
                rows,
                mxu.in_features,
                w4a8_act.codes(),
                w4a8_act.scales(),
                mxu,
                out,
                0,
                None,
                MxuEpilogue::F32,
                MxuSchedule::Auto,
            )?;
            return Ok(LinearBackend::Q4TensorW4A8);
        }
    }
    let act = activation_scratch
        .ok_or_else(|| GpuError::Encode("MxuQ4 multi-row requires activation_scratch".into()))?;
    let scales = row_sums_scratch
        .ok_or_else(|| GpuError::Encode("MxuQ4 multi-row requires row_sums_scratch".into()))?;
    let mxu_act = encode_f32_to_f16_g64_into(encoder, rows, mxu.in_features, input, act, scales)?;
    encode_q4_matmul_w4a16_mxu(
        encoder,
        rows,
        mxu.in_features,
        mxu_act.half(),
        mxu_act.scales(),
        mxu,
        out,
        0,
        None,
        MxuEpilogue::F32,
    )?;
    Ok(LinearBackend::Q4TensorF16)
}

/// Extended [`encode_gpu_linear`] accepting optional W4A8 `(codes, scales)` scratch
/// for Apple10 `MxuQ4` prefill (`rows > 16`).
#[allow(clippy::too_many_arguments)]
pub fn encode_gpu_linear_ext(
    encoder: &Encoder<'_>,
    rows: usize,
    weight: &GpuLinearWeight,
    input: &Buffer,
    out: &Buffer,
    activation_scratch: Option<&Buffer>,
    row_sums_scratch: Option<&Buffer>,
    w4a8_scratch: Option<(&Buffer, &Buffer)>,
) -> Result<LinearBackend, GpuError> {
    if let GpuLinearWeight::MxuQ4(mxu) = weight {
        return encode_mxu_q4_f32(
            encoder,
            rows,
            mxu,
            input,
            out,
            activation_scratch,
            row_sums_scratch,
            w4a8_scratch,
        );
    }

    let scratch = LinearScratch::new()
        .with_activation(activation_scratch)
        .with_skinny_row_sums(row_sums_scratch)
        .with_w4a8_codes(w4a8_scratch.map(|(c, _)| c))
        .with_mxu_or_w4a8_scales(w4a8_scratch.map(|(_, s)| s));
    match weight {
        GpuLinearWeight::Bf16 {
            out_features,
            in_features,
            weight,
        } => encode_linear_typed(
            encoder,
            LinearParams::f32_out(rows, *out_features, *in_features),
            LinearInput::F32(F32Act::new(input.clone(), rows, *in_features)?),
            LinearWeight::Bf16 { weight },
            out,
            scratch,
        ),
        GpuLinearWeight::AffineG64(aff) => {
            if rows == 1
                && aff.bits == QuantBits::Q4
                && aff.out_features.is_multiple_of(4)
                && aff.in_features.is_multiple_of(64)
                && input.gpu_address().is_multiple_of(16)
                && aff.weight.gpu_address().is_multiple_of(16)
                && encoder.supports_q4_decode_g64()
            {
                encode_q4_decode_g64_f32(
                    encoder,
                    aff.out_features,
                    aff.in_features,
                    input,
                    &aff.weight,
                    &aff.scales,
                    &aff.biases,
                    out,
                )?;
                return Ok(LinearBackend::Q4Row);
            }
            let linear_w = match aff.bits {
                QuantBits::Q4 => LinearWeight::Q4G64 {
                    packed: &aff.weight,
                    scales: &aff.scales,
                    biases: &aff.biases,
                },
                QuantBits::Q5 => LinearWeight::Q5G64 {
                    packed: &aff.weight,
                    scales: &aff.scales,
                    biases: &aff.biases,
                },
                QuantBits::Q6 => LinearWeight::Q6G64 {
                    packed: &aff.weight,
                    scales: &aff.scales,
                    biases: &aff.biases,
                },
                QuantBits::Q8 => LinearWeight::Q8G64 {
                    packed: &aff.weight,
                    scales: &aff.scales,
                    biases: &aff.biases,
                },
            };
            encode_linear_typed(
                encoder,
                LinearParams::with_w4a8(
                    rows,
                    aff.out_features,
                    aff.in_features,
                    w4a8_scratch.is_some() && aff.bits == QuantBits::Q4,
                ),
                LinearInput::F32(F32Act::new(input.clone(), rows, aff.in_features)?),
                linear_w,
                out,
                scratch,
            )
        }
        GpuLinearWeight::MxuQ4(_) => unreachable!("handled above"),
    }
}

/// Borrow a `Q4G64` [`GpuLinearWeight`] as `(out_features, in_features, packed, scales, biases)`.
pub(crate) fn as_q4g64_slices(
    weight: &GpuLinearWeight,
) -> Option<(usize, usize, &Buffer, &Buffer, &Buffer)> {
    match weight {
        GpuLinearWeight::AffineG64(aff)
            if aff.bits == QuantBits::Q4
                && aff.out_features > 0
                && aff.in_features.is_multiple_of(64) =>
        {
            Some((
                aff.out_features,
                aff.in_features,
                &aff.weight,
                &aff.scales,
                &aff.biases,
            ))
        }
        _ => None,
    }
}

/// Encode load-time GPU repacking of one or more `Q4G64` slices sharing `in_features`
/// into a single [`MxuQ4Weight`]. All non-final slices must have `out_features % 32 == 0`.
pub(crate) fn encode_repack_q4_slices_to_mxu(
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
    let dst_packed = device.buffer_private(packed_bytes)?;
    let dst_meta = device.buffer_private(meta_bytes)?;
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

/// Repack a single `Q4G64` [`GpuLinearWeight`] in place into `GpuLinearWeight::MxuQ4`,
/// pushing the retired `AffineG64` buffers into `retired` until `encoder.finish()` completes.
pub(crate) fn repack_linear_to_mxu_in_place(
    device: &Device,
    encoder: &Encoder<'_>,
    weight: &mut GpuLinearWeight,
    retired: &mut Vec<GpuLinearWeight>,
) -> Result<(), GpuError> {
    if let Some((out_f, in_f, wp, ws, wb)) = as_q4g64_slices(weight) {
        let mxu = encode_repack_q4_slices_to_mxu(device, encoder, in_f, &[(out_f, wp, ws, wb)])?;
        let old = std::mem::replace(weight, GpuLinearWeight::MxuQ4(mxu));
        retired.push(old);
    }
    Ok(())
}

/// Borrow a `Q8G64` [`GpuLinearWeight`] and output buffer as a [`Q8Projection`]
/// `(in_features, leg)` without duplicating any weight memory.
pub(crate) fn as_q8_projection<'a>(
    weight: &'a GpuLinearWeight,
    out: &'a Buffer,
) -> Option<(usize, Q8Projection<'a>)> {
    match weight {
        GpuLinearWeight::AffineG64(aff) if aff.bits == QuantBits::Q8 => Some((
            aff.in_features,
            Q8Projection {
                out_features: aff.out_features,
                packed: &aff.weight,
                scales: &aff.scales,
                biases: &aff.biases,
                out,
            },
        )),
        _ => None,
    }
}

/// Encode two sibling [`GpuLinearWeight`] projections sharing `input`, fusing
/// into a single `q8_matmul_{row,skinny}_pair` dispatch when `rows <= 8` and
/// both weights are `Q8G64` with identical `in_features`.
#[allow(clippy::too_many_arguments)]
pub fn encode_gpu_linear_pair(
    encoder: &Encoder<'_>,
    rows: usize,
    input: &Buffer,
    weight0: &GpuLinearWeight,
    out0: &Buffer,
    weight1: &GpuLinearWeight,
    out1: &Buffer,
    activation_scratch: Option<&Buffer>,
    row_sums_scratch: Option<&Buffer>,
) -> Result<(), GpuError> {
    if rows <= 8 && encoder.supports_q8_multi_proj() {
        if let (Some((in0, leg0)), Some((in1, leg1))) = (
            as_q8_projection(weight0, out0),
            as_q8_projection(weight1, out1),
        ) {
            if in0 == in1 {
                return encode_q8_matmul_pair(encoder, rows, in0, input, [leg0, leg1]);
            }
        }
    }
    encode_gpu_linear(
        encoder,
        rows,
        weight0,
        input,
        out0,
        activation_scratch,
        row_sums_scratch,
    )?;
    encode_gpu_linear(
        encoder,
        rows,
        weight1,
        input,
        out1,
        activation_scratch,
        row_sums_scratch,
    )?;
    Ok(())
}

/// Pre-staged FP16 activation matrix produced or consumed by hyper-connection
/// and downstream linear kernels. Keeps permuted MXU `f16_g64` strictly distinct
/// from contiguous row-major raw `half` (`RawF16`) at the Rust type level.
#[derive(Clone, Debug)]
pub enum StagedAct {
    MxuG64(MxuF16G64Act),
    RawF16(RawF16Act),
}

impl StagedAct {
    pub fn into_mxu(self) -> Option<MxuF16G64Act> {
        match self {
            Self::MxuG64(act) => Some(act),
            Self::RawF16(_) => None,
        }
    }

    pub fn into_raw_f16(self) -> Option<RawF16Act> {
        match self {
            Self::RawF16(act) => Some(act),
            Self::MxuG64(_) => None,
        }
    }
}

/// Optional destination buffer(s) for fused FP16 staging inside
/// [`encode_hc_inject_and_rmsnorm`] and [`encode_hc_inject_and_rmsnorm_bf16_rows`].
#[derive(Clone, Copy)]
pub enum HcNormF16Target<'a> {
    /// Write contiguous row-major raw FP16 (`half4`) into `norm_half`.
    RawF16 { norm_half: &'a Buffer },
    /// Write MXU nibble-deinterleaved `(norm_half, norm_scales)` (`f16_g64`).
    MxuG64 {
        norm_half: &'a Buffer,
        norm_scales: &'a Buffer,
    },
}

/// GPU projection layout for one hyper-connection block.
#[derive(Debug)]
pub enum HcGpuLayout {
    Separate {
        down: GpuLinearWeight,
        inject: GpuLinearWeight,
    },
    Folded {
        down_and_inject: GpuLinearWeight,
    },
    MixOnly {
        down: GpuLinearWeight,
    },
}

/// Uploaded Metal GPU weights for one hyper-connection module.
pub struct HcGpuWeights {
    pub hc_count: usize,
    pub hidden_size: usize,
    pub hc_lowrank: usize,
    pub rms_norm_eps: f32,
    /// Pre-shifted one-centered FP32 norm weights (`1.0 + hc_norm.weight`).
    pub hc_norm_one_centered: Buffer,
    pub input_mix_up: GpuLinearWeight,
    /// Optional Apple10 MXU-repacked `input_mix_up` for multi-row (`tokens > 1`) batches.
    pub input_mix_up_mxu: Option<MxuQ4Weight>,
    /// Optional Apple10 MXU-repacked `down_and_inject` / `down` for multi-row (`tokens > 1`) batches.
    pub down_and_inject_mxu: Option<MxuQ4Weight>,
    pub layout: HcGpuLayout,
}

impl fmt::Debug for HcGpuWeights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HcGpuWeights")
            .field("hc_count", &self.hc_count)
            .field("hidden_size", &self.hidden_size)
            .field("hc_lowrank", &self.hc_lowrank)
            .field("layout", &self.layout)
            .finish()
    }
}

impl HcGpuWeights {
    /// Upload an [`HcLayerSpec`] from checkpoint weights onto `device`.
    #[allow(clippy::too_many_arguments)]
    pub fn upload(
        device: &Device,
        weights: &Qwen4Weights,
        ctx: &Qwen4UploadContext<'_>,
        spec: &HcLayerSpec,
        hc_count: usize,
        hidden_size: usize,
        hc_lowrank: usize,
        rms_norm_eps: f32,
    ) -> Result<Self, HcError> {
        let raw_norm = weights.read_tensor_f32(&spec.hc_norm)?;
        let expected_norm = hc_count * hidden_size;
        if raw_norm.len() != expected_norm {
            return Err(HcError::InvalidShape {
                context: "HcGpuWeights::upload.hc_norm",
                detail: format!("expected {expected_norm} elements, got {}", raw_norm.len()),
            });
        }
        let one_centered = if weights.norm_weight_centering().needs_load_shift() {
            one_centered_norm_weights(&raw_norm)
        } else {
            raw_norm
        };
        let hc_norm_one_centered = buffer_from_f32(device, &one_centered)?;
        let input_mix_up = ctx.upload_linear(&spec.input_mix_up)?;
        let layout = match &spec.down_and_inject {
            HcProjectionLayout::Separate { down, inject } => HcGpuLayout::Separate {
                down: ctx.upload_linear(down)?,
                inject: ctx.upload_linear(inject)?,
            },
            HcProjectionLayout::Folded { down_and_inject } => HcGpuLayout::Folded {
                down_and_inject: ctx.upload_linear(down_and_inject)?,
            },
            HcProjectionLayout::MixOnly { down } => HcGpuLayout::MixOnly {
                down: ctx.upload_linear(down)?,
            },
        };
        Ok(Self {
            hc_count,
            hidden_size,
            hc_lowrank,
            rms_norm_eps,
            hc_norm_one_centered,
            input_mix_up,
            input_mix_up_mxu: None,
            down_and_inject_mxu: None,
            layout,
        })
    }

    /// Repack `Q4G64` hyper-connection projections in place into Apple10 `MxuQ4Weight`
    /// (`512 B` `uint4` coalesced layout for both `M = 1` 2D Split-K decode and `M > 1`
    /// TensorOps batches), retiring the original `AffineG64` buffers to eliminate duplicate
    /// GPU weight residency (`-192 MiB` on `Qwen4-35B-A3B`).
    pub(crate) fn repack_to_mxu(
        &mut self,
        device: &Device,
        encoder: &Encoder<'_>,
        retired: &mut Vec<GpuLinearWeight>,
    ) -> Result<(), GpuError> {
        repack_linear_to_mxu_in_place(device, encoder, &mut self.input_mix_up, retired)?;
        let folded_mxu = match &self.layout {
            HcGpuLayout::Separate { down, inject } => {
                if let (Some((do_f, di_f, dp, ds, db)), Some((io_f, ii_f, ip, is_b, ib))) =
                    (as_q4g64_slices(down), as_q4g64_slices(inject))
                {
                    if di_f == ii_f && do_f.is_multiple_of(MXU_OUT_BLOCK) {
                        Some(encode_repack_q4_slices_to_mxu(
                            device,
                            encoder,
                            di_f,
                            &[(do_f, dp, ds, db), (io_f, ip, is_b, ib)],
                        )?)
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(mxu) = folded_mxu {
            let old_layout = std::mem::replace(
                &mut self.layout,
                HcGpuLayout::Folded {
                    down_and_inject: GpuLinearWeight::MxuQ4(mxu),
                },
            );
            if let HcGpuLayout::Separate { down, inject } = old_layout {
                retired.push(down);
                retired.push(inject);
            }
            return Ok(());
        }
        match &mut self.layout {
            HcGpuLayout::Separate { down, inject } => {
                repack_linear_to_mxu_in_place(device, encoder, down, retired)?;
                repack_linear_to_mxu_in_place(device, encoder, inject, retired)?;
            }
            HcGpuLayout::Folded { down_and_inject } => {
                repack_linear_to_mxu_in_place(device, encoder, down_and_inject, retired)?;
            }
            HcGpuLayout::MixOnly { down } => {
                repack_linear_to_mxu_in_place(device, encoder, down, retired)?;
            }
        }
        Ok(())
    }

    pub(crate) fn as_up_mxu(&self) -> Option<&MxuQ4Weight> {
        match &self.input_mix_up {
            GpuLinearWeight::MxuQ4(mxu) => Some(mxu),
            _ => self.input_mix_up_mxu.as_ref(),
        }
    }

    pub(crate) fn as_down_mxu(&self) -> Option<&MxuQ4Weight> {
        if let Some(ref mxu) = self.down_and_inject_mxu {
            return Some(mxu);
        }
        match &self.layout {
            HcGpuLayout::Folded {
                down_and_inject: GpuLinearWeight::MxuQ4(mxu),
            }
            | HcGpuLayout::MixOnly {
                down: GpuLinearWeight::MxuQ4(mxu),
            } => Some(mxu),
            _ => None,
        }
    }

    /// Flattened multi-stream width (`hc_count * hidden_size`).
    pub const fn hc_hidden_size(&self) -> usize {
        self.hc_count * self.hidden_size
    }
}

/// Reusable scratch buffers for [`encode_hc_mix`].
pub struct HcGpuScratch {
    pub normed: Buffer,
    pub down_raw: Buffer,
    pub down_act: Buffer,
    pub up_raw: Buffer,
    pub inject_raw: Buffer,
    pub linear_activation: Buffer,
    pub linear_row_sums: Buffer,
}

impl fmt::Debug for HcGpuScratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HcGpuScratch")
            .field("normed_bytes", &self.normed.len())
            .field("down_raw_bytes", &self.down_raw.len())
            .finish()
    }
}

impl HcGpuScratch {
    /// Allocate scratch buffers sized for up to `max_tokens`.
    pub fn new(
        device: &Device,
        max_tokens: usize,
        hc_count: usize,
        hidden_size: usize,
        hc_lowrank: usize,
    ) -> Result<Self, GpuError> {
        let hc_hidden = hc_count * hidden_size;
        let max_k = hc_hidden.max(hc_lowrank);
        let padded_rows = max_tokens.next_multiple_of(64);
        let padded_k = max_k.next_multiple_of(64);
        let groups = max_k.div_ceil(64).max(1);
        let row_sums_bytes = (max_tokens * groups * size_of::<f32>())
            .max(w4a8_scales_bytes(max_tokens, padded_k))
            .max(64);

        let down_raw_bytes = (max_tokens * (hc_lowrank + hc_count) * size_of::<f32>())
            .max(hc_mxu_r1_part_bytes(hc_lowrank, hc_count))
            .max(8 * max_tokens.min(16) * (hc_lowrank + hc_count) * size_of::<f32>());

        Ok(Self {
            normed: device.buffer(max_tokens * hc_hidden * size_of::<f32>())?,
            down_raw: device.buffer(down_raw_bytes)?,
            down_act: device.buffer(max_tokens * hc_lowrank * size_of::<f32>())?,
            up_raw: device.buffer(max_tokens * hc_hidden * size_of::<f32>())?,
            inject_raw: device.buffer(max_tokens * hc_count * size_of::<f32>())?,
            linear_activation: device.buffer(padded_rows * padded_k * size_of::<u16>())?,
            linear_row_sums: device.buffer(row_sums_bytes)?,
        })
    }
}

/// Encode hyper-connection stream mixing (`mixed_out`) and optional injection
/// weights (`inject_w_out`) for `Separate`, `Folded`, or `MixOnly` layouts.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_mix(
    encoder: &Encoder<'_>,
    weights: &HcGpuWeights,
    tokens: usize,
    hyper_in: &Buffer,
    mixed_out: &Buffer,
    inject_w_out: Option<&Buffer>,
    scratch: &HcGpuScratch,
) -> Result<(), HcError> {
    let _ = encode_hc_mix_with_options(
        encoder,
        weights,
        tokens,
        hyper_in,
        mixed_out,
        inject_w_out,
        scratch,
        false,
        None,
        None,
        None,
    )?;
    Ok(())
}

/// Extended [`encode_hc_mix`] supporting pre-computed `scratch.normed`
/// (`normed_ready = true`), pre-staged typed FP16 activations (`norm_f16`),
/// optional W4A8 scratch buffers, and optional fused `(mixed_half, mixed_scales)` output
/// (returning the typed [`StagedAct`] populated into `mixed_f16_out`).
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_mix_with_options(
    encoder: &Encoder<'_>,
    weights: &HcGpuWeights,
    tokens: usize,
    hyper_in: &Buffer,
    mixed_out: &Buffer,
    inject_w_out: Option<&Buffer>,
    scratch: &HcGpuScratch,
    normed_ready: bool,
    norm_f16: Option<StagedAct>,
    w4a8_scratch: Option<(&Buffer, &Buffer)>,
    mixed_f16_out: Option<(&Buffer, &Buffer)>,
) -> Result<Option<StagedAct>, HcError> {
    if !normed_ready {
        let norm_shape = GroupedRmsNormShape::new(
            tokens,
            weights.hc_count,
            weights.hidden_size,
            weights.rms_norm_eps,
        )?;
        encode_grouped_rmsnorm(
            encoder,
            norm_shape,
            hyper_in,
            &weights.hc_norm_one_centered,
            &scratch.normed,
        )?;
    }

    let inv_scale = 1.0f32 / (weights.hc_count as f32);
    let hc_hidden = weights.hc_hidden_size();
    let act_scratch = Some(&scratch.linear_activation);
    let rs_scratch = Some(&scratch.linear_row_sums);

    // Fast Path 0: Single-token (`tokens == 1`) Apple10 MXU 2D Split-K `uint4` coalesced
    // `hc_down_inject_q4_mxu_part_g64_r1_f32` + `hc_up_gated_mix_q4_mxu_g64_r1_f32`.
    if tokens == 1
        && weights.hc_count <= 4
        && weights.hidden_size.is_multiple_of(32)
        && weights.hc_lowrank.is_multiple_of(64)
        && weights.hc_lowrank <= 512
        && hc_hidden.is_multiple_of(64)
        && scratch.normed.gpu_address().is_multiple_of(16)
        && encoder
            .device()
            .max_threads_per_threadgroup(HC_DOWN_INJECT_Q4_MXU_PART_G64_R1_KERNEL)
            .is_some()
        && encoder
            .device()
            .max_threads_per_threadgroup(HC_UP_GATED_MIX_Q4_MXU_G64_R1_KERNEL)
            .is_some()
    {
        if let (Some(down_mxu), Some(up_mxu)) = (weights.as_down_mxu(), weights.as_up_mxu()) {
            let (inj_rows, inj_dst) = match &weights.layout {
                HcGpuLayout::Folded { .. } | HcGpuLayout::Separate { .. } => {
                    let dst = inject_w_out.ok_or_else(|| HcError::InvalidShape {
                        context: "encode_hc_mix",
                        detail: "HC layout requires inject_w_out buffer".to_owned(),
                    })?;
                    (weights.hc_count, Some(dst))
                }
                HcGpuLayout::MixOnly { .. } => {
                    if inject_w_out.is_some() {
                        return Err(HcError::InvalidShape {
                            context: "encode_hc_mix",
                            detail: "MixOnly HC layout must not receive inject_w_out".to_owned(),
                        });
                    }
                    (0usize, None)
                }
            };
            encode_hc_mxu_g64_r1(
                encoder,
                weights.hc_count,
                weights.hidden_size,
                weights.hc_lowrank,
                inj_rows,
                inv_scale,
                &scratch.normed,
                down_mxu,
                up_mxu,
                &scratch.down_raw,
                mixed_out,
                inj_dst,
            )?;
            return Ok(None);
        }
    }

    // Fast Path 1: Single-token (`tokens == 1`) 65-TG coalesced `hc_down_inject_q4_g64_r1_f32`
    // + `hc_up_gated_mix_q4_g64_r1_f32` (non-MXU AffineG64 Q4G64 fallback).
    if tokens == 1
        && hc_hidden.is_multiple_of(64)
        && scratch.normed.gpu_address().is_multiple_of(16)
        && encoder
            .device()
            .max_threads_per_threadgroup(HC_DOWN_INJECT_Q4_G64_R1_KERNEL)
            .is_some()
    {
        let did_fused_down = match &weights.layout {
            HcGpuLayout::Folded { down_and_inject } => {
                if let Some((_, _, wp, ws, wb)) = as_q4g64_slices(down_and_inject) {
                    let inject_dst = inject_w_out.ok_or_else(|| HcError::InvalidShape {
                        context: "encode_hc_mix",
                        detail: "Folded HC layout requires inject_w_out buffer".to_owned(),
                    })?;
                    encode_hc_down_inject_q4_g64_r1(
                        encoder,
                        weights.hc_lowrank,
                        weights.hc_count,
                        hc_hidden,
                        inv_scale,
                        &scratch.normed,
                        wp,
                        ws,
                        wb,
                        &scratch.down_act,
                        Some(inject_dst),
                    )?;
                    true
                } else {
                    false
                }
            }
            HcGpuLayout::MixOnly { down } => {
                if inject_w_out.is_some() {
                    return Err(HcError::InvalidShape {
                        context: "encode_hc_mix",
                        detail: "MixOnly HC layout must not receive inject_w_out".to_owned(),
                    });
                }
                if let Some((_, _, wp, ws, wb)) = as_q4g64_slices(down) {
                    encode_hc_down_inject_q4_g64_r1(
                        encoder,
                        weights.hc_lowrank,
                        0,
                        hc_hidden,
                        inv_scale,
                        &scratch.normed,
                        wp,
                        ws,
                        wb,
                        &scratch.down_act,
                        None,
                    )?;
                    true
                } else {
                    false
                }
            }
            HcGpuLayout::Separate { .. } => false,
        };
        if did_fused_down {
            if weights.hc_count <= 8
                && weights.hc_lowrank.is_multiple_of(64)
                && scratch.down_act.gpu_address().is_multiple_of(16)
                && encoder
                    .device()
                    .max_threads_per_threadgroup(HC_UP_GATED_MIX_Q4_G64_R1_KERNEL)
                    .is_some()
            {
                if let Some((_, _, wp, ws, wb)) = as_q4g64_slices(&weights.input_mix_up) {
                    let fused_shape = HcUpGatedMixQ4Shape::new(
                        weights.hc_count,
                        weights.hidden_size,
                        weights.hc_lowrank,
                    )?;
                    encode_hc_up_gated_mix_q4_g64_r1(
                        encoder,
                        fused_shape,
                        &scratch.down_act,
                        &scratch.normed,
                        wp,
                        ws,
                        wb,
                        mixed_out,
                    )?;
                    return Ok(None);
                }
            }
            encode_gpu_linear_ext(
                encoder,
                1,
                &weights.input_mix_up,
                &scratch.down_act,
                &scratch.up_raw,
                act_scratch,
                rs_scratch,
                None,
            )?;
            let mix_shape = HcGatedMixShape::new(1, weights.hc_count, weights.hidden_size)?;
            encode_hc_gated_mix(
                encoder,
                mix_shape,
                &scratch.normed,
                &scratch.up_raw,
                mixed_out,
            )?;
            return Ok(None);
        }
    }

    // Fast Path 2: Multi-row (`tokens > 1`) Apple10 `W4A16_MXU` pipeline with zero
    // intermediate `f32_to_f16_g64` launches (`down_mxu -> split_to_f16_g64 -> up_mxu -> mix_to_f16_g64`).
    let use_w4a8_here = tokens > 16 && w4a8_scratch.is_some();
    if tokens > 1
        && !use_w4a8_here
        && hc_hidden.is_multiple_of(64)
        && weights.hc_lowrank.is_multiple_of(64)
        && weights.hc_count <= 16
        && encoder
            .device()
            .max_threads_per_threadgroup(HC_SPLIT_SILU_INJECT_TO_F16_G64_KERNEL)
            .is_some()
    {
        if let (Some(down_mxu), Some(up_mxu)) = (weights.as_down_mxu(), weights.as_up_mxu()) {
            let (inj_streams, stride, inj_dst) = match &weights.layout {
                HcGpuLayout::Folded { .. } | HcGpuLayout::Separate { .. } => {
                    let dst = inject_w_out.ok_or_else(|| HcError::InvalidShape {
                        context: "encode_hc_mix",
                        detail: "HC layout requires inject_w_out buffer".to_owned(),
                    })?;
                    (
                        weights.hc_count,
                        weights.hc_lowrank + weights.hc_count,
                        Some(dst),
                    )
                }
                HcGpuLayout::MixOnly { .. } => {
                    if inject_w_out.is_some() {
                        return Err(HcError::InvalidShape {
                            context: "encode_hc_mix",
                            detail: "MixOnly HC layout must not receive inject_w_out".to_owned(),
                        });
                    }
                    (0usize, weights.hc_lowrank, None)
                }
            };
            let norm_mxu = match norm_f16 {
                Some(StagedAct::MxuG64(act))
                    if normed_ready && act.rows() == tokens && act.cols() == hc_hidden =>
                {
                    act
                }
                _ => encode_f32_to_f16_g64_into(
                    encoder,
                    tokens,
                    hc_hidden,
                    &scratch.normed,
                    &scratch.linear_activation,
                    &scratch.linear_row_sums,
                )?,
            };
            let use_m16_sk8_part = tokens <= 16
                && hc_hidden >= 2048
                && down_mxu.out_features.div_ceil(32) <= 16
                && !down_mxu.zero_point
                && scratch.down_raw.len() >= 8 * tokens * stride * size_of::<f32>()
                && encoder
                    .device()
                    .max_threads_per_threadgroup(Q4_MATMUL_W4A16_MXU_M16_SK8_PART_KERNEL)
                    .is_some();
            let down_mxu_act = if use_m16_sk8_part {
                encode_q4_matmul_w4a16_mxu_m16_sk8_part(
                    encoder,
                    tokens,
                    hc_hidden,
                    norm_mxu.half(),
                    norm_mxu.scales(),
                    down_mxu,
                    &scratch.down_raw,
                    stride,
                )?;
                encode_hc_split_silu_inject_to_f16_g64_splitk_into(
                    encoder,
                    tokens,
                    weights.hc_lowrank,
                    inj_streams,
                    stride,
                    8,
                    inv_scale,
                    &scratch.down_raw,
                    &scratch.linear_activation,
                    &scratch.linear_row_sums,
                    inj_dst,
                )?
            } else {
                encode_q4_matmul_w4a16_mxu(
                    encoder,
                    tokens,
                    hc_hidden,
                    norm_mxu.half(),
                    norm_mxu.scales(),
                    down_mxu,
                    &scratch.down_raw,
                    0,
                    None,
                    MxuEpilogue::F32,
                )?;
                encode_hc_split_silu_inject_to_f16_g64_into(
                    encoder,
                    tokens,
                    weights.hc_lowrank,
                    inj_streams,
                    stride,
                    inv_scale,
                    &scratch.down_raw,
                    &scratch.linear_activation,
                    &scratch.linear_row_sums,
                    inj_dst,
                )?
            };
            if tokens <= 64
                && weights.hc_count == 4
                && weights.hidden_size.is_multiple_of(64)
                && !up_mxu.zero_point
                && encoder
                    .device()
                    .max_threads_per_threadgroup(HC_UP_GATED_MIX_W4A16_MXU_M16_KERNEL)
                    .is_some()
            {
                let mixed_act = mixed_f16_out
                    .map(|(mh, ms)| {
                        MxuF16G64Act::new(mh.clone(), ms.clone(), tokens, weights.hidden_size)
                    })
                    .transpose()?;
                encode_hc_up_gated_mix_w4a16_mxu_m16(
                    encoder,
                    tokens,
                    weights.hidden_size,
                    weights.hc_lowrank,
                    weights.hc_count,
                    down_mxu_act.half(),
                    down_mxu_act.scales(),
                    up_mxu,
                    &scratch.normed,
                    mixed_out,
                    mixed_f16_out,
                )?;
                return Ok(mixed_act.map(StagedAct::MxuG64));
            }
            encode_q4_matmul_w4a16_mxu(
                encoder,
                tokens,
                weights.hc_lowrank,
                down_mxu_act.half(),
                down_mxu_act.scales(),
                up_mxu,
                &scratch.up_raw,
                0,
                None,
                MxuEpilogue::F32,
            )?;
            let mix_shape = HcGatedMixShape::new(tokens, weights.hc_count, weights.hidden_size)?;
            if let Some((mh, ms)) = mixed_f16_out {
                if weights.hidden_size.is_multiple_of(64)
                    && encoder
                        .device()
                        .max_threads_per_threadgroup(HC_GATED_MIX_TO_F16_G64_KERNEL)
                        .is_some()
                {
                    let mixed_act = encode_hc_gated_mix_to_f16_g64_into(
                        encoder,
                        mix_shape,
                        &scratch.normed,
                        &scratch.up_raw,
                        mixed_out,
                        mh,
                        ms,
                    )?;
                    return Ok(Some(StagedAct::MxuG64(mixed_act)));
                }
            }
            encode_hc_gated_mix(
                encoder,
                mix_shape,
                &scratch.normed,
                &scratch.up_raw,
                mixed_out,
            )?;
            return Ok(None);
        }
    }

    // Fast Path 2b: Multi-token (`tokens in 2..=16`) Apple10 `Q8G64` 2D Split-K down +
    // fused 4-stream `hc_up_gated_mix_q8_g64_m16` -> FP32 `mixed_out` + contiguous raw FP16.
    if (2..=16).contains(&tokens)
        && weights.hc_count == 4
        && weights.hidden_size.is_multiple_of(64)
        && weights.hc_lowrank.is_multiple_of(64)
        && hc_hidden >= 2048
        && encoder
            .device()
            .max_threads_per_threadgroup(Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL)
            .is_some()
        && encoder
            .device()
            .max_threads_per_threadgroup(HC_SPLIT_SILU_INJECT_TO_F16_KERNEL)
            .is_some()
        && encoder
            .device()
            .max_threads_per_threadgroup(HC_UP_GATED_MIX_Q8_G64_M16_KERNEL)
            .is_some()
    {
        if let GpuLinearWeight::AffineG64(up_q8) = &weights.input_mix_up {
            if up_q8.bits == QuantBits::Q8 {
                let down_q8_spec = match &weights.layout {
                    HcGpuLayout::Folded {
                        down_and_inject: GpuLinearWeight::AffineG64(down_q8),
                    } if down_q8.bits == QuantBits::Q8 => {
                        let dst = inject_w_out.ok_or_else(|| HcError::InvalidShape {
                            context: "encode_hc_mix",
                            detail: "Folded HC layout requires inject_w_out buffer".to_owned(),
                        })?;
                        Some((
                            down_q8,
                            weights.hc_count,
                            weights.hc_lowrank + weights.hc_count,
                            Some(dst),
                        ))
                    }
                    HcGpuLayout::MixOnly {
                        down: GpuLinearWeight::AffineG64(down_q8),
                    } if down_q8.bits == QuantBits::Q8 => {
                        if inject_w_out.is_some() {
                            return Err(HcError::InvalidShape {
                                context: "encode_hc_mix",
                                detail: "MixOnly HC layout must not receive inject_w_out"
                                    .to_owned(),
                            });
                        }
                        Some((down_q8, 0usize, weights.hc_lowrank, None))
                    }
                    _ => None,
                };
                if let Some((down_q8, inj_streams, stride, inj_dst)) = down_q8_spec {
                    if scratch.down_raw.len() >= 8 * tokens * stride * size_of::<f32>() {
                        let norm_raw = match norm_f16 {
                            Some(StagedAct::RawF16(act))
                                if normed_ready
                                    && act.rows() == tokens
                                    && act.cols() == hc_hidden =>
                            {
                                act
                            }
                            _ => encode_f32_to_f16_into(
                                encoder,
                                &scratch.normed,
                                &scratch.linear_activation,
                                tokens,
                                hc_hidden,
                            )?,
                        };
                        encode_q8_matmul_sg_tensor_m16_sk8_part_typed(
                            encoder,
                            down_q8.out_features,
                            stride,
                            &norm_raw,
                            &down_q8.weight,
                            &down_q8.scales,
                            &down_q8.biases,
                            &scratch.down_raw,
                        )?;
                        let down_raw = encode_hc_split_silu_inject_to_f16_splitk_into(
                            encoder,
                            tokens,
                            weights.hc_lowrank,
                            inj_streams,
                            stride,
                            8,
                            inv_scale,
                            &scratch.down_raw,
                            &scratch.linear_activation,
                            inj_dst,
                        )?;
                        let mixed_half = mixed_f16_out.map(|(mh, _)| mh);
                        let mixed_act = encode_hc_up_gated_mix_q8_g64_m16_typed(
                            encoder,
                            weights.hidden_size,
                            inv_scale,
                            &down_raw,
                            &up_q8.weight,
                            &up_q8.scales,
                            &up_q8.biases,
                            &scratch.normed,
                            mixed_out,
                            mixed_half,
                        )?;
                        return Ok(mixed_act.map(StagedAct::RawF16));
                    }
                }
            }
        }
    }

    // Fast Path 2c (Prefill `tokens > 16`, `Q8G64` HC): run `down_q8` via `q8_matmul_tensor`,
    // fuse `split + SiLU + inject -> raw FP16` (`k_splits = 1`), then fuse `up_q8 + sigmoid gated
    // mix` (`hc_up_gated_mix_q8_g64_m16`), eliminating `[tokens, 4*hidden]` FP32 `up_gate` DRAM
    // round-trips and standalone `hc_gated_mix_vec4_f32` (`~23 ms` per 1.7K prefill chunk).
    if tokens > 16
        && weights.hc_count == 4
        && weights.hidden_size.is_multiple_of(64)
        && weights.hc_lowrank.is_multiple_of(64)
        && encoder
            .device()
            .max_threads_per_threadgroup(HC_SPLIT_SILU_INJECT_TO_F16_KERNEL)
            .is_some()
        && encoder
            .device()
            .max_threads_per_threadgroup(HC_UP_GATED_MIX_Q8_G64_M16_KERNEL)
            .is_some()
    {
        if let GpuLinearWeight::AffineG64(up_q8) = &weights.input_mix_up {
            if up_q8.bits == QuantBits::Q8
                && scratch.linear_activation.len() >= tokens * weights.hc_lowrank * size_of::<u16>()
            {
                let down_q8_spec = match &weights.layout {
                    HcGpuLayout::Folded {
                        down_and_inject: GpuLinearWeight::AffineG64(down_q8),
                    } if down_q8.bits == QuantBits::Q8 => {
                        let dst = inject_w_out.ok_or_else(|| HcError::InvalidShape {
                            context: "encode_hc_mix",
                            detail: "Folded HC layout requires inject_w_out buffer".to_owned(),
                        })?;
                        Some((
                            down_q8,
                            weights.hc_count,
                            weights.hc_lowrank + weights.hc_count,
                            Some(dst),
                        ))
                    }
                    HcGpuLayout::MixOnly {
                        down: GpuLinearWeight::AffineG64(down_q8),
                    } if down_q8.bits == QuantBits::Q8 => {
                        if inject_w_out.is_some() {
                            return Err(HcError::InvalidShape {
                                context: "encode_hc_mix",
                                detail: "MixOnly HC layout must not receive inject_w_out"
                                    .to_owned(),
                            });
                        }
                        Some((down_q8, 0usize, weights.hc_lowrank, None))
                    }
                    _ => None,
                };
                if let Some((down_q8, inj_streams, stride, inj_dst)) = down_q8_spec {
                    let tile_aligned_raw_f16 = tokens == q4_tensor_padded_rows(tokens);
                    if let Some(StagedAct::RawF16(norm_raw)) = norm_f16.filter(|act| {
                        normed_ready
                            && matches!(
                                act,
                                StagedAct::RawF16(r)
                                    if r.rows() == tokens
                                        && r.cols() == hc_hidden
                                        && r.zero_padded_rows() >= q4_tensor_padded_rows(tokens)
                            )
                    }) {
                        let lscratch = LinearScratch::new()
                            .with_activation(Some(&scratch.linear_activation))
                            .with_skinny_row_sums(rs_scratch);
                        let params = LinearParams::f32_out(
                            tokens,
                            down_q8.out_features,
                            down_q8.in_features,
                        );
                        let _ = encode_linear_typed(
                            encoder,
                            params,
                            LinearInput::RawF16(norm_raw),
                            LinearWeight::Q8G64 {
                                packed: &down_q8.weight,
                                scales: &down_q8.scales,
                                biases: &down_q8.biases,
                            },
                            &scratch.down_raw,
                            lscratch,
                        )?;
                    } else {
                        let down_w = match &weights.layout {
                            HcGpuLayout::Folded { down_and_inject } => down_and_inject,
                            HcGpuLayout::MixOnly { down } => down,
                            _ => unreachable!(),
                        };
                        encode_gpu_linear_ext(
                            encoder,
                            tokens,
                            down_w,
                            &scratch.normed,
                            &scratch.down_raw,
                            act_scratch,
                            rs_scratch,
                            w4a8_scratch,
                        )?;
                    }
                    let down_raw = encode_hc_split_silu_inject_to_f16_splitk_into(
                        encoder,
                        tokens,
                        weights.hc_lowrank,
                        inj_streams,
                        stride,
                        1,
                        inv_scale,
                        &scratch.down_raw,
                        &scratch.linear_activation,
                        inj_dst,
                    )?;
                    let mixed_half = if tile_aligned_raw_f16 {
                        mixed_f16_out.map(|(mh, _)| mh).filter(|mh| {
                            mh.len() >= tokens * weights.hidden_size * size_of::<u16>()
                        })
                    } else {
                        None
                    };
                    let mixed_act = encode_hc_up_gated_mix_q8_g64_m16_typed(
                        encoder,
                        weights.hidden_size,
                        inv_scale,
                        &down_raw,
                        &up_q8.weight,
                        &up_q8.scales,
                        &up_q8.biases,
                        &scratch.normed,
                        mixed_out,
                        mixed_half,
                    )?;
                    return Ok(mixed_act.map(StagedAct::RawF16));
                }
            }
        }
    }

    // SLOW PATH (unfused general HC fallback): materializes `[tokens, 4*hidden]` FP32 `up_gate`
    // in DRAM and runs separate `down` + `split_silu_inject` + `up` + `hc_gated_mix` dispatches
    // without emitting fused raw-FP16 output for downstream linear consumers. Only intended for
    // `Separate` / `BF16` / `Q5` / `Q6` HC weights or non-Apple10 hardware; Apple10 `MxuQ4` must
    // hit Fast Path 2 (`hc_up_gated_mix_w4a16_mxu_m16`) and Apple10 `Q8G64` must hit Fast Path 2b
    // (`tokens in 2..=16`) or Fast Path 2c (`tokens > 16`).
    match &weights.layout {
        HcGpuLayout::Separate { down, inject } => {
            let inject_dst = inject_w_out.ok_or_else(|| HcError::InvalidShape {
                context: "encode_hc_mix",
                detail: "Separate HC layout requires inject_w_out buffer".to_owned(),
            })?;
            if tokens > 1 {
                if let Some(ref down_mxu) = weights.down_and_inject_mxu {
                    encode_mxu_q4_f32(
                        encoder,
                        tokens,
                        down_mxu,
                        &scratch.normed,
                        &scratch.down_raw,
                        act_scratch,
                        rs_scratch,
                        w4a8_scratch,
                    )?;
                    let stride = weights.hc_lowrank + weights.hc_count;
                    let split_shape = HcSplitSiluInjectShape::new(
                        tokens,
                        weights.hc_lowrank,
                        weights.hc_count,
                        stride,
                        inv_scale,
                    )?;
                    encode_hc_split_silu_inject_gate(
                        encoder,
                        split_shape,
                        &scratch.down_raw,
                        &scratch.down_act,
                        inject_dst,
                    )?;
                } else {
                    encode_gpu_linear_pair(
                        encoder,
                        tokens,
                        &scratch.normed,
                        down,
                        &scratch.down_raw,
                        inject,
                        &scratch.inject_raw,
                        act_scratch,
                        rs_scratch,
                    )?;
                    let silu_shape = StridedUnaryScaleShape::new(
                        tokens,
                        weights.hc_lowrank,
                        weights.hc_lowrank,
                        0,
                        inv_scale,
                    )?;
                    encode_hc_silu_scale(
                        encoder,
                        silu_shape,
                        &scratch.down_raw,
                        &scratch.down_act,
                    )?;

                    let inj_shape = StridedUnaryScaleShape::new(
                        tokens,
                        weights.hc_count,
                        weights.hc_count,
                        0,
                        inv_scale,
                    )?;
                    encode_hc_inject_gate(encoder, inj_shape, &scratch.inject_raw, inject_dst)?;
                }
            } else {
                encode_gpu_linear_pair(
                    encoder,
                    tokens,
                    &scratch.normed,
                    down,
                    &scratch.down_raw,
                    inject,
                    &scratch.inject_raw,
                    act_scratch,
                    rs_scratch,
                )?;
                let silu_shape = StridedUnaryScaleShape::new(
                    tokens,
                    weights.hc_lowrank,
                    weights.hc_lowrank,
                    0,
                    inv_scale,
                )?;
                encode_hc_silu_scale(encoder, silu_shape, &scratch.down_raw, &scratch.down_act)?;

                let inj_shape = StridedUnaryScaleShape::new(
                    tokens,
                    weights.hc_count,
                    weights.hc_count,
                    0,
                    inv_scale,
                )?;
                encode_hc_inject_gate(encoder, inj_shape, &scratch.inject_raw, inject_dst)?;
            }
        }
        HcGpuLayout::Folded { down_and_inject } => {
            let inject_dst = inject_w_out.ok_or_else(|| HcError::InvalidShape {
                context: "encode_hc_mix",
                detail: "Folded HC layout requires inject_w_out buffer".to_owned(),
            })?;
            if tokens > 1 {
                if let Some(ref down_mxu) = weights.down_and_inject_mxu {
                    encode_mxu_q4_f32(
                        encoder,
                        tokens,
                        down_mxu,
                        &scratch.normed,
                        &scratch.down_raw,
                        act_scratch,
                        rs_scratch,
                        w4a8_scratch,
                    )?;
                } else {
                    encode_gpu_linear_ext(
                        encoder,
                        tokens,
                        down_and_inject,
                        &scratch.normed,
                        &scratch.down_raw,
                        act_scratch,
                        rs_scratch,
                        w4a8_scratch,
                    )?;
                }
            } else {
                encode_gpu_linear_ext(
                    encoder,
                    tokens,
                    down_and_inject,
                    &scratch.normed,
                    &scratch.down_raw,
                    act_scratch,
                    rs_scratch,
                    w4a8_scratch,
                )?;
            }
            let stride = weights.hc_lowrank + weights.hc_count;
            if encoder
                .device()
                .max_threads_per_threadgroup(metal::nn::HC_SPLIT_SILU_INJECT_GATE_KERNEL)
                .is_some()
            {
                let split_shape = HcSplitSiluInjectShape::new(
                    tokens,
                    weights.hc_lowrank,
                    weights.hc_count,
                    stride,
                    inv_scale,
                )?;
                encode_hc_split_silu_inject_gate(
                    encoder,
                    split_shape,
                    &scratch.down_raw,
                    &scratch.down_act,
                    inject_dst,
                )?;
            } else {
                let silu_shape =
                    StridedUnaryScaleShape::new(tokens, weights.hc_lowrank, stride, 0, inv_scale)?;
                encode_hc_silu_scale(encoder, silu_shape, &scratch.down_raw, &scratch.down_act)?;

                let inj_shape = StridedUnaryScaleShape::new(
                    tokens,
                    weights.hc_count,
                    stride,
                    weights.hc_lowrank,
                    inv_scale,
                )?;
                encode_hc_inject_gate(encoder, inj_shape, &scratch.down_raw, inject_dst)?;
            }
        }
        HcGpuLayout::MixOnly { down } => {
            if inject_w_out.is_some() {
                return Err(HcError::InvalidShape {
                    context: "encode_hc_mix",
                    detail: "MixOnly HC layout must not receive inject_w_out".to_owned(),
                });
            }
            if tokens > 1 {
                if let Some(ref down_mxu) = weights.down_and_inject_mxu {
                    encode_mxu_q4_f32(
                        encoder,
                        tokens,
                        down_mxu,
                        &scratch.normed,
                        &scratch.down_raw,
                        act_scratch,
                        rs_scratch,
                        w4a8_scratch,
                    )?;
                } else {
                    encode_gpu_linear_ext(
                        encoder,
                        tokens,
                        down,
                        &scratch.normed,
                        &scratch.down_raw,
                        act_scratch,
                        rs_scratch,
                        w4a8_scratch,
                    )?;
                }
            } else {
                encode_gpu_linear_ext(
                    encoder,
                    tokens,
                    down,
                    &scratch.normed,
                    &scratch.down_raw,
                    act_scratch,
                    rs_scratch,
                    w4a8_scratch,
                )?;
            }
            let silu_shape = StridedUnaryScaleShape::new(
                tokens,
                weights.hc_lowrank,
                weights.hc_lowrank,
                0,
                inv_scale,
            )?;
            encode_hc_silu_scale(encoder, silu_shape, &scratch.down_raw, &scratch.down_act)?;
        }
    }

    // Single-token (`tokens == 1`) fused Q4G64 `input_mix_up + hc_gated_mix` fast path.
    if tokens == 1
        && weights.hc_count <= 8
        && weights.hc_lowrank.is_multiple_of(64)
        && scratch.down_act.gpu_address().is_multiple_of(16)
        && encoder
            .device()
            .max_threads_per_threadgroup(HC_UP_GATED_MIX_Q4_G64_R1_KERNEL)
            .is_some()
    {
        if let Some((_, _, wp, ws, wb)) = as_q4g64_slices(&weights.input_mix_up) {
            let fused_shape = HcUpGatedMixQ4Shape::new(
                weights.hc_count,
                weights.hidden_size,
                weights.hc_lowrank,
            )?;
            encode_hc_up_gated_mix_q4_g64_r1(
                encoder,
                fused_shape,
                &scratch.down_act,
                &scratch.normed,
                wp,
                ws,
                wb,
                mixed_out,
            )?;
            return Ok(None);
        }
    }

    if tokens > 1 {
        if let Some(up_mxu) = weights.as_up_mxu() {
            encode_mxu_q4_f32(
                encoder,
                tokens,
                up_mxu,
                &scratch.down_act,
                &scratch.up_raw,
                act_scratch,
                rs_scratch,
                w4a8_scratch,
            )?;
            let mix_shape = HcGatedMixShape::new(tokens, weights.hc_count, weights.hidden_size)?;
            encode_hc_gated_mix(
                encoder,
                mix_shape,
                &scratch.normed,
                &scratch.up_raw,
                mixed_out,
            )?;
            return Ok(None);
        }
    }

    encode_gpu_linear_ext(
        encoder,
        tokens,
        &weights.input_mix_up,
        &scratch.down_act,
        &scratch.up_raw,
        act_scratch,
        rs_scratch,
        w4a8_scratch,
    )?;

    let mix_shape = HcGatedMixShape::new(tokens, weights.hc_count, weights.hidden_size)?;
    encode_hc_gated_mix(
        encoder,
        mix_shape,
        &scratch.normed,
        &scratch.up_raw,
        mixed_out,
    )?;
    Ok(None)
}

impl HcGpuWeights {
    /// Preferred pre-staged FP16 activation target for this HC block (`RawF16` for
    /// `Q8G64` TensorOps HC, `MxuG64` for repacked `MxuQ4` HC).
    pub fn preferred_norm_f16_target<'a>(
        &self,
        tokens: usize,
        norm_half: &'a Buffer,
        norm_scales: &'a Buffer,
    ) -> Option<HcNormF16Target<'a>> {
        if tokens <= 1 {
            return None;
        }
        if self.down_and_inject_mxu.is_some() && self.input_mix_up_mxu.is_some() {
            return Some(HcNormF16Target::MxuG64 {
                norm_half,
                norm_scales,
            });
        }
        if (tokens <= 16 || tokens == q4_tensor_padded_rows(tokens))
            && self.hc_count == 4
            && matches!(&self.input_mix_up, GpuLinearWeight::AffineG64(a) if a.bits == QuantBits::Q8)
        {
            return Some(HcNormF16Target::RawF16 { norm_half });
        }
        None
    }
}

/// Encode fused hyper-connection residual injection + next sublayer `grouped_rmsnorm`
/// into `norm_out` (`hyper_out` may alias `hyper_in`), optionally also writing MXU `f16_g64`
/// or contiguous raw FP16 when `norm_f16_target` is `Some`.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_inject_and_rmsnorm(
    encoder: &Encoder<'_>,
    tokens: usize,
    hc_count: usize,
    hidden_size: usize,
    eps: f32,
    hyper_in: &Buffer,
    branch: &Buffer,
    inject_w: &Buffer,
    next_norm_weight: &Buffer,
    hyper_out: &Buffer,
    norm_out: &Buffer,
    norm_f16_target: Option<HcNormF16Target<'_>>,
) -> Result<Option<StagedAct>, HcError> {
    encode_hc_inject_and_rmsnorm_bf16_rows(
        encoder,
        tokens,
        hc_count,
        hidden_size,
        eps,
        0,
        hyper_in,
        branch,
        inject_w,
        next_norm_weight,
        hyper_out,
        norm_out,
        norm_f16_target,
    )
}

/// Like [`encode_hc_inject_and_rmsnorm`], optionally reducing `branch_bf16_rows` (`> 0`,
/// `tokens == 1`) pre-weighted BF16 rows from `branch` directly in registers.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_inject_and_rmsnorm_bf16_rows(
    encoder: &Encoder<'_>,
    tokens: usize,
    hc_count: usize,
    hidden_size: usize,
    eps: f32,
    branch_bf16_rows: usize,
    hyper_in: &Buffer,
    branch: &Buffer,
    inject_w: &Buffer,
    next_norm_weight: &Buffer,
    hyper_out: &Buffer,
    norm_out: &Buffer,
    norm_f16_target: Option<HcNormF16Target<'_>>,
) -> Result<Option<StagedAct>, HcError> {
    let shape = HcInjectRmsNormShape::new(tokens, hc_count, hidden_size, eps)?;
    if branch_bf16_rows == 0 && tokens > 1 && hidden_size.is_multiple_of(64) && hidden_size <= 2048
    {
        match norm_f16_target {
            Some(HcNormF16Target::RawF16 { norm_half })
                if norm_half.len() >= tokens * hc_count * hidden_size * size_of::<u16>()
                    && encoder
                        .device()
                        .max_threads_per_threadgroup(HC_INJECT_SCALE_ADD_RMSNORM_F16_KERNEL)
                        .is_some() =>
            {
                let act = encode_hc_inject_scale_add_rmsnorm_f16_into(
                    encoder,
                    shape,
                    hyper_in,
                    branch,
                    inject_w,
                    next_norm_weight,
                    hyper_out,
                    norm_out,
                    norm_half,
                )?;
                return Ok(Some(StagedAct::RawF16(act)));
            }
            Some(HcNormF16Target::MxuG64 {
                norm_half,
                norm_scales,
            }) if encoder
                .device()
                .max_threads_per_threadgroup(HC_INJECT_SCALE_ADD_RMSNORM_F16_G64_KERNEL)
                .is_some() =>
            {
                let act = encode_hc_inject_scale_add_rmsnorm_f16_g64_into(
                    encoder,
                    shape,
                    hyper_in,
                    branch,
                    inject_w,
                    next_norm_weight,
                    hyper_out,
                    norm_out,
                    norm_half,
                    norm_scales,
                )?;
                return Ok(Some(StagedAct::MxuG64(act)));
            }
            _ => {}
        }
    }
    encode_hc_inject_scale_add_rmsnorm_bf16_rows(
        encoder,
        shape,
        branch_bf16_rows,
        hyper_in,
        branch,
        inject_w,
        next_norm_weight,
        hyper_out,
        norm_out,
    )?;
    Ok(None)
}

/// Encode hyper-connection residual injection onto GPU buffers (`hyper_out` may
/// alias `hyper_in`).
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_inject(
    encoder: &Encoder<'_>,
    tokens: usize,
    hc_count: usize,
    hidden_size: usize,
    hyper_in: &Buffer,
    branch: &Buffer,
    inject_w: &Buffer,
    hyper_out: &Buffer,
) -> Result<(), HcError> {
    encode_hc_inject_bf16_rows(
        encoder,
        tokens,
        hc_count,
        hidden_size,
        0,
        hyper_in,
        branch,
        inject_w,
        hyper_out,
    )
}

/// Like [`encode_hc_inject`], optionally reducing `branch_bf16_rows` (`> 0`, `tokens == 1`)
/// pre-weighted BF16 rows from `branch` directly in registers.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_inject_bf16_rows(
    encoder: &Encoder<'_>,
    tokens: usize,
    hc_count: usize,
    hidden_size: usize,
    branch_bf16_rows: usize,
    hyper_in: &Buffer,
    branch: &Buffer,
    inject_w: &Buffer,
    hyper_out: &Buffer,
) -> Result<(), HcError> {
    let shape = HcGatedMixShape::new(tokens, hc_count, hidden_size)?;
    encode_hc_inject_scale_add_bf16_rows(
        encoder,
        shape,
        branch_bf16_rows,
        hyper_in,
        branch,
        inject_w,
        hyper_out,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let unit = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                unit * scale
            })
            .collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn cpu_separate_vs_folded_exact_equivalence() {
        let tokens = 5;
        let hc_count = 4;
        let hidden_size = 64;
        let hc_lowrank = 16;
        let hc_hidden = hc_count * hidden_size;

        let hyper_in = det_vec(tokens * hc_hidden, 101, 0.5);
        let branch = det_vec(tokens * hidden_size, 102, 0.4);
        let hc_norm = det_vec(hc_hidden, 103, 0.2);
        let input_mix_up = det_vec(hc_hidden * hc_lowrank, 104, 0.15);
        let down = det_vec(hc_lowrank * hc_hidden, 105, 0.1);
        let inject = det_vec(hc_count * hc_hidden, 106, 0.1);

        let mut folded_mat = Vec::with_capacity((hc_lowrank + hc_count) * hc_hidden);
        folded_mat.extend_from_slice(&down);
        folded_mat.extend_from_slice(&inject);

        let separate = HcCpuWeights {
            hc_count,
            hidden_size,
            hc_lowrank,
            rms_norm_eps: 1e-6,
            hc_norm: hc_norm.clone(),
            input_mix_up: input_mix_up.clone(),
            layout: HcCpuLayout::Separate {
                down: down.clone(),
                inject,
            },
        };
        let folded = HcCpuWeights {
            hc_count,
            hidden_size,
            hc_lowrank,
            rms_norm_eps: 1e-6,
            hc_norm: hc_norm.clone(),
            input_mix_up: input_mix_up.clone(),
            layout: HcCpuLayout::Folded {
                down_and_inject: folded_mat,
            },
        };
        let mix_only = HcCpuWeights {
            hc_count,
            hidden_size,
            hc_lowrank,
            rms_norm_eps: 1e-6,
            hc_norm,
            input_mix_up,
            layout: HcCpuLayout::MixOnly { down },
        };

        let out_sep = hc_mix_cpu(&separate, &hyper_in, tokens).unwrap();
        let out_fld = hc_mix_cpu(&folded, &hyper_in, tokens).unwrap();
        let out_mix = hc_mix_cpu(&mix_only, &hyper_in, tokens).unwrap();

        assert_eq!(max_abs_diff(&out_sep.mixed, &out_fld.mixed), 0.0);
        assert_eq!(max_abs_diff(&out_sep.mixed, &out_mix.mixed), 0.0);
        assert!(out_mix.inject_weights.is_none());

        let inj_sep = out_sep.inject_weights.as_ref().unwrap();
        let inj_fld = out_fld.inject_weights.as_ref().unwrap();
        assert_eq!(max_abs_diff(inj_sep, inj_fld), 0.0);

        let hyper_sep =
            hc_inject_cpu(&hyper_in, &branch, inj_sep, tokens, hc_count, hidden_size).unwrap();
        let hyper_fld =
            hc_inject_cpu(&hyper_in, &branch, inj_fld, tokens, hc_count, hidden_size).unwrap();
        assert_eq!(max_abs_diff(&hyper_sep, &hyper_fld), 0.0);
    }

    #[test]
    fn expand_streams_repeats_rows() {
        let hidden = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let expanded = expand_streams_cpu(&hidden, 2, 4, 3).unwrap();
        assert_eq!(expanded.len(), 24);
        assert_eq!(&expanded[0..3], &[1.0, 2.0, 3.0]);
        assert_eq!(&expanded[9..12], &[1.0, 2.0, 3.0]);
        assert_eq!(&expanded[12..15], &[4.0, 5.0, 6.0]);
        assert_eq!(&expanded[21..24], &[4.0, 5.0, 6.0]);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_parity_separate_folded_and_mix_only() {
        use crate::weights::{bf16_to_f32, f32_to_bf16_rne};
        use metal::nn::{required_linear_kernels, HardwareTier, WeightFormat};

        let probe = Device::open(&[]).expect("open metal device");
        let tier = HardwareTier::from_device(&probe);
        let mut kernels = required_hc_kernels();
        for k in required_linear_kernels(&[WeightFormat::Bf16], tier, false) {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        let device = Device::open(&kernels).expect("open device with hc + bf16 linear kernels");

        let tokens = 4;
        let hc_count = 4;
        let hidden_size = 64;
        let hc_lowrank = 64;
        let hc_hidden = hc_count * hidden_size;

        let quant_bf16 = |vals: &[f32]| -> (Vec<f32>, Vec<u8>) {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            let mut rounded = Vec::with_capacity(vals.len());
            for &v in vals {
                let bits = f32_to_bf16_rne(v);
                bytes.extend_from_slice(&bits.to_le_bytes());
                rounded.push(bf16_to_f32(bits));
            }
            (rounded, bytes)
        };

        let hyper_in = det_vec(tokens * hc_hidden, 201, 0.5);
        let branch = det_vec(tokens * hidden_size, 202, 0.4);
        let hc_norm = det_vec(hc_hidden, 203, 0.2);
        let (up_f32, up_bf16) = quant_bf16(&det_vec(hc_hidden * hc_lowrank, 204, 0.12));
        let (down_f32, down_bf16) = quant_bf16(&det_vec(hc_lowrank * hc_hidden, 205, 0.1));
        let (inj_f32, inj_bf16) = quant_bf16(&det_vec(hc_count * hc_hidden, 206, 0.1));

        let mut folded_f32 = down_f32.clone();
        folded_f32.extend_from_slice(&inj_f32);
        let mut folded_bf16 = down_bf16.clone();
        folded_bf16.extend_from_slice(&inj_bf16);

        let cpu_weights = HcCpuWeights {
            hc_count,
            hidden_size,
            hc_lowrank,
            rms_norm_eps: 1e-6,
            hc_norm: hc_norm.clone(),
            input_mix_up: up_f32,
            layout: HcCpuLayout::Separate {
                down: down_f32,
                inject: inj_f32,
            },
        };
        let cpu_mix = hc_mix_cpu(&cpu_weights, &hyper_in, tokens).unwrap();
        let cpu_inj_w = cpu_mix.inject_weights.as_ref().unwrap();
        let cpu_hyper_out =
            hc_inject_cpu(&hyper_in, &branch, cpu_inj_w, tokens, hc_count, hidden_size).unwrap();

        let hyper_buf = buffer_from_f32(&device, &hyper_in).unwrap();
        let branch_buf = buffer_from_f32(&device, &branch).unwrap();
        let norm_buf = buffer_from_f32(&device, &one_centered_norm_weights(&hc_norm)).unwrap();
        let scratch =
            HcGpuScratch::new(&device, tokens, hc_count, hidden_size, hc_lowrank).unwrap();

        let make_bf16 = |out_f: usize, in_f: usize, bytes: &[u8]| GpuLinearWeight::Bf16 {
            out_features: out_f,
            in_features: in_f,
            weight: device.buffer_from_bytes(bytes).unwrap(),
        };

        // 1. Separate layout
        let gpu_sep = HcGpuWeights {
            hc_count,
            hidden_size,
            hc_lowrank,
            rms_norm_eps: 1e-6,
            hc_norm_one_centered: buffer_from_f32(&device, &one_centered_norm_weights(&hc_norm))
                .unwrap(),
            input_mix_up: make_bf16(hc_hidden, hc_lowrank, &up_bf16),
            input_mix_up_mxu: None,
            down_and_inject_mxu: None,
            layout: HcGpuLayout::Separate {
                down: make_bf16(hc_lowrank, hc_hidden, &down_bf16),
                inject: make_bf16(hc_count, hc_hidden, &inj_bf16),
            },
        };
        let mixed_buf = device.buffer(tokens * hidden_size * 4).unwrap();
        let inj_buf = device.buffer(tokens * hc_count * 4).unwrap();
        let hyper_out_buf = device.buffer(tokens * hc_hidden * 4).unwrap();
        let enc = device.encode().unwrap();
        encode_hc_mix(
            &enc,
            &gpu_sep,
            tokens,
            &hyper_buf,
            &mixed_buf,
            Some(&inj_buf),
            &scratch,
        )
        .unwrap();
        encode_hc_inject(
            &enc,
            tokens,
            hc_count,
            hidden_size,
            &hyper_buf,
            &branch_buf,
            &inj_buf,
            &hyper_out_buf,
        )
        .unwrap();
        enc.finish().unwrap();

        assert!(
            max_abs_diff(
                &read_buffer_f32(&mixed_buf, tokens * hidden_size).unwrap(),
                &cpu_mix.mixed
            ) < 5e-3,
            "separate mixed GPU parity"
        );
        assert!(
            max_abs_diff(
                &read_buffer_f32(&inj_buf, tokens * hc_count).unwrap(),
                cpu_inj_w
            ) < 5e-3,
            "separate inject_w GPU parity"
        );
        assert!(
            max_abs_diff(
                &read_buffer_f32(&hyper_out_buf, tokens * hc_hidden).unwrap(),
                &cpu_hyper_out
            ) < 5e-3,
            "separate hyper_out GPU parity"
        );

        // 2. Folded layout
        let gpu_fld = HcGpuWeights {
            hc_count,
            hidden_size,
            hc_lowrank,
            rms_norm_eps: 1e-6,
            hc_norm_one_centered: norm_buf,
            input_mix_up: make_bf16(hc_hidden, hc_lowrank, &up_bf16),
            input_mix_up_mxu: None,
            down_and_inject_mxu: None,
            layout: HcGpuLayout::Folded {
                down_and_inject: make_bf16(hc_lowrank + hc_count, hc_hidden, &folded_bf16),
            },
        };
        let mixed_fld = device.buffer(tokens * hidden_size * 4).unwrap();
        let inj_fld = device.buffer(tokens * hc_count * 4).unwrap();
        let enc = device.encode().unwrap();
        encode_hc_mix(
            &enc,
            &gpu_fld,
            tokens,
            &hyper_buf,
            &mixed_fld,
            Some(&inj_fld),
            &scratch,
        )
        .unwrap();
        enc.finish().unwrap();
        assert!(
            max_abs_diff(
                &read_buffer_f32(&mixed_fld, tokens * hidden_size).unwrap(),
                &cpu_mix.mixed
            ) < 5e-3,
            "folded mixed GPU parity"
        );
        assert!(
            max_abs_diff(
                &read_buffer_f32(&inj_fld, tokens * hc_count).unwrap(),
                cpu_inj_w
            ) < 5e-3,
            "folded inject_w GPU parity"
        );

        // 3. MixOnly layout
        let gpu_mix = HcGpuWeights {
            hc_count,
            hidden_size,
            hc_lowrank,
            rms_norm_eps: 1e-6,
            hc_norm_one_centered: buffer_from_f32(&device, &one_centered_norm_weights(&hc_norm))
                .unwrap(),
            input_mix_up: make_bf16(hc_hidden, hc_lowrank, &up_bf16),
            input_mix_up_mxu: None,
            down_and_inject_mxu: None,
            layout: HcGpuLayout::MixOnly {
                down: make_bf16(hc_lowrank, hc_hidden, &down_bf16),
            },
        };
        let mixed_only = device.buffer(tokens * hidden_size * 4).unwrap();
        let enc = device.encode().unwrap();
        encode_hc_mix(
            &enc,
            &gpu_mix,
            tokens,
            &hyper_buf,
            &mixed_only,
            None,
            &scratch,
        )
        .unwrap();
        enc.finish().unwrap();
        assert!(
            max_abs_diff(
                &read_buffer_f32(&mixed_only, tokens * hidden_size).unwrap(),
                &cpu_mix.mixed
            ) < 5e-3,
            "mix_only mixed GPU parity"
        );
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn typed_staged_act_format_isolation_and_padded_staging_guard() {
        let mut kernels = required_hc_kernels();
        if !kernels.contains(&metal::nn::F32_TO_F16_KERNEL) {
            kernels.push(metal::nn::F32_TO_F16_KERNEL);
        }
        let device = Device::open(&kernels).expect("open device with hc + f32_to_f16 kernels");

        let tokens = 16usize;
        let hc_count = 4usize;
        let hidden_size = 64usize;
        let hc_hidden = hc_count * hidden_size;

        let hyper_in = buffer_from_f32(&device, &det_vec(tokens * hc_hidden, 301, 0.5)).unwrap();
        let branch = buffer_from_f32(&device, &det_vec(tokens * hidden_size, 302, 0.3)).unwrap();
        let inject_w = buffer_from_f32(&device, &det_vec(tokens * hc_count, 303, 0.4)).unwrap();
        let norm_w = buffer_from_f32(
            &device,
            &one_centered_norm_weights(&det_vec(hc_hidden, 304, 0.1)),
        )
        .unwrap();
        let hyper_out = device
            .buffer(tokens * hc_hidden * size_of::<f32>())
            .unwrap();
        let norm_out = device
            .buffer(tokens * hc_hidden * size_of::<f32>())
            .unwrap();
        let norm_half = device
            .buffer(tokens * hc_hidden * size_of::<u16>())
            .unwrap();
        let norm_scales = device.buffer(w4a8_scales_bytes(tokens, hc_hidden)).unwrap();

        let enc = device.encode().unwrap();
        let raw_staged = encode_hc_inject_and_rmsnorm(
            &enc,
            tokens,
            hc_count,
            hidden_size,
            1e-6,
            &hyper_in,
            &branch,
            &inject_w,
            &norm_w,
            &hyper_out,
            &norm_out,
            Some(HcNormF16Target::RawF16 {
                norm_half: &norm_half,
            }),
        )
        .unwrap();
        if device
            .max_threads_per_threadgroup(HC_INJECT_SCALE_ADD_RMSNORM_F16_KERNEL)
            .is_some()
        {
            let staged = raw_staged.expect("expected RawF16 staged activation");
            assert!(staged.clone().into_mxu().is_none());
            let raw = staged.into_raw_f16().expect("expected RawF16Act");
            assert_eq!(
                (raw.rows(), raw.zero_padded_rows(), raw.cols()),
                (tokens, tokens, hc_hidden)
            );
        }

        let mxu_staged = encode_hc_inject_and_rmsnorm(
            &enc,
            tokens,
            hc_count,
            hidden_size,
            1e-6,
            &hyper_in,
            &branch,
            &inject_w,
            &norm_w,
            &hyper_out,
            &norm_out,
            Some(HcNormF16Target::MxuG64 {
                norm_half: &norm_half,
                norm_scales: &norm_scales,
            }),
        )
        .unwrap();
        if device
            .max_threads_per_threadgroup(HC_INJECT_SCALE_ADD_RMSNORM_F16_G64_KERNEL)
            .is_some()
        {
            let staged = mxu_staged.expect("expected MxuG64 staged activation");
            assert!(staged.clone().into_raw_f16().is_none());
            let mxu = staged.into_mxu().expect("expected MxuF16G64Act");
            assert_eq!((mxu.rows(), mxu.cols()), (tokens, hc_hidden));
        }

        // Regression guard for the `shared_down_q68` staging bug: for `rows = 16`,
        // `rows.next_multiple_of(32)` is 32, whereas `q4_tensor_padded_rows(16)` is 64.
        let shared_inter = 512usize;
        let src_f32 = device
            .buffer(tokens * shared_inter * size_of::<f32>())
            .unwrap();
        let undersized_32 = device
            .buffer(tokens.next_multiple_of(32) * shared_inter * size_of::<u16>())
            .unwrap();
        assert!(
            encode_f32_to_f16_into(&enc, &src_f32, &undersized_32, tokens, shared_inter).is_err(),
            "32-row staging buffer must be rejected pre-dispatch for q4_tensor_padded_rows(16) == 64"
        );
        let properly_padded = device
            .buffer(q4_tensor_padded_rows(tokens) * shared_inter * size_of::<u16>())
            .unwrap();
        let staged_f16 =
            encode_f32_to_f16_into(&enc, &src_f32, &properly_padded, tokens, shared_inter)
                .expect("64-row staging buffer must succeed");
        assert_eq!(
            (
                staged_f16.rows(),
                staged_f16.zero_padded_rows(),
                staged_f16.cols()
            ),
            (tokens, q4_tensor_padded_rows(tokens), shared_inter)
        );
        enc.finish().unwrap();
    }
}
