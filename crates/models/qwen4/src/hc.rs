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

use metal::nn::gated_hc::encode_hc_inject_scale_add_rmsnorm_f16_only_into;
use metal::nn::ggml_linear::{
    encode_ggml_f32_to_f16, encode_ggml_linear, encode_ggml_linear_f16,
    encode_ggml_linear_f16_metal3, GgmlLinearScratch, GgmlLinearShape, GGML_TILED_DEQUANT_MIN_ROWS,
};
use metal::nn::loop_ops::{
    encode_bf16_matmul_f32_mma_r8, encode_bf16_matmul_row_f32, encode_f32_matmul_row,
    BF16_MATMUL_F32_MMA_R8_KERNEL,
};
use metal::nn::moe::{
    encode_hc_up_gated_mix_q8_g64_m16_typed, encode_hc_up_gated_mix_q8_g64_r32_typed,
    encode_q8_matmul_sg_tensor_m16_sk8_part_typed, encode_q8_matmul_sg_tensor_r32_sk8_part_typed,
    HC_UP_GATED_MIX_Q8_G64_M16_KERNEL, HC_UP_GATED_MIX_Q8_G64_R32_KERNEL,
    Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL, Q8_MATMUL_SG_TENSOR_R32_SK8_PART_KERNEL,
};
use metal::nn::quant_tensor::{
    encode_bf16_planar_sibling_gemv_r1_f32, encode_bf16_to_i8_g64_typed,
    encode_hc_up_gated_mix_planar_q8_r8_typed, encode_planar_siblings_bf16a_typed,
    encode_q8_planar_hc_down_silu_inject_tensor_r8_sk8_typed,
    q8_planar_hc_down_r8_sk8_counters_bytes, q8_planar_hc_down_r8_sk8_partials_bytes,
    PlanarAffineWeight, PlanarBf16Weight, PlanarSiblingLeg, PlanarSiblingWeight,
    BF16_PLANAR_SIBLING_GEMV_R1_F32_KERNEL, HC_UP_GATED_MIX_PLANAR_Q8_R8_KERNEL,
    PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL, Q8_MATMUL_TENSOR_W8A8_BF16_KERNEL,
    Q8_MATMUL_TENSOR_W8A8_BF16_M64_KERNEL, Q8_MATMUL_TENSOR_W8A8_KERNEL,
    Q8_PLANAR_HC_DOWN_SILU_INJECT_TENSOR_R8_SK8_KERNEL,
};
#[cfg(test)]
use metal::nn::quant_tensor::{
    encode_bf16_repack_planar_g64, encode_q6_repack_planar_g64, encode_q8_repack_planar_g64,
    planar_bf16_layout, planar_q6_layout, planar_q8_layout, PlanarQ6Weight, PlanarQ8Weight,
    BF16_REPACK_PLANAR_G64_KERNEL, Q6_REPACK_PLANAR_G64_KERNEL, Q8_REPACK_PLANAR_G64_KERNEL,
};
use metal::nn::{
    bf16_matmul_splitk_partials_bytes, encode_bf16_matmul_row_pair, encode_bf16_matmul_splitk,
    encode_f32_to_f16_g64_into, encode_f32_to_f16_into, encode_f32_to_i8_g64_into,
    encode_grouped_rmsnorm, encode_grouped_rmsnorm_bf16_into, encode_hc_down_inject_q4_g64_r1,
    encode_hc_down_inject_q8_g64_r1, encode_hc_gated_mix, encode_hc_gated_mix_bf16_into,
    encode_hc_gated_mix_to_f16_g64_into, encode_hc_inject_gate,
    encode_hc_inject_scale_add_bf16_rows, encode_hc_inject_scale_add_rmsnorm_bf16_into,
    encode_hc_inject_scale_add_rmsnorm_bf16_rows, encode_hc_inject_scale_add_rmsnorm_f16_g64_into,
    encode_hc_inject_scale_add_rmsnorm_f16_into, encode_hc_mxu_g64_r1, encode_hc_silu_scale,
    encode_hc_split_silu_inject_gate, encode_hc_split_silu_inject_to_bf16_into,
    encode_hc_split_silu_inject_to_f16_g64_into,
    encode_hc_split_silu_inject_to_f16_g64_splitk_into,
    encode_hc_split_silu_inject_to_f16_splitk_into, encode_hc_up_gated_mix_q4_g64_r1,
    encode_hc_up_gated_mix_q8_g64_r1, encode_hc_up_gated_mix_w4a16_mxu_m16, encode_linear_typed,
    encode_q4_decode_g64_f32, encode_q4_gemv_mxu, encode_q4_matmul_w4a16_mxu,
    encode_q4_matmul_w4a16_mxu_m16_sk8_part, encode_q4_matmul_w4a8_mxu,
    encode_q4_repack_w4a8_mxu_g64, encode_q8_matmul_pair, hc_mxu_r1_part_bytes, mxu_q4_bytes,
    q4_tensor_padded_rows, required_gated_hc_kernels, required_hc_bf16_kernels, w4a8_scales_bytes,
    Bf16Projection, Buffer, Device, Encoder, F32Act, GpuError, GroupedRmsNormShape,
    HcGatedMixShape, HcInjectRmsNormShape, HcSplitSiluInjectShape, HcUpGatedMixQ4Shape,
    HcUpGatedMixQ8Shape, LinearBackend, LinearInput, LinearParams, LinearScratch, LinearWeight,
    MxuEpilogue, MxuF16G64Act, MxuGroupSize, MxuQ4Weight, MxuSchedule, OutputFormat, Q8Projection,
    RawBf16Act, RawF16Act, StridedUnaryScaleShape, BF16_ROW_KERNELS, BF16_SPLITK_KERNELS,
    GROUPED_RMSNORM_BF16_KERNEL, HC_DOWN_INJECT_Q4_G64_R1_KERNEL,
    HC_DOWN_INJECT_Q4_MXU_PART_G64_R1_KERNEL, HC_DOWN_INJECT_Q8_G64_R1_KERNEL,
    HC_GATED_MIX_BF16_KERNEL, HC_GATED_MIX_TO_F16_G64_KERNEL,
    HC_INJECT_SCALE_ADD_RMSNORM_BF16_KERNEL, HC_INJECT_SCALE_ADD_RMSNORM_F16_G64_KERNEL,
    HC_INJECT_SCALE_ADD_RMSNORM_F16_KERNEL, HC_SPLIT_SILU_INJECT_TO_BF16_KERNEL,
    HC_SPLIT_SILU_INJECT_TO_F16_G64_KERNEL, HC_SPLIT_SILU_INJECT_TO_F16_KERNEL,
    HC_UP_GATED_MIX_Q4_G64_R1_KERNEL, HC_UP_GATED_MIX_Q4_MXU_G64_R1_KERNEL,
    HC_UP_GATED_MIX_Q8_G64_R1_KERNEL, HC_UP_GATED_MIX_W4A16_MXU_M16_KERNEL, MXU_OUT_BLOCK,
    Q4_MATMUL_W4A16_MXU_M16_SK8_PART_KERNEL,
};

use crate::weights::{
    GpuLinearWeight, HcLayerSpec, HcProjectionLayout, PlanarRepackBatch, PlanarRepackBudget,
    QuantBits, Qwen4GgufUploadContext, Qwen4UploadContext, Qwen4WeightError, Qwen4Weights,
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
    let mut out = required_gated_hc_kernels();
    for k in required_hc_bf16_kernels() {
        if !out.contains(&k) {
            out.push(k);
        }
    }
    for &k in BF16_SPLITK_KERNELS {
        if !out.contains(&k) {
            out.push(k);
        }
    }
    for &k in BF16_ROW_KERNELS {
        if !out.contains(&k) {
            out.push(k);
        }
    }
    if !out.contains(&"bf16_matmul_row_f32") {
        out.push("bf16_matmul_row_f32");
    }
    if !out.contains(&BF16_MATMUL_F32_MMA_R8_KERNEL) {
        out.push(BF16_MATMUL_F32_MMA_R8_KERNEL);
    }
    out
}

/// Maximum combined BF16 weight footprint (`2 MiB`) for fusing `2 <= rows <= 8`
/// sibling projections into `bf16_matmul_row_{pair,triple,quad}` on non-TensorOps
/// hosts (`!supports_bf16_bfloat_mma && !supports_bf16_tensor_matmul`).
///
/// `bf16_matmul_row_*` reads each weight row once per batch row (`grid.y = rows`),
/// so fusing is L2/SLC-resident and eliminates extra launches for small siblings
/// (`router + shared_gate`, GDN `a + b`), while multi-megabyte siblings
/// (`hc_down + hc_inject`) prefer `bf16_matmul_row_f32` (single weight read across
/// up to 8 rows).
pub(crate) const APPLE8_SKINNY_BF16_SIBLING_MAX_WEIGHT_BYTES: usize = 2 * 1024 * 1024;

/// Whether `encoder` runs on a non-TensorOps / non-`bfloat_mma` host (e.g., Apple7–Apple9)
/// where `2 <= rows <= 8` dense `BF16` projections should route through `bf16_matmul_row_f32`
/// (or L2-resident `bf16_matmul_row_{pair,triple,quad}`) instead of falling into
/// `dflash::bf16_matmul` or two-pass `bf16_matmul_splitk`.
pub(crate) fn should_use_non_tensor_skinny_bf16(encoder: &Encoder<'_>, rows: usize) -> bool {
    (2..=8).contains(&rows)
        && !encoder.device().supports_bf16_bfloat_mma()
        && !encoder.supports_bf16_tensor_matmul()
        && encoder
            .device()
            .max_threads_per_threadgroup("bf16_matmul_row_f32")
            .is_some()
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

#[cfg(all(test, feature = "device-tests"))]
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

#[cfg(all(test, feature = "device-tests"))]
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
    encode_gpu_linear_with_w_tiled(
        encoder,
        rows,
        weight,
        input,
        out,
        activation_scratch,
        row_sums_scratch,
        w4a8_scratch,
        None,
    )
}

/// Extended [`encode_gpu_linear_ext`] that also accepts an optional shared Apple8
/// `w_tiled` FP16 panel-dequantization buffer (`<= GGML_MAX_PANEL_BYTES`) for wide-M
/// (`rows >= 320`) GGML prefill.
///
/// When `w_tiled_scratch` is `Some` and `rows >= GGML_TILED_DEQUANT_MIN_ROWS`,
/// routes through `encode_ggml_linear_f16_metal3` so both Apple8 production hosts
/// and Apple10 tiled-path parity tests exercise the `N`-paneled `dequant_f16_tiled` +
/// `f16_matmul_mma_tiled` path. On Apple10 production runs `w_tiled_scratch` is `None`
/// and `encode_ggml_linear` selects Apple10 Metal 4 `matmul2d` directly.
#[allow(clippy::too_many_arguments)]
pub fn encode_gpu_linear_with_w_tiled(
    encoder: &Encoder<'_>,
    rows: usize,
    weight: &GpuLinearWeight,
    input: &Buffer,
    out: &Buffer,
    activation_scratch: Option<&Buffer>,
    row_sums_scratch: Option<&Buffer>,
    w4a8_scratch: Option<(&Buffer, &Buffer)>,
    w_tiled_scratch: Option<&Buffer>,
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

    if let GpuLinearWeight::Ggml {
        format,
        byte_offset,
        weight: shard_buf,
        out_features,
        in_features,
        ..
    } = weight
    {
        let shape = GgmlLinearShape::new(*format, rows, *out_features, *in_features)?;
        let ggml_w = metal::nn::ggml_linear::GgmlWeight::new(*format, shard_buf, *byte_offset);
        if rows >= GGML_TILED_DEQUANT_MIN_ROWS
            && w_tiled_scratch.is_some()
            && encoder.supports_f16_matmul_mma_tiled()
        {
            let x_half = activation_scratch.ok_or_else(|| {
                GpuError::Encode(
                    "ggml tiled linear with rows >= 320 requires activation_scratch".into(),
                )
            })?;
            encode_ggml_f32_to_f16(encoder, rows, *in_features, input, x_half)?;
            encoder.memory_barrier_buffers();
            let _ = encode_ggml_linear_f16_metal3(
                encoder,
                shape,
                x_half,
                ggml_w,
                out,
                w_tiled_scratch,
            )?;
            encoder.memory_barrier_buffers();
            return Ok(LinearBackend::F32Row);
        }
        let _ = encode_ggml_linear(
            encoder,
            shape,
            input,
            ggml_w,
            out,
            GgmlLinearScratch {
                x_half: (rows >= 2).then_some(activation_scratch).flatten(),
                w_tiled: w_tiled_scratch,
            },
        )?;
        return Ok(LinearBackend::F32Row);
    }

    if let GpuLinearWeight::F32 {
        out_features,
        in_features,
        weight: w_f32,
    } = weight
    {
        encode_f32_matmul_row(
            encoder,
            rows,
            *out_features,
            *in_features,
            input,
            w_f32,
            out,
        )?;
        return Ok(LinearBackend::F32Row);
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
        } => {
            if should_use_non_tensor_skinny_bf16(encoder, rows) {
                if *out_features >= 1024
                    && in_features.is_multiple_of(32)
                    && encoder
                        .device()
                        .max_threads_per_threadgroup(BF16_MATMUL_F32_MMA_R8_KERNEL)
                        .is_some()
                {
                    encode_bf16_matmul_f32_mma_r8(
                        encoder,
                        rows,
                        *out_features,
                        *in_features,
                        input,
                        weight,
                        out,
                    )?;
                } else {
                    encode_bf16_matmul_row_f32(
                        encoder,
                        rows,
                        *out_features,
                        *in_features,
                        input,
                        weight,
                        out,
                    )?;
                }
                return Ok(LinearBackend::Bf16Row);
            }
            encode_linear_typed(
                encoder,
                LinearParams::f32_out(rows, *out_features, *in_features),
                LinearInput::F32(F32Act::new(input.clone(), rows, *in_features)?),
                LinearWeight::Bf16 { weight },
                out,
                scratch,
            )
        }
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
        GpuLinearWeight::PlanarBf16(planar) => encode_linear_typed(
            encoder,
            LinearParams::f32_out(rows, planar.out_features, planar.in_features),
            LinearInput::F32(F32Act::new(input.clone(), rows, planar.in_features)?),
            LinearWeight::Bf16Planar(planar),
            out,
            scratch,
        ),
        GpuLinearWeight::MxuQ4(_) | GpuLinearWeight::Ggml { .. } | GpuLinearWeight::F32 { .. } => {
            unreachable!("handled above")
        }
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

/// Borrow a `Q8G64` [`GpuLinearWeight`] as `(out_features, in_features, packed, scales, biases)`.
pub(crate) fn as_q8g64_slices(
    weight: &GpuLinearWeight,
) -> Option<(usize, usize, &Buffer, &Buffer, &Buffer)> {
    match weight {
        GpuLinearWeight::AffineG64(aff)
            if aff.bits == QuantBits::Q8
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

/// Repack a single `Q6G64`, `Q8G64`, or `BF16` [`GpuLinearWeight`] into a GPU-private
/// (`StorageModePrivate`) 64-column planar [`PlanarAffineWeight`] inside a
/// batched load-time encoder, respecting [`PlanarRepackBudget`] and leaving the
/// original `AffineG64`/`Bf16` view intact for `M = 1` decode kernels.
#[cfg(test)]
pub(crate) fn repack_affine_to_planar_private(
    device: &Device,
    encoder: &Encoder<'_>,
    weight: &GpuLinearWeight,
    budget: &mut PlanarRepackBudget,
) -> Result<Option<PlanarAffineWeight>, GpuError> {
    if !device.supports_w4a8_mxu() {
        return Ok(None);
    }
    if matches!(weight, GpuLinearWeight::Bf16 { .. }) {
        return Ok(
            repack_bf16_to_planar_private(device, encoder, weight, budget)?
                .map(PlanarAffineWeight::Bf16),
        );
    }
    let GpuLinearWeight::AffineG64(aff) = weight else {
        return Ok(None);
    };
    if !matches!(aff.bits, QuantBits::Q6 | QuantBits::Q8)
        || aff.group_size != 64
        || aff.out_features < 32
        || !aff.in_features.is_multiple_of(64)
    {
        return Ok(None);
    }
    match aff.bits {
        QuantBits::Q6 => {
            if device
                .max_threads_per_threadgroup(Q6_REPACK_PLANAR_G64_KERNEL)
                .is_none()
            {
                return Ok(None);
            }
            let layout = planar_q6_layout(aff.out_features, aff.in_features)?;
            if !budget.try_reserve_zero_copy_repack(device, layout.total_bytes) {
                // SLOW PATH (UMA budget forbids planar copy): keep zero-copy AffineG64 fallback.
                return Ok(None);
            }
            let storage = device.buffer_private(layout.total_bytes)?;
            let dst = PlanarQ6Weight::new(
                storage,
                layout.lo_offset,
                layout.hi_offset,
                layout.meta_offset,
                aff.out_features,
                aff.in_features,
            )?;
            encode_q6_repack_planar_g64(
                encoder,
                aff.out_features,
                aff.in_features,
                64,
                &aff.weight,
                &aff.scales,
                &aff.biases,
                &dst,
            )?;
            Ok(Some(PlanarAffineWeight::Q6(dst)))
        }
        QuantBits::Q8 => {
            if device
                .max_threads_per_threadgroup(Q8_REPACK_PLANAR_G64_KERNEL)
                .is_none()
            {
                return Ok(None);
            }
            let layout = planar_q8_layout(aff.out_features, aff.in_features)?;
            if !budget.try_reserve_zero_copy_repack(device, layout.total_bytes) {
                // SLOW PATH (UMA budget forbids planar copy): keep zero-copy AffineG64 fallback.
                return Ok(None);
            }
            let storage = device.buffer_private(layout.total_bytes)?;
            let dst = PlanarQ8Weight::new(
                storage,
                layout.plane_offset,
                layout.meta_offset,
                aff.out_features,
                aff.in_features,
            )?;
            encode_q8_repack_planar_g64(
                encoder,
                aff.out_features,
                aff.in_features,
                64,
                &aff.weight,
                &aff.scales,
                &aff.biases,
                &dst,
            )?;
            Ok(Some(PlanarAffineWeight::Q8(dst)))
        }
        _ => Ok(None),
    }
}

/// Repack a dense `BF16` [`GpuLinearWeight`] (`in_features % 64 == 0`, `out_features >= 32`)
/// into a GPU-private (`StorageModePrivate`) 64-column planar [`PlanarBf16Weight`] inside a
/// batched load-time encoder, respecting [`PlanarRepackBudget`].
#[cfg(test)]
pub(crate) fn repack_bf16_to_planar_private(
    device: &Device,
    encoder: &Encoder<'_>,
    weight: &GpuLinearWeight,
    budget: &mut PlanarRepackBudget,
) -> Result<Option<PlanarBf16Weight>, GpuError> {
    if !device.supports_w4a8_mxu() {
        return Ok(None);
    }
    let GpuLinearWeight::Bf16 {
        out_features,
        in_features,
        weight: src_bf16,
    } = weight
    else {
        return Ok(None);
    };
    if *out_features < 32
        || !in_features.is_multiple_of(64)
        || !src_bf16.gpu_address().is_multiple_of(8)
        || device
            .max_threads_per_threadgroup(BF16_REPACK_PLANAR_G64_KERNEL)
            .is_none()
    {
        return Ok(None);
    }
    let layout = planar_bf16_layout(*out_features, *in_features)?;
    if !budget.try_reserve_zero_copy_repack(device, layout.total_bytes) {
        return Ok(None);
    }
    let storage = device.buffer_private(layout.total_bytes)?;
    let dst = PlanarBf16Weight::new(storage, layout.plane_offset, *out_features, *in_features)?;
    encode_bf16_repack_planar_g64(encoder, *out_features, *in_features, src_bf16, &dst)?;
    Ok(Some(dst))
}

/// Borrow a [`PlanarBf16Weight`] from either an in-place `GpuLinearWeight::PlanarBf16`
/// or a sidecar `PlanarAffineWeight::Bf16`.
pub(crate) fn as_planar_bf16<'a>(
    weight: &'a GpuLinearWeight,
    planar: Option<&'a PlanarAffineWeight>,
) -> Option<&'a PlanarBf16Weight> {
    if let GpuLinearWeight::PlanarBf16(w) = weight {
        return Some(w);
    }
    match planar {
        Some(PlanarAffineWeight::Bf16(w)) => Some(w),
        _ => None,
    }
}

/// Borrow a [`GpuLinearWeight`] + optional [`PlanarAffineWeight`] as a
/// [`PlanarSiblingWeight`] for 1-launch fused sibling prefill (`q|k|v`,
/// `qkv|z|b|a`, `gate|up`, `router|shared_gate`).
pub(crate) fn as_planar_sibling_weight<'a>(
    weight: &'a GpuLinearWeight,
    planar: Option<&'a PlanarAffineWeight>,
) -> Option<PlanarSiblingWeight<'a>> {
    if let GpuLinearWeight::PlanarBf16(w) = weight {
        return Some(PlanarSiblingWeight::PlanarBf16(w));
    }
    if let Some(pl) = planar {
        return Some(match pl {
            PlanarAffineWeight::Q6(w) => PlanarSiblingWeight::PlanarQ6(w),
            PlanarAffineWeight::Q8(w) => PlanarSiblingWeight::PlanarQ8(w),
            PlanarAffineWeight::Bf16(w) => PlanarSiblingWeight::PlanarBf16(w),
        });
    }
    match weight {
        GpuLinearWeight::Bf16 {
            out_features,
            in_features,
            weight,
        } if in_features.is_multiple_of(64) => Some(PlanarSiblingWeight::DenseBf16 {
            weight,
            out_features: *out_features,
            in_features: *in_features,
        }),
        _ => None,
    }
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

/// Borrow a dense `BF16` [`GpuLinearWeight`] and output buffer as a
/// [`Bf16Projection`] `(in_features, leg)` without duplicating any weight memory.
pub(crate) fn as_bf16_projection<'a>(
    weight: &'a GpuLinearWeight,
    out: &'a Buffer,
) -> Option<(usize, Bf16Projection<'a>)> {
    match weight {
        GpuLinearWeight::Bf16 {
            out_features,
            in_features,
            weight,
        } => Some((
            *in_features,
            Bf16Projection {
                out_features: *out_features,
                weight,
                out,
            },
        )),
        _ => None,
    }
}

/// Encode two sibling [`GpuLinearWeight`] projections sharing `input`, fusing
/// into a single `q8_matmul_{row,skinny}_pair` dispatch when `rows <= 8` and
/// both weights are `Q8G64` with identical `in_features`, or into
/// `bf16_matmul_row_pair` when `rows == 1` and both weights are `Bf16` with
/// identical `in_features`.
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
    encode_gpu_linear_pair_with_w_tiled(
        encoder,
        rows,
        input,
        weight0,
        out0,
        weight1,
        out1,
        activation_scratch,
        row_sums_scratch,
        None,
    )
}

/// Like [`encode_gpu_linear_pair`], threading an optional shared Apple8 `w_tiled`
/// scratch buffer and sharing one `f32 -> f16` activation conversion across
/// sibling GGML projections when `rows >= 5` or `2 <= rows <= 4` with any
/// 256-element super-block leg (`Q5_K`/`Q6_K`/`Q4_K`/`IQ4_XS`/`IQ3_S`).
#[allow(clippy::too_many_arguments)]
pub fn encode_gpu_linear_pair_with_w_tiled(
    encoder: &Encoder<'_>,
    rows: usize,
    input: &Buffer,
    weight0: &GpuLinearWeight,
    out0: &Buffer,
    weight1: &GpuLinearWeight,
    out1: &Buffer,
    activation_scratch: Option<&Buffer>,
    row_sums_scratch: Option<&Buffer>,
    w_tiled_scratch: Option<&Buffer>,
) -> Result<(), GpuError> {
    if rows >= 2 {
        if let (
            Some(x_half),
            GpuLinearWeight::Ggml {
                format: f0,
                byte_offset: o0,
                weight: b0,
                out_features: n0,
                in_features: k0,
                ..
            },
            GpuLinearWeight::Ggml {
                format: f1,
                byte_offset: o1,
                weight: b1,
                out_features: n1,
                in_features: k1,
                ..
            },
        ) = (activation_scratch, weight0, weight1)
        {
            let needs_f16 = rows >= 5 || f0.block_elems() == 256 || f1.block_elems() == 256;
            if needs_f16 && *k0 == *k1 && x_half.len() >= rows * *k0 * size_of::<u16>() {
                let s0 = GgmlLinearShape::new(*f0, rows, *n0, *k0)?;
                let s1 = GgmlLinearShape::new(*f1, rows, *n1, *k1)?;
                let w0 = metal::nn::ggml_linear::GgmlWeight::new(*f0, b0, *o0);
                let w1 = metal::nn::ggml_linear::GgmlWeight::new(*f1, b1, *o1);
                encode_ggml_f32_to_f16(encoder, rows, *k0, input, x_half)?;
                encoder.memory_barrier_buffers();
                if rows >= GGML_TILED_DEQUANT_MIN_ROWS
                    && w_tiled_scratch.is_some()
                    && encoder.supports_f16_matmul_mma_tiled()
                {
                    let _ = encode_ggml_linear_f16_metal3(
                        encoder,
                        s0,
                        x_half,
                        w0,
                        out0,
                        w_tiled_scratch,
                    )?;
                    encoder.memory_barrier_buffers();
                    let _ = encode_ggml_linear_f16_metal3(
                        encoder,
                        s1,
                        x_half,
                        w1,
                        out1,
                        w_tiled_scratch,
                    )?;
                    encoder.memory_barrier_buffers();
                } else {
                    let _ = encode_ggml_linear_f16(encoder, s0, x_half, w0, out0, w_tiled_scratch)?;
                    if w_tiled_scratch.is_some() {
                        encoder.memory_barrier_buffers();
                    }
                    let _ = encode_ggml_linear_f16(encoder, s1, x_half, w1, out1, w_tiled_scratch)?;
                    if w_tiled_scratch.is_some() {
                        encoder.memory_barrier_buffers();
                    }
                }
                return Ok(());
            }
        }
    }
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
    if rows == 1
        && input.gpu_address().is_multiple_of(16)
        && encoder
            .device()
            .max_threads_per_threadgroup(BF16_PLANAR_SIBLING_GEMV_R1_F32_KERNEL)
            .is_some()
    {
        if let (GpuLinearWeight::PlanarBf16(w0), GpuLinearWeight::PlanarBf16(w1)) =
            (weight0, weight1)
        {
            if w0.in_features == w1.in_features {
                let _ = encode_bf16_planar_sibling_gemv_r1_f32(
                    encoder,
                    w0.in_features,
                    input,
                    &[
                        PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarBf16(w0), out0),
                        PlanarSiblingLeg::contiguous(PlanarSiblingWeight::PlanarBf16(w1), out1),
                    ],
                )?;
                return Ok(());
            }
        }
    }
    if (rows == 1 || should_use_non_tensor_skinny_bf16(encoder, rows))
        && encoder.supports_bf16_multi_proj()
    {
        if let (Some((in0, leg0)), Some((in1, leg1))) = (
            as_bf16_projection(weight0, out0),
            as_bf16_projection(weight1, out1),
        ) {
            if in0 == in1 {
                let total_weight_bytes = (leg0.out_features + leg1.out_features)
                    .saturating_mul(in0)
                    .saturating_mul(size_of::<u16>());
                if rows == 1 || total_weight_bytes <= APPLE8_SKINNY_BF16_SIBLING_MAX_WEIGHT_BYTES {
                    return encode_bf16_matmul_row_pair(encoder, rows, in0, input, [leg0, leg1]);
                }
            }
        }
    }
    encode_gpu_linear_with_w_tiled(
        encoder,
        rows,
        weight0,
        input,
        out0,
        activation_scratch,
        row_sums_scratch,
        None,
        w_tiled_scratch,
    )?;
    encode_gpu_linear_with_w_tiled(
        encoder,
        rows,
        weight1,
        input,
        out1,
        activation_scratch,
        row_sums_scratch,
        None,
        w_tiled_scratch,
    )?;
    Ok(())
}

/// Pre-staged low-precision activation matrix produced or consumed by
/// hyper-connection and downstream linear kernels. Keeps permuted MXU `f16_g64`,
/// contiguous raw `half` (`RawF16`), and contiguous raw `bfloat` (`RawBf16`)
/// strictly distinct at the Rust type level.
#[derive(Clone, Debug)]
pub enum StagedAct {
    MxuG64(MxuF16G64Act),
    RawF16(RawF16Act),
    RawBf16(RawBf16Act),
}

impl StagedAct {
    pub fn into_mxu(self) -> Option<MxuF16G64Act> {
        match self {
            Self::MxuG64(act) => Some(act),
            Self::RawF16(_) | Self::RawBf16(_) => None,
        }
    }

    pub fn into_raw_f16(self) -> Option<RawF16Act> {
        match self {
            Self::RawF16(act) => Some(act),
            Self::MxuG64(_) | Self::RawBf16(_) => None,
        }
    }

    pub fn into_raw_bf16(self) -> Option<RawBf16Act> {
        match self {
            Self::RawBf16(act) => Some(act),
            Self::MxuG64(_) | Self::RawF16(_) => None,
        }
    }
}

/// Optional destination buffer(s) for fused FP16/BF16 staging inside
/// [`encode_hc_inject_and_rmsnorm`], [`encode_hc_inject_and_rmsnorm_bf16_rows`],
/// and [`encode_hc_inject_and_rmsnorm_ext`].
#[derive(Clone, Copy)]
pub enum HcNormF16Target<'a> {
    /// Write contiguous row-major raw FP16 (`half4`) into `norm_half` (plus FP32 `norm_out`).
    RawF16 { norm_half: &'a Buffer },
    /// Single-output raw FP16 HC norm (`hc_inject_scale_add_rmsnorm_f16` with `write_norm_f32 = false`):
    /// writes updated FP32 `hyper_out` + contiguous `half4` `norm_half` (skipping unused FP32 `norm_out`
    /// when the next HC block consumes `norm_half` directly on the planar `Q8` `_r8` fast path).
    RawF16Only { norm_half: &'a Buffer },
    /// Write MXU nibble-deinterleaved `(norm_half, norm_scales)` (`f16_g64`, plus FP32 `norm_out`).
    MxuG64 {
        norm_half: &'a Buffer,
        norm_scales: &'a Buffer,
    },
    /// Single-output BF16 HC norm (`hc_inject_scale_add_rmsnorm_bf16`): writes ONLY
    /// updated FP32 `hyper_out` + RNE BF16 `norm_bf16` (zero FP32 `norm_out` write).
    RawBf16 {
        norm_bf16: &'a Buffer,
        zero_padded_rows: usize,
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
    /// Optional Apple10 64-col planar `Q6`/`Q8` `input_mix_up` for BF16/W8A8 prefill.
    pub input_mix_up_planar: Option<PlanarAffineWeight>,
    /// Optional Apple10 64-col planar `Q6`/`Q8` `down_and_inject` / `down` for BF16/W8A8 prefill.
    pub down_and_inject_planar: Option<PlanarAffineWeight>,
    /// Optional Apple10 64-col planar `Q6`/`Q8` `inject` (`Separate` layout only).
    pub inject_planar: Option<PlanarAffineWeight>,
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
            input_mix_up_planar: None,
            down_and_inject_planar: None,
            inject_planar: None,
            layout,
        })
    }

    /// Upload a `qwen4exp` GGUF hyper-connection module (`output_hc` for `MixOnly`
    /// or `blk.{l}.hc_{attn,ffn}` for `Folded` / `Separate`).
    ///
    /// GGUF `qwen4exp` checkpoints always store one-centered (`1 + w`) norm weights,
    /// so no `+1.0` shift is applied here.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_gguf(
        device: &Device,
        ctx: &Qwen4GgufUploadContext<'_>,
        prefix: &str,
        mix_only: bool,
        hc_count: usize,
        hidden_size: usize,
        hc_lowrank: usize,
        rms_norm_eps: f32,
    ) -> Result<Self, HcError> {
        let hc_hidden = hc_count * hidden_size;
        let norm_vals = ctx.read_tensor_f32_dims(
            &format!("{prefix}_norm.weight"),
            &[&[hidden_size as u64, hc_count as u64], &[hc_hidden as u64]],
        )?;
        let hc_norm_one_centered = buffer_from_f32(device, &norm_vals)?;
        let input_mix_up =
            ctx.upload_linear(&format!("{prefix}_up.weight"), hc_hidden, hc_lowrank)?;
        let layout = if mix_only {
            let down =
                ctx.upload_linear(&format!("{prefix}_down.weight"), hc_lowrank, hc_hidden)?;
            HcGpuLayout::MixOnly { down }
        } else {
            let merged_name = format!("{prefix}_down_inject.weight");
            if ctx.has_tensor(&merged_name) {
                let down_and_inject =
                    ctx.upload_linear(&merged_name, hc_lowrank + hc_count, hc_hidden)?;
                HcGpuLayout::Folded { down_and_inject }
            } else {
                let down =
                    ctx.upload_linear(&format!("{prefix}_down.weight"), hc_lowrank, hc_hidden)?;
                let inject =
                    ctx.upload_linear(&format!("{prefix}_inject.weight"), hc_count, hc_hidden)?;
                HcGpuLayout::Separate { down, inject }
            }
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
            input_mix_up_planar: None,
            down_and_inject_planar: None,
            inject_planar: None,
            layout,
        })
    }

    /// Stream-repack `Q6G64`/`Q8G64` hyper-connection projections via `F_NOCACHE`
    /// `pread` into GPU-private 64-col planar tiles without reading `shard_buffers`.
    pub(crate) fn repack_to_planar_nocache(
        &mut self,
        batch: &mut PlanarRepackBatch<'_>,
        spec: &HcLayerSpec,
        budget: &mut PlanarRepackBudget,
    ) -> Result<(), Qwen4WeightError> {
        self.input_mix_up_planar = batch.repack_affine_spec(&spec.input_mix_up, budget)?;
        match &spec.down_and_inject {
            HcProjectionLayout::Separate { down, inject } => {
                self.down_and_inject_planar = batch.repack_affine_spec(down, budget)?;
                self.inject_planar = batch.repack_affine_spec(inject, budget)?;
            }
            HcProjectionLayout::Folded { down_and_inject } => {
                self.down_and_inject_planar = batch.repack_affine_spec(down_and_inject, budget)?;
                self.inject_planar = None;
            }
            HcProjectionLayout::MixOnly { down } => {
                self.down_and_inject_planar = batch.repack_affine_spec(down, budget)?;
                self.inject_planar = None;
            }
        }
        Ok(())
    }

    /// Repack `Q6G64`/`Q8G64` hyper-connection projections into GPU-private 64-col
    /// planar tiles for prefill (`tokens > 16`), leaving zero-copy `AffineG64` views
    /// intact for `M <= 16` decode/verify fast paths.
    #[cfg(test)]
    pub(crate) fn repack_to_planar(
        &mut self,
        device: &Device,
        encoder: &Encoder<'_>,
        budget: &mut PlanarRepackBudget,
    ) -> Result<(), GpuError> {
        self.input_mix_up_planar =
            repack_affine_to_planar_private(device, encoder, &self.input_mix_up, budget)?;
        match &self.layout {
            HcGpuLayout::Separate { down, inject } => {
                self.down_and_inject_planar =
                    repack_affine_to_planar_private(device, encoder, down, budget)?;
                self.inject_planar =
                    repack_affine_to_planar_private(device, encoder, inject, budget)?;
            }
            HcGpuLayout::Folded { down_and_inject } => {
                self.down_and_inject_planar =
                    repack_affine_to_planar_private(device, encoder, down_and_inject, budget)?;
                self.inject_planar = None;
            }
            HcGpuLayout::MixOnly { down } => {
                self.down_and_inject_planar =
                    repack_affine_to_planar_private(device, encoder, down, budget)?;
                self.inject_planar = None;
            }
        }
        Ok(())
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
    pub down_split_counters: Buffer,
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
            .max(
                8 * max_tokens.min(32)
                    * (hc_lowrank + hc_count).next_multiple_of(32)
                    * size_of::<f32>(),
            );
        let down_split_counters_bytes =
            q8_planar_hc_down_r8_sk8_counters_bytes(hc_lowrank, hc_count).max(64);

        let normed_bytes = (max_tokens * hc_hidden * size_of::<f32>())
            .max(padded_rows * hc_hidden * size_of::<u16>());
        let down_act_bytes = (max_tokens * hc_lowrank * size_of::<f32>())
            .max(padded_rows * hc_lowrank * size_of::<u16>());

        Ok(Self {
            normed: device.buffer(normed_bytes)?,
            down_raw: device.buffer(down_raw_bytes)?,
            down_split_counters: device.buffer_from_bytes(&vec![0u8; down_split_counters_bytes])?,
            down_act: device.buffer(down_act_bytes)?,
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

fn weight_supports_hc_bf16(
    weight: &GpuLinearWeight,
    planar: Option<&PlanarAffineWeight>,
    tokens: usize,
    prefer_w8a8: bool,
    has_w4a8_scratch: bool,
    encoder: &Encoder<'_>,
) -> bool {
    if planar.is_some() {
        return true;
    }
    match weight {
        GpuLinearWeight::Bf16 { in_features, .. } => {
            in_features.is_multiple_of(16) && encoder.supports_bf16_tensor_matmul()
        }
        GpuLinearWeight::AffineG64(aff) => {
            let dev = encoder.device();
            aff.bits == QuantBits::Q8
                && prefer_w8a8
                && has_w4a8_scratch
                && tokens > 32
                && aff.in_features.is_multiple_of(64)
                && encoder.supports_w4a8_mxu()
                && dev
                    .max_threads_per_threadgroup(Q8_MATMUL_TENSOR_W8A8_KERNEL)
                    .is_some()
                && dev
                    .max_threads_per_threadgroup(Q8_MATMUL_TENSOR_W8A8_BF16_KERNEL)
                    .is_some()
                && dev
                    .max_threads_per_threadgroup(Q8_MATMUL_TENSOR_W8A8_BF16_M64_KERNEL)
                    .is_some()
        }
        GpuLinearWeight::PlanarBf16(w) => {
            w.in_features.is_multiple_of(64) && encoder.supports_w4a8_mxu()
        }
        GpuLinearWeight::MxuQ4(_) | GpuLinearWeight::Ggml { .. } | GpuLinearWeight::F32 { .. } => {
            false
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_hc_bf16_linear(
    encoder: &Encoder<'_>,
    weight: &GpuLinearWeight,
    planar: Option<&PlanarAffineWeight>,
    x_bf16: &RawBf16Act,
    out: &Buffer,
    prefer_bf16_out: bool,
    prefer_w8a8: bool,
    w4a8_scratch: Option<(&Buffer, &Buffer)>,
) -> Result<bool, GpuError> {
    let rows = x_bf16.rows();
    let scratch = LinearScratch::new()
        .with_w4a8_codes(w4a8_scratch.map(|(c, _)| c))
        .with_mxu_or_w4a8_scales(w4a8_scratch.map(|(_, s)| s));

    if let Some(pl) = planar {
        let (out_features, in_features) = pl.shape();
        let output_format = if prefer_bf16_out {
            OutputFormat::Bf16
        } else {
            OutputFormat::F32
        };
        let linear_w = match pl {
            PlanarAffineWeight::Q6(w) => LinearWeight::Q6G64Planar(w),
            PlanarAffineWeight::Q8(w) => LinearWeight::Q8G64Planar(w),
            PlanarAffineWeight::Bf16(w) => LinearWeight::Bf16Planar(w),
        };
        let params = LinearParams {
            rows,
            out_features,
            in_features,
            output_format,
            prefer_w4a8: prefer_w8a8 && w4a8_scratch.is_some(),
        };
        let _ = encode_linear_typed(
            encoder,
            params,
            LinearInput::RawBf16(x_bf16.clone()),
            linear_w,
            out,
            scratch,
        )?;
        return Ok(prefer_bf16_out);
    }

    match weight {
        GpuLinearWeight::AffineG64(aff) if aff.bits == QuantBits::Q8 => {
            let output_format = if prefer_bf16_out {
                OutputFormat::Bf16
            } else {
                OutputFormat::F32
            };
            let params = LinearParams {
                rows,
                out_features: aff.out_features,
                in_features: aff.in_features,
                output_format,
                prefer_w4a8: true,
            };
            let _ = encode_linear_typed(
                encoder,
                params,
                LinearInput::RawBf16(x_bf16.clone()),
                LinearWeight::Q8G64 {
                    packed: &aff.weight,
                    scales: &aff.scales,
                    biases: &aff.biases,
                },
                out,
                scratch,
            )?;
            Ok(prefer_bf16_out)
        }
        GpuLinearWeight::PlanarBf16(w) => {
            let output_format = if prefer_bf16_out {
                OutputFormat::Bf16
            } else {
                OutputFormat::F32
            };
            let params = LinearParams {
                rows,
                out_features: w.out_features,
                in_features: w.in_features,
                output_format,
                prefer_w4a8: false,
            };
            let _ = encode_linear_typed(
                encoder,
                params,
                LinearInput::RawBf16(x_bf16.clone()),
                LinearWeight::Bf16Planar(w),
                out,
                scratch,
            )?;
            Ok(prefer_bf16_out)
        }
        GpuLinearWeight::Bf16 {
            out_features,
            in_features,
            weight: w_buf,
        } => {
            if prefer_bf16_out
                && in_features.is_multiple_of(64)
                && encoder.supports_w4a8_mxu()
                && encoder
                    .device()
                    .max_threads_per_threadgroup(PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL)
                    .is_some()
            {
                let leg = PlanarSiblingLeg::contiguous(
                    PlanarSiblingWeight::DenseBf16 {
                        weight: w_buf,
                        out_features: *out_features,
                        in_features: *in_features,
                    },
                    out,
                );
                let _ = encode_planar_siblings_bf16a_typed(encoder, x_bf16, &[leg], true)?;
                return Ok(true);
            }
            let _ = encode_linear_typed(
                encoder,
                LinearParams::f32_out(rows, *out_features, *in_features),
                LinearInput::RawBf16(x_bf16.clone()),
                LinearWeight::Bf16 { weight: w_buf },
                out,
                scratch,
            )?;
            Ok(false)
        }
        other => Err(GpuError::Encode(format!(
            "encode_hc_bf16_linear unsupported weight variant {:?}",
            other.shape()
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_hc_mix_bf16_prefill(
    encoder: &Encoder<'_>,
    weights: &HcGpuWeights,
    tokens: usize,
    hyper_in: &Buffer,
    mixed_out: &Buffer,
    inject_w_out: Option<&Buffer>,
    scratch: &HcGpuScratch,
    normed_ready: bool,
    norm_bf16_in: Option<RawBf16Act>,
    prefer_w8a8: bool,
    w4a8_scratch: Option<(&Buffer, &Buffer)>,
    mixed_bf16_out: Option<(&Buffer, bool)>,
) -> Result<Option<StagedAct>, HcError> {
    let hc_hidden = weights.hc_hidden_size();
    let padded_rows = tokens.div_ceil(64) * 64;
    let inv_scale = 1.0f32 / (weights.hc_count as f32);

    let norm_bf16 = match norm_bf16_in {
        Some(act)
            if normed_ready
                && act.rows() == tokens
                && act.cols() == hc_hidden
                && act.zero_padded_rows() >= padded_rows =>
        {
            act
        }
        _ => {
            let norm_shape = GroupedRmsNormShape::new(
                tokens,
                weights.hc_count,
                weights.hidden_size,
                weights.rms_norm_eps,
            )?;
            encode_grouped_rmsnorm_bf16_into(
                encoder,
                norm_shape,
                padded_rows,
                hyper_in,
                &weights.hc_norm_one_centered,
                &scratch.normed,
            )?
        }
    };

    let down_bf16 = match &weights.layout {
        HcGpuLayout::Separate { down, inject } => {
            let inject_dst = inject_w_out.ok_or_else(|| HcError::InvalidShape {
                context: "encode_hc_mix_bf16_prefill",
                detail: "Separate HC layout requires inject_w_out buffer".to_owned(),
            })?;
            let mut did_sibling = false;
            let mut down_is_bf16 = false;
            if (!prefer_w8a8 || tokens <= 32 || w4a8_scratch.is_none())
                && encoder.supports_w4a8_mxu()
                && encoder
                    .device()
                    .max_threads_per_threadgroup(PLANAR_SIBLING_MATMUL_TENSOR_BF16A_BF16_M64_KERNEL)
                    .is_some()
            {
                if let (Some(w_down), Some(w_inj)) = (
                    as_planar_sibling_weight(down, weights.down_and_inject_planar.as_ref()),
                    as_planar_sibling_weight(inject, weights.inject_planar.as_ref()),
                ) {
                    let legs = [
                        PlanarSiblingLeg::contiguous(w_down, &scratch.down_raw),
                        PlanarSiblingLeg::contiguous(w_inj, &scratch.inject_raw),
                    ];
                    let _ = encode_planar_siblings_bf16a_typed(encoder, &norm_bf16, &legs, false)?;
                    did_sibling = true;
                }
            }
            if !did_sibling && prefer_w8a8 && tokens > 32 {
                if let (
                    Some((codes, scales)),
                    Some(PlanarAffineWeight::Q8(d8)),
                    Some(PlanarAffineWeight::Q8(i8w)),
                ) = (
                    w4a8_scratch,
                    weights.down_and_inject_planar.as_ref(),
                    weights.inject_planar.as_ref(),
                ) {
                    let i8_act = encode_bf16_to_i8_g64_typed(encoder, &norm_bf16, codes, scales)?;
                    let lscratch = LinearScratch::new()
                        .with_w4a8_codes(Some(codes))
                        .with_mxu_or_w4a8_scales(Some(scales));
                    let _ = encode_linear_typed(
                        encoder,
                        LinearParams {
                            rows: tokens,
                            out_features: d8.out_features,
                            in_features: d8.in_features,
                            output_format: OutputFormat::Bf16,
                            prefer_w4a8: true,
                        },
                        LinearInput::W4A8Int8(i8_act.clone()),
                        LinearWeight::Q8G64Planar(d8),
                        &scratch.down_raw,
                        lscratch,
                    )?;
                    let _ = encode_linear_typed(
                        encoder,
                        LinearParams {
                            rows: tokens,
                            out_features: i8w.out_features,
                            in_features: i8w.in_features,
                            output_format: OutputFormat::F32,
                            prefer_w4a8: true,
                        },
                        LinearInput::W4A8Int8(i8_act),
                        LinearWeight::Q8G64Planar(i8w),
                        &scratch.inject_raw,
                        lscratch,
                    )?;
                    down_is_bf16 = true;
                    did_sibling = true;
                }
            }
            if !did_sibling {
                down_is_bf16 = encode_hc_bf16_linear(
                    encoder,
                    down,
                    weights.down_and_inject_planar.as_ref(),
                    &norm_bf16,
                    &scratch.down_raw,
                    true,
                    prefer_w8a8,
                    w4a8_scratch,
                )?;
                let _ = encode_hc_bf16_linear(
                    encoder,
                    inject,
                    weights.inject_planar.as_ref(),
                    &norm_bf16,
                    &scratch.inject_raw,
                    false,
                    prefer_w8a8,
                    w4a8_scratch,
                )?;
            }
            let inj_shape = StridedUnaryScaleShape::new(
                tokens,
                weights.hc_count,
                weights.hc_count,
                0,
                inv_scale,
            )?;
            encode_hc_inject_gate(encoder, inj_shape, &scratch.inject_raw, inject_dst)?;
            encode_hc_split_silu_inject_to_bf16_into(
                encoder,
                tokens,
                padded_rows,
                weights.hc_lowrank,
                0,
                weights.hc_lowrank,
                inv_scale,
                down_is_bf16,
                &scratch.down_raw,
                &scratch.down_act,
                None,
            )?
        }
        HcGpuLayout::Folded { down_and_inject } => {
            let inject_dst = inject_w_out.ok_or_else(|| HcError::InvalidShape {
                context: "encode_hc_mix_bf16_prefill",
                detail: "Folded HC layout requires inject_w_out buffer".to_owned(),
            })?;
            let down_is_bf16 = encode_hc_bf16_linear(
                encoder,
                down_and_inject,
                weights.down_and_inject_planar.as_ref(),
                &norm_bf16,
                &scratch.down_raw,
                true,
                prefer_w8a8,
                w4a8_scratch,
            )?;
            let stride = weights.hc_lowrank + weights.hc_count;
            encode_hc_split_silu_inject_to_bf16_into(
                encoder,
                tokens,
                padded_rows,
                weights.hc_lowrank,
                weights.hc_count,
                stride,
                inv_scale,
                down_is_bf16,
                &scratch.down_raw,
                &scratch.down_act,
                Some(inject_dst),
            )?
        }
        HcGpuLayout::MixOnly { down } => {
            if inject_w_out.is_some() {
                return Err(HcError::InvalidShape {
                    context: "encode_hc_mix_bf16_prefill",
                    detail: "MixOnly HC layout must not receive inject_w_out".to_owned(),
                });
            }
            let down_is_bf16 = encode_hc_bf16_linear(
                encoder,
                down,
                weights.down_and_inject_planar.as_ref(),
                &norm_bf16,
                &scratch.down_raw,
                true,
                prefer_w8a8,
                w4a8_scratch,
            )?;
            encode_hc_split_silu_inject_to_bf16_into(
                encoder,
                tokens,
                padded_rows,
                weights.hc_lowrank,
                0,
                weights.hc_lowrank,
                inv_scale,
                down_is_bf16,
                &scratch.down_raw,
                &scratch.down_act,
                None,
            )?
        }
    };

    let up_is_bf16 = encode_hc_bf16_linear(
        encoder,
        &weights.input_mix_up,
        weights.input_mix_up_planar.as_ref(),
        &down_bf16,
        &scratch.up_raw,
        true,
        prefer_w8a8,
        w4a8_scratch,
    )?;

    let mix_shape = HcGatedMixShape::new(tokens, weights.hc_count, weights.hidden_size)?;
    let (mixed_bf16_buf, write_f32) = match mixed_bf16_out {
        Some((dst, want_f32)) => (dst, want_f32),
        None => (&scratch.linear_activation, true),
    };
    let mixed_bf16_act = encode_hc_gated_mix_bf16_into(
        encoder,
        mix_shape,
        padded_rows,
        up_is_bf16,
        &norm_bf16,
        &scratch.up_raw,
        mixed_bf16_buf,
        write_f32.then_some(mixed_out),
    )?;
    Ok(Some(StagedAct::RawBf16(mixed_bf16_act)))
}

/// Extended [`encode_hc_mix`] supporting pre-computed `scratch.normed`
/// (`normed_ready = true`), pre-staged typed FP16/BF16 activations (`norm_f16`),
/// optional W4A8/W8A8 scratch buffers, and optional fused `(mixed_half, mixed_scales)` output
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
    encode_hc_mix_prefill_with_options(
        encoder,
        weights,
        tokens,
        hyper_in,
        mixed_out,
        inject_w_out,
        scratch,
        normed_ready,
        norm_f16,
        false,
        w4a8_scratch,
        mixed_f16_out,
        None,
    )
}

/// Full prefill-capable [`encode_hc_mix`] supporting the BF16 inter-op activation
/// pipeline (`RawBf16Act` in `scratch.normed`, `scratch.down_act`, and `mixed_bf16_out`)
/// alongside planar `Q6`/`Q8` and `W8A8` TensorOps prefill.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_mix_prefill_with_options(
    encoder: &Encoder<'_>,
    weights: &HcGpuWeights,
    tokens: usize,
    hyper_in: &Buffer,
    mixed_out: &Buffer,
    inject_w_out: Option<&Buffer>,
    scratch: &HcGpuScratch,
    normed_ready: bool,
    norm_f16: Option<StagedAct>,
    prefer_w8a8: bool,
    w4a8_scratch: Option<(&Buffer, &Buffer)>,
    mixed_f16_out: Option<(&Buffer, &Buffer)>,
    mixed_bf16_out: Option<(&Buffer, bool)>,
) -> Result<Option<StagedAct>, HcError> {
    encode_hc_mix_prefill_with_options_and_w_tiled(
        encoder,
        weights,
        tokens,
        hyper_in,
        mixed_out,
        inject_w_out,
        scratch,
        normed_ready,
        norm_f16,
        prefer_w8a8,
        w4a8_scratch,
        mixed_f16_out,
        mixed_bf16_out,
        None,
    )
}

/// Like [`encode_hc_mix_prefill_with_options`], threading an optional shared Apple8
/// `w_tiled` FP16 dequantization scratch buffer (`<= GGML_MAX_PANEL_BYTES`) into
/// GGML HC linear projections.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_mix_prefill_with_options_and_w_tiled(
    encoder: &Encoder<'_>,
    weights: &HcGpuWeights,
    tokens: usize,
    hyper_in: &Buffer,
    mixed_out: &Buffer,
    inject_w_out: Option<&Buffer>,
    scratch: &HcGpuScratch,
    normed_ready: bool,
    norm_f16: Option<StagedAct>,
    prefer_w8a8: bool,
    w4a8_scratch: Option<(&Buffer, &Buffer)>,
    mixed_f16_out: Option<(&Buffer, &Buffer)>,
    mixed_bf16_out: Option<(&Buffer, bool)>,
    w_tiled_scratch: Option<&Buffer>,
) -> Result<Option<StagedAct>, HcError> {
    let want_bf16_prefill = match &norm_f16 {
        Some(StagedAct::RawBf16(_)) => true,
        _ => {
            !normed_ready
                && mixed_bf16_out.is_some()
                && weights.supports_bf16_prefill(
                    tokens,
                    prefer_w8a8,
                    w4a8_scratch.is_some(),
                    encoder,
                )
        }
    };
    if want_bf16_prefill {
        let norm_bf16_in = norm_f16.and_then(StagedAct::into_raw_bf16);
        return encode_hc_mix_bf16_prefill(
            encoder,
            weights,
            tokens,
            hyper_in,
            mixed_out,
            inject_w_out,
            scratch,
            normed_ready,
            norm_bf16_in,
            prefer_w8a8,
            w4a8_scratch,
            mixed_bf16_out,
        );
    }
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

    // Fast Path 1b: Single-token (`tokens == 1`) coalesced `hc_down_inject_q8_g64_r1_f32`
    // + `hc_up_gated_mix_q8_g64_r1_f32` (`Folded` Q8, `Separate` Q8 + BF16, and `MixOnly` Q8).
    if tokens == 1
        && hc_hidden.is_multiple_of(64)
        && scratch.normed.gpu_address().is_multiple_of(16)
        && encoder
            .device()
            .max_threads_per_threadgroup(HC_DOWN_INJECT_Q8_G64_R1_KERNEL)
            .is_some()
    {
        let did_fused_down = match &weights.layout {
            HcGpuLayout::Folded { down_and_inject } => {
                if let Some((out_f, in_f, wp, ws, wb)) = as_q8g64_slices(down_and_inject) {
                    if out_f == weights.hc_lowrank + weights.hc_count
                        && in_f == hc_hidden
                        && wp.gpu_address().is_multiple_of(8)
                    {
                        let inject_dst = inject_w_out.ok_or_else(|| HcError::InvalidShape {
                            context: "encode_hc_mix",
                            detail: "Folded HC layout requires inject_w_out buffer".to_owned(),
                        })?;
                        encode_hc_down_inject_q8_g64_r1(
                            encoder,
                            weights.hc_lowrank,
                            weights.hc_count,
                            hc_hidden,
                            inv_scale,
                            &scratch.normed,
                            wp,
                            ws,
                            wb,
                            None,
                            &scratch.down_act,
                            Some(inject_dst),
                        )?;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            HcGpuLayout::Separate { down, inject } => {
                if let (
                    Some((down_out_f, down_in_f, wp, ws, wb)),
                    GpuLinearWeight::Bf16 {
                        weight: inj_bf16,
                        out_features: inj_out_f,
                        in_features: inj_in_f,
                    },
                ) = (as_q8g64_slices(down), inject)
                {
                    if down_out_f == weights.hc_lowrank
                        && down_in_f == hc_hidden
                        && *inj_out_f == weights.hc_count
                        && *inj_in_f == hc_hidden
                        && wp.gpu_address().is_multiple_of(8)
                        && inj_bf16.gpu_address().is_multiple_of(8)
                    {
                        let inject_dst = inject_w_out.ok_or_else(|| HcError::InvalidShape {
                            context: "encode_hc_mix",
                            detail: "Separate HC layout requires inject_w_out buffer".to_owned(),
                        })?;
                        encode_hc_down_inject_q8_g64_r1(
                            encoder,
                            weights.hc_lowrank,
                            weights.hc_count,
                            hc_hidden,
                            inv_scale,
                            &scratch.normed,
                            wp,
                            ws,
                            wb,
                            Some(inj_bf16),
                            &scratch.down_act,
                            Some(inject_dst),
                        )?;
                        true
                    } else {
                        false
                    }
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
                if let Some((out_f, in_f, wp, ws, wb)) = as_q8g64_slices(down) {
                    if out_f == weights.hc_lowrank
                        && in_f == hc_hidden
                        && wp.gpu_address().is_multiple_of(8)
                    {
                        encode_hc_down_inject_q8_g64_r1(
                            encoder,
                            weights.hc_lowrank,
                            0,
                            hc_hidden,
                            inv_scale,
                            &scratch.normed,
                            wp,
                            ws,
                            wb,
                            None,
                            &scratch.down_act,
                            None,
                        )?;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
        };
        if did_fused_down {
            if weights.hc_count <= 8
                && weights.hc_lowrank.is_multiple_of(64)
                && scratch.down_act.gpu_address().is_multiple_of(16)
                && encoder
                    .device()
                    .max_threads_per_threadgroup(HC_UP_GATED_MIX_Q8_G64_R1_KERNEL)
                    .is_some()
            {
                if let Some((up_out_f, up_in_f, wp, ws, wb)) =
                    as_q8g64_slices(&weights.input_mix_up)
                {
                    if up_out_f == hc_hidden
                        && up_in_f == weights.hc_lowrank
                        && wp.gpu_address().is_multiple_of(8)
                    {
                        let fused_shape = HcUpGatedMixQ8Shape::new(
                            weights.hc_count,
                            weights.hidden_size,
                            weights.hc_lowrank,
                        )?;
                        encode_hc_up_gated_mix_q8_g64_r1(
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

    // Fast Path 2a': Multi-token (`tokens in 2..=8`) Apple10 planar `Q8G64` `_r8` (`256` threads,
    // `8.0 KiB` TG SRAM -> single-wave `36` TGs on 40c) fused down+SiLU+inject
    // (`q8_planar_hc_down_silu_inject_tensor_r8_sk8`, `K_SPLITS = 4 x SK = 8` atomic last-arrival
    // epilogue eliminating `hc_split_silu_inject_to_f16` dispatches) + fused 4-stream planar
    // `hc_up_gated_mix_planar_q8_r8` (`4` parallel streams x `SK = 2`, 1 barrier) reading
    // `norm_half` directly.
    if weights.supports_planar_q8_r8_fast_path(tokens, encoder) {
        if let (Some(PlanarAffineWeight::Q8(up_p)), Some(PlanarAffineWeight::Q8(down_p))) = (
            weights.input_mix_up_planar.as_ref(),
            weights.down_and_inject_planar.as_ref(),
        ) {
            let (inj_streams, _) = weights.planar_q8_r8_inj_streams();
            let down_spec = match &weights.layout {
                HcGpuLayout::Folded { .. } => {
                    let dst = inject_w_out.ok_or_else(|| HcError::InvalidShape {
                        context: "encode_hc_mix",
                        detail: "Folded HC layout requires inject_w_out buffer".to_owned(),
                    })?;
                    Some((inj_streams, Some(dst), None))
                }
                HcGpuLayout::MixOnly { .. } => {
                    if inject_w_out.is_some() {
                        return Err(HcError::InvalidShape {
                            context: "encode_hc_mix",
                            detail: "MixOnly HC layout must not receive inject_w_out".to_owned(),
                        });
                    }
                    Some((inj_streams, None, None))
                }
                HcGpuLayout::Separate {
                    inject:
                        inject_w @ GpuLinearWeight::Bf16 {
                            weight: inj_w,
                            out_features: inj_out,
                            in_features: inj_in,
                        },
                    ..
                } if *inj_out == weights.hc_count && *inj_in == hc_hidden => {
                    let dst = inject_w_out.ok_or_else(|| HcError::InvalidShape {
                        context: "encode_hc_mix",
                        detail: "Separate HC layout requires inject_w_out buffer".to_owned(),
                    })?;
                    Some((
                        inj_streams,
                        None,
                        Some((inject_w, inj_w, *inj_out, *inj_in, dst)),
                    ))
                }
                _ => None,
            };
            if let Some((inj_streams, inj_dst, sep_bf16_inject)) = down_spec {
                if weights.planar_q8_r8_scratch_fits(tokens, inj_streams, scratch) {
                    let norm_raw = match norm_f16 {
                        Some(StagedAct::RawF16(act))
                            if normed_ready && act.rows() == tokens && act.cols() == hc_hidden =>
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
                    let down_raw = encode_q8_planar_hc_down_silu_inject_tensor_r8_sk8_typed(
                        encoder,
                        weights.hc_lowrank,
                        inj_streams,
                        inv_scale,
                        &norm_raw,
                        down_p,
                        &scratch.down_raw,
                        &scratch.down_split_counters,
                        &scratch.down_act,
                        inj_dst,
                    )?;
                    let mixed_half = mixed_f16_out.map(|(mh, _)| mh);
                    let mixed_act = encode_hc_up_gated_mix_planar_q8_r8_typed(
                        encoder,
                        weights.hidden_size,
                        inv_scale,
                        &down_raw,
                        up_p,
                        &norm_raw,
                        mixed_out,
                        mixed_half,
                    )?;
                    if let Some((inject_w, inj_w, inj_out, inj_in, sep_inj_dst)) = sep_bf16_inject {
                        if encoder.supports_bf16_splitk()
                            && hc_hidden.is_multiple_of(4)
                            && scratch.down_raw.len()
                                >= bf16_matmul_splitk_partials_bytes(tokens, inj_out, inj_in)
                            && scratch.normed.gpu_address().is_multiple_of(16)
                            && inj_w.gpu_address().is_multiple_of(8)
                        {
                            encode_bf16_matmul_splitk(
                                encoder,
                                tokens,
                                inj_out,
                                inj_in,
                                &scratch.normed,
                                inj_w,
                                &scratch.down_raw,
                                &scratch.inject_raw,
                                inj_out,
                            )?;
                        } else {
                            encode_gpu_linear_ext(
                                encoder,
                                tokens,
                                inject_w,
                                &scratch.normed,
                                &scratch.inject_raw,
                                Some(&scratch.down_raw),
                                rs_scratch,
                                w4a8_scratch,
                            )?;
                        }
                        let inj_shape = StridedUnaryScaleShape::new(
                            tokens,
                            weights.hc_count,
                            weights.hc_count,
                            0,
                            inv_scale,
                        )?;
                        encode_hc_inject_gate(
                            encoder,
                            inj_shape,
                            &scratch.inject_raw,
                            sep_inj_dst,
                        )?;
                    }
                    return Ok(mixed_act.map(StagedAct::RawF16));
                }
            }
        }
    }

    // Fast Path 2b: Multi-token (`tokens in 2..=32`) Apple10 `Q8G64` 2D Split-K down +
    // fused 4-stream `hc_up_gated_mix_q8_g64_{m16,r32}` -> FP32 `mixed_out` + contiguous raw FP16.
    let is_r32_splitk = tokens > 16;
    let down_part_ok = if is_r32_splitk {
        encoder
            .device()
            .max_threads_per_threadgroup(Q8_MATMUL_SG_TENSOR_R32_SK8_PART_KERNEL)
            .is_some()
    } else {
        encoder
            .device()
            .max_threads_per_threadgroup(Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL)
            .is_some()
    };
    let up_mix_ok = if is_r32_splitk {
        encoder
            .device()
            .max_threads_per_threadgroup(HC_UP_GATED_MIX_Q8_G64_R32_KERNEL)
            .is_some()
    } else {
        encoder
            .device()
            .max_threads_per_threadgroup(HC_UP_GATED_MIX_Q8_G64_M16_KERNEL)
            .is_some()
    };
    if (2..=32).contains(&tokens)
        && weights.hc_count == 4
        && weights.hidden_size.is_multiple_of(64)
        && weights.hc_lowrank.is_multiple_of(64)
        && hc_hidden >= 2048
        && down_part_ok
        && encoder
            .device()
            .max_threads_per_threadgroup(HC_SPLIT_SILU_INJECT_TO_F16_KERNEL)
            .is_some()
        && up_mix_ok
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
                            None,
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
                        Some((down_q8, 0usize, weights.hc_lowrank, None, None))
                    }
                    HcGpuLayout::Separate {
                        down: GpuLinearWeight::AffineG64(down_q8),
                        inject:
                            inject_w @ GpuLinearWeight::Bf16 {
                                weight: inj_w,
                                out_features: inj_out,
                                in_features: inj_in,
                            },
                    } if down_q8.bits == QuantBits::Q8
                        && *inj_out == weights.hc_count
                        && *inj_in == hc_hidden =>
                    {
                        let dst = inject_w_out.ok_or_else(|| HcError::InvalidShape {
                            context: "encode_hc_mix",
                            detail: "Separate HC layout requires inject_w_out buffer".to_owned(),
                        })?;
                        Some((
                            down_q8,
                            0usize,
                            weights.hc_lowrank,
                            None,
                            Some((inject_w, inj_w, *inj_out, *inj_in, dst)),
                        ))
                    }
                    _ => None,
                };
                if let Some((down_q8, inj_streams, stride, inj_dst, sep_bf16_inject)) = down_q8_spec
                {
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
                        if is_r32_splitk {
                            encode_q8_matmul_sg_tensor_r32_sk8_part_typed(
                                encoder,
                                down_q8.out_features,
                                stride,
                                &norm_raw,
                                &down_q8.weight,
                                &down_q8.scales,
                                &down_q8.biases,
                                &scratch.down_raw,
                            )?;
                        } else {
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
                        }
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
                        let mixed_act = if is_r32_splitk {
                            encode_hc_up_gated_mix_q8_g64_r32_typed(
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
                            )?
                        } else {
                            encode_hc_up_gated_mix_q8_g64_m16_typed(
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
                            )?
                        };
                        if let Some((inject_w, inj_w, inj_out, inj_in, sep_inj_dst)) =
                            sep_bf16_inject
                        {
                            // `scratch.down_raw` is dead after `hc_split_silu_inject_to_f16`;
                            // reuse it for Split-K BF16 partials (sequentially after
                            // `hc_up_gated_mix` so `partial -> reduce -> hc_inject_gate` stays
                            // strictly race-free).
                            if encoder.supports_bf16_splitk()
                                && hc_hidden.is_multiple_of(4)
                                && scratch.down_raw.len()
                                    >= bf16_matmul_splitk_partials_bytes(tokens, inj_out, inj_in)
                                && scratch.normed.gpu_address().is_multiple_of(16)
                                && inj_w.gpu_address().is_multiple_of(8)
                            {
                                encode_bf16_matmul_splitk(
                                    encoder,
                                    tokens,
                                    inj_out,
                                    inj_in,
                                    &scratch.normed,
                                    inj_w,
                                    &scratch.down_raw,
                                    &scratch.inject_raw,
                                    inj_out,
                                )?;
                            } else {
                                encode_gpu_linear_ext(
                                    encoder,
                                    tokens,
                                    inject_w,
                                    &scratch.normed,
                                    &scratch.inject_raw,
                                    Some(&scratch.down_raw),
                                    rs_scratch,
                                    w4a8_scratch,
                                )?;
                            }
                            let inj_shape = StridedUnaryScaleShape::new(
                                tokens,
                                weights.hc_count,
                                weights.hc_count,
                                0,
                                inv_scale,
                            )?;
                            encode_hc_inject_gate(
                                encoder,
                                inj_shape,
                                &scratch.inject_raw,
                                sep_inj_dst,
                            )?;
                        }
                        return Ok(mixed_act.map(StagedAct::RawF16));
                    }
                }
            }
        }
    }

    // Fast Path 2c (Prefill `tokens > 16`, `Q8G64` HC): run `down_q8` via `q8_matmul_tensor`,
    // fuse `split + SiLU + inject -> raw FP16` (`k_splits = 1`), then fuse `up_q8 + sigmoid gated
    // mix` (`hc_up_gated_mix_q8_g64_r32` for `17..=32`, `_m16` otherwise), eliminating
    // `[tokens, 4*hidden]` FP32 `up_gate` DRAM round-trips and standalone `hc_gated_mix_vec4_f32`
    // (`~23 ms` per 1.7K prefill chunk).
    let has_r32_up = (17..=32).contains(&tokens)
        && encoder
            .device()
            .max_threads_per_threadgroup(HC_UP_GATED_MIX_Q8_G64_R32_KERNEL)
            .is_some();
    if tokens > 16
        && weights.hc_count == 4
        && weights.hidden_size.is_multiple_of(64)
        && weights.hc_lowrank.is_multiple_of(64)
        && encoder
            .device()
            .max_threads_per_threadgroup(HC_SPLIT_SILU_INJECT_TO_F16_KERNEL)
            .is_some()
        && (has_r32_up
            || encoder
                .device()
                .max_threads_per_threadgroup(HC_UP_GATED_MIX_Q8_G64_M16_KERNEL)
                .is_some())
    {
        if let GpuLinearWeight::AffineG64(up_q8) = &weights.input_mix_up {
            if up_q8.bits == QuantBits::Q8
                && scratch.linear_activation.len() >= tokens * weights.hc_lowrank * size_of::<u16>()
            {
                let down_q8_spec = match &weights.layout {
                    HcGpuLayout::Folded {
                        down_and_inject: down_w @ GpuLinearWeight::AffineG64(down_q8),
                    } if down_q8.bits == QuantBits::Q8 => {
                        let dst = inject_w_out.ok_or_else(|| HcError::InvalidShape {
                            context: "encode_hc_mix",
                            detail: "Folded HC layout requires inject_w_out buffer".to_owned(),
                        })?;
                        Some((
                            down_w,
                            down_q8,
                            weights.hc_count,
                            weights.hc_lowrank + weights.hc_count,
                            Some(dst),
                            None,
                        ))
                    }
                    HcGpuLayout::MixOnly {
                        down: down_w @ GpuLinearWeight::AffineG64(down_q8),
                    } if down_q8.bits == QuantBits::Q8 => {
                        if inject_w_out.is_some() {
                            return Err(HcError::InvalidShape {
                                context: "encode_hc_mix",
                                detail: "MixOnly HC layout must not receive inject_w_out"
                                    .to_owned(),
                            });
                        }
                        Some((down_w, down_q8, 0usize, weights.hc_lowrank, None, None))
                    }
                    HcGpuLayout::Separate {
                        down: down_w @ GpuLinearWeight::AffineG64(down_q8),
                        inject:
                            inject_w @ GpuLinearWeight::Bf16 {
                                out_features: inj_out,
                                in_features: inj_in,
                                ..
                            },
                    } if (tokens <= 32 || weights.input_mix_up_planar.is_none())
                        && down_q8.bits == QuantBits::Q8
                        && *inj_out == weights.hc_count
                        && *inj_in == hc_hidden =>
                    {
                        let dst = inject_w_out.ok_or_else(|| HcError::InvalidShape {
                            context: "encode_hc_mix",
                            detail: "Separate HC layout requires inject_w_out buffer".to_owned(),
                        })?;
                        Some((
                            down_w,
                            down_q8,
                            0usize,
                            weights.hc_lowrank,
                            None,
                            Some((inject_w, dst)),
                        ))
                    }
                    _ => None,
                };
                if let Some((down_w, down_q8, inj_streams, stride, inj_dst, sep_bf16_inject)) =
                    down_q8_spec
                {
                    let keep_raw_f16 = tokens <= 32 || tokens == q4_tensor_padded_rows(tokens);
                    if let Some(StagedAct::RawF16(norm_raw)) = norm_f16.filter(|act| {
                        normed_ready
                            && matches!(
                                act,
                                StagedAct::RawF16(r)
                                    if r.rows() == tokens
                                        && r.cols() == hc_hidden
                                        && (tokens <= 32
                                            || r.zero_padded_rows()
                                                >= q4_tensor_padded_rows(tokens))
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
                    let mixed_half = if keep_raw_f16 {
                        mixed_f16_out.map(|(mh, _)| mh).filter(|mh| {
                            mh.len() >= tokens * weights.hidden_size * size_of::<u16>()
                        })
                    } else {
                        None
                    };
                    let mixed_act = if has_r32_up {
                        encode_hc_up_gated_mix_q8_g64_r32_typed(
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
                        )?
                    } else {
                        encode_hc_up_gated_mix_q8_g64_m16_typed(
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
                        )?
                    };
                    if let Some((inject_w, sep_inj_dst)) = sep_bf16_inject {
                        // `scratch.linear_activation` is dead after `hc_up_gated_mix_q8_g64_m16`;
                        // `mixed_out` and `mixed_f16_out` live in caller-owned buffers.
                        encode_gpu_linear_ext(
                            encoder,
                            tokens,
                            inject_w,
                            &scratch.normed,
                            &scratch.inject_raw,
                            Some(&scratch.linear_activation),
                            rs_scratch,
                            w4a8_scratch,
                        )?;
                        let inj_shape = StridedUnaryScaleShape::new(
                            tokens,
                            weights.hc_count,
                            weights.hc_count,
                            0,
                            inv_scale,
                        )?;
                        encode_hc_inject_gate(
                            encoder,
                            inj_shape,
                            &scratch.inject_raw,
                            sep_inj_dst,
                        )?;
                    }
                    return Ok(mixed_act.map(StagedAct::RawF16));
                }
            }
        }
    }

    // SLOW PATH (unfused general HC fallback): materializes `[tokens, 4*hidden]` FP32 `up_gate`
    // in DRAM and runs separate `down` + `split_silu_inject` + `up` + `hc_gated_mix` dispatches
    // without emitting fused raw-FP16 output for downstream linear consumers. Only intended for
    // non-`Q8` `Separate` / `BF16` / `Q5` / `Q6` HC weights or non-Apple10 hardware; Apple10
    // `MxuQ4` must hit Fast Path 2 (`hc_up_gated_mix_w4a16_mxu_m16`) and Apple10 `Q8G64`
    // (`Folded`, `MixOnly`, and `Separate { down: Q8G64, inject: Bf16 }`) must hit Fast Path 2b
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
                    encode_gpu_linear_pair_with_w_tiled(
                        encoder,
                        tokens,
                        &scratch.normed,
                        down,
                        &scratch.down_raw,
                        inject,
                        &scratch.inject_raw,
                        act_scratch,
                        rs_scratch,
                        w_tiled_scratch,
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
                encode_gpu_linear_pair_with_w_tiled(
                    encoder,
                    tokens,
                    &scratch.normed,
                    down,
                    &scratch.down_raw,
                    inject,
                    &scratch.inject_raw,
                    act_scratch,
                    rs_scratch,
                    w_tiled_scratch,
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
                    encode_gpu_linear_with_w_tiled(
                        encoder,
                        tokens,
                        down_and_inject,
                        &scratch.normed,
                        &scratch.down_raw,
                        act_scratch,
                        rs_scratch,
                        w4a8_scratch,
                        w_tiled_scratch,
                    )?;
                }
            } else {
                encode_gpu_linear_with_w_tiled(
                    encoder,
                    tokens,
                    down_and_inject,
                    &scratch.normed,
                    &scratch.down_raw,
                    act_scratch,
                    rs_scratch,
                    w4a8_scratch,
                    w_tiled_scratch,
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
                    encode_gpu_linear_with_w_tiled(
                        encoder,
                        tokens,
                        down,
                        &scratch.normed,
                        &scratch.down_raw,
                        act_scratch,
                        rs_scratch,
                        w4a8_scratch,
                        w_tiled_scratch,
                    )?;
                }
            } else {
                encode_gpu_linear_with_w_tiled(
                    encoder,
                    tokens,
                    down,
                    &scratch.normed,
                    &scratch.down_raw,
                    act_scratch,
                    rs_scratch,
                    w4a8_scratch,
                    w_tiled_scratch,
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

    // Single-token (`tokens == 1`) fused Q4G64/Q8G64 `input_mix_up + hc_gated_mix` fast path.
    if tokens == 1
        && weights.hc_count <= 8
        && weights.hc_lowrank.is_multiple_of(64)
        && scratch.down_act.gpu_address().is_multiple_of(16)
    {
        if encoder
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
        if encoder
            .device()
            .max_threads_per_threadgroup(HC_UP_GATED_MIX_Q8_G64_R1_KERNEL)
            .is_some()
        {
            if let Some((up_out_f, up_in_f, wp, ws, wb)) = as_q8g64_slices(&weights.input_mix_up) {
                if up_out_f == hc_hidden
                    && up_in_f == weights.hc_lowrank
                    && wp.gpu_address().is_multiple_of(8)
                {
                    let fused_shape = HcUpGatedMixQ8Shape::new(
                        weights.hc_count,
                        weights.hidden_size,
                        weights.hc_lowrank,
                    )?;
                    encode_hc_up_gated_mix_q8_g64_r1(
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

    encode_gpu_linear_with_w_tiled(
        encoder,
        tokens,
        &weights.input_mix_up,
        &scratch.down_act,
        &scratch.up_raw,
        act_scratch,
        rs_scratch,
        w4a8_scratch,
        w_tiled_scratch,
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
    /// Whether this HC block can execute its full prefill pipeline in BF16
    /// (`RawBf16Act` normed/down/mixed + planar `Q6`/`Q8`, `W8A8`, or `Bf16` TensorOps)
    /// without writing redundant FP32 `normed`.
    pub fn supports_bf16_prefill(
        &self,
        tokens: usize,
        prefer_w8a8: bool,
        has_w4a8_scratch: bool,
        encoder: &Encoder<'_>,
    ) -> bool {
        if tokens <= 16 {
            return false;
        }
        let dev = encoder.device();
        if dev
            .max_threads_per_threadgroup(HC_INJECT_SCALE_ADD_RMSNORM_BF16_KERNEL)
            .is_none()
            || dev
                .max_threads_per_threadgroup(GROUPED_RMSNORM_BF16_KERNEL)
                .is_none()
            || dev
                .max_threads_per_threadgroup(HC_SPLIT_SILU_INJECT_TO_BF16_KERNEL)
                .is_none()
            || dev
                .max_threads_per_threadgroup(HC_GATED_MIX_BF16_KERNEL)
                .is_none()
        {
            return false;
        }
        if !weight_supports_hc_bf16(
            &self.input_mix_up,
            self.input_mix_up_planar.as_ref(),
            tokens,
            prefer_w8a8,
            has_w4a8_scratch,
            encoder,
        ) {
            return false;
        }
        match &self.layout {
            HcGpuLayout::Separate { down, inject } => {
                weight_supports_hc_bf16(
                    down,
                    self.down_and_inject_planar.as_ref(),
                    tokens,
                    prefer_w8a8,
                    has_w4a8_scratch,
                    encoder,
                ) && weight_supports_hc_bf16(
                    inject,
                    self.inject_planar.as_ref(),
                    tokens,
                    prefer_w8a8,
                    has_w4a8_scratch,
                    encoder,
                )
            }
            HcGpuLayout::Folded { down_and_inject } => weight_supports_hc_bf16(
                down_and_inject,
                self.down_and_inject_planar.as_ref(),
                tokens,
                prefer_w8a8,
                has_w4a8_scratch,
                encoder,
            ),
            HcGpuLayout::MixOnly { down } => weight_supports_hc_bf16(
                down,
                self.down_and_inject_planar.as_ref(),
                tokens,
                prefer_w8a8,
                has_w4a8_scratch,
                encoder,
            ),
        }
    }

    /// Whether this HC block can run the Apple10 planar `Q8G64` `_r8` fused fast path
    /// (`q8_planar_hc_down_silu_inject_tensor_r8_sk8` + `hc_up_gated_mix_planar_q8_r8`,
    /// `tokens in 2..=8`, `256` threads, `8.0 KiB` TG SRAM).
    pub fn supports_planar_q8_r8_fast_path(&self, tokens: usize, encoder: &Encoder<'_>) -> bool {
        let hc_hidden = self.hc_hidden_size();
        (2..=8).contains(&tokens)
            && self.hc_count == 4
            && self.hidden_size.is_multiple_of(64)
            && self.hc_lowrank.is_multiple_of(64)
            && hc_hidden.is_multiple_of(64)
            && matches!(self.input_mix_up_planar, Some(PlanarAffineWeight::Q8(_)))
            && matches!(self.down_and_inject_planar, Some(PlanarAffineWeight::Q8(_)))
            && match &self.layout {
                HcGpuLayout::Folded { .. } | HcGpuLayout::MixOnly { .. } => true,
                HcGpuLayout::Separate {
                    inject:
                        GpuLinearWeight::Bf16 {
                            out_features,
                            in_features,
                            ..
                        },
                    ..
                } => *out_features == self.hc_count && *in_features == hc_hidden,
                _ => false,
            }
            && encoder
                .device()
                .max_threads_per_threadgroup(HC_UP_GATED_MIX_PLANAR_Q8_R8_KERNEL)
                .is_some_and(|t| t >= 256)
            && encoder
                .device()
                .max_threads_per_threadgroup(Q8_PLANAR_HC_DOWN_SILU_INJECT_TENSOR_R8_SK8_KERNEL)
                .is_some_and(|t| t >= 256)
    }

    /// Shared layout mapping for Fast Path 2a' (`q8_planar_hc_down_silu_inject_tensor_r8_sk8`).
    ///
    /// Returns `(inj_streams, needs_fp32_normed)`:
    /// - `Folded` folds `hc_count` inject streams into the planar `Q8` down kernel and consumes
    ///   only `norm_half` (`needs_fp32_normed = false`).
    /// - `MixOnly` has `0` inject streams and consumes only `norm_half` (`needs_fp32_normed = false`).
    /// - `Separate` runs planar `Q8` down with `0` fused inject streams, but its separate BF16
    ///   inject projection still reads FP32 `scratch.normed` (`needs_fp32_normed = true`), so
    ///   `preferred_norm_target` must decline `RawF16Only`.
    fn planar_q8_r8_inj_streams(&self) -> (usize, bool) {
        match &self.layout {
            HcGpuLayout::Folded { .. } => (self.hc_count, false),
            HcGpuLayout::MixOnly { .. } => (0usize, false),
            HcGpuLayout::Separate { .. } => (0usize, true),
        }
    }

    /// Whether `scratch` satisfies every buffer-size precondition required by
    /// Fast Path 2a' (`q8_planar_hc_down_silu_inject_tensor_r8_sk8`).
    fn planar_q8_r8_scratch_fits(
        &self,
        tokens: usize,
        inj_streams: usize,
        scratch: &HcGpuScratch,
    ) -> bool {
        let partials_need =
            q8_planar_hc_down_r8_sk8_partials_bytes(tokens, self.hc_lowrank, inj_streams);
        let counters_need = q8_planar_hc_down_r8_sk8_counters_bytes(self.hc_lowrank, inj_streams);
        let down_act_need = tokens * self.hc_lowrank * size_of::<u16>();
        scratch.down_raw.len() >= partials_need
            && scratch.down_split_counters.len() >= counters_need
            && scratch.down_act.len() >= down_act_need
    }

    /// Preferred pre-staged activation target for this HC block:
    /// - Single-output [`HcNormF16Target::RawBf16`] (`hc_inject_scale_add_rmsnorm_bf16`)
    ///   into `scratch.normed` when `prefer_bf16_pipeline` is enabled and supported.
    /// - Single-output [`HcNormF16Target::RawF16Only`] when the planar `Q8` `_r8` fast path
    ///   consumes `scratch.linear_activation` directly (`Folded`/`MixOnly`, `tokens in 2..=8`)
    ///   and all Fast Path 2a' scratch buffers fit.
    /// - Otherwise [`Self::preferred_norm_f16_target`] (`MxuG64` or `RawF16`).
    pub fn preferred_norm_target<'a>(
        &self,
        tokens: usize,
        prefer_bf16_pipeline: bool,
        prefer_w8a8: bool,
        has_w4a8_scratch: bool,
        encoder: &Encoder<'_>,
        scratch: &'a HcGpuScratch,
    ) -> Option<HcNormF16Target<'a>> {
        if prefer_bf16_pipeline
            && self.supports_bf16_prefill(tokens, prefer_w8a8, has_w4a8_scratch, encoder)
        {
            let zero_padded_rows = tokens.div_ceil(64) * 64;
            let needed_bytes = zero_padded_rows * self.hc_hidden_size() * size_of::<u16>();
            if scratch.normed.len() >= needed_bytes {
                return Some(HcNormF16Target::RawBf16 {
                    norm_bf16: &scratch.normed,
                    zero_padded_rows,
                });
            }
        }
        let (inj_streams, needs_fp32_normed) = self.planar_q8_r8_inj_streams();
        if !needs_fp32_normed
            && self.supports_planar_q8_r8_fast_path(tokens, encoder)
            && self.planar_q8_r8_scratch_fits(tokens, inj_streams, scratch)
            && scratch.linear_activation.len() >= tokens * self.hc_hidden_size() * size_of::<u16>()
        {
            return Some(HcNormF16Target::RawF16Only {
                norm_half: &scratch.linear_activation,
            });
        }
        self.preferred_norm_f16_target(tokens, &scratch.linear_activation, &scratch.linear_row_sums)
    }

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
        if (tokens <= 32 || tokens == q4_tensor_padded_rows(tokens))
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
/// or contiguous raw FP16, or writing ONLY FP32 `hyper_out` + RNE BF16 `norm_bf16` when
/// `norm_f16_target` is [`HcNormF16Target::RawBf16`].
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
    encode_hc_inject_and_rmsnorm_ext(
        encoder,
        tokens,
        hc_count,
        hidden_size,
        eps,
        0,
        false,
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
    encode_hc_inject_and_rmsnorm_ext(
        encoder,
        tokens,
        hc_count,
        hidden_size,
        eps,
        branch_bf16_rows,
        false,
        hyper_in,
        branch,
        inject_w,
        next_norm_weight,
        hyper_out,
        norm_out,
        norm_f16_target,
    )
}

/// Full HC residual injection + next sublayer RMSNorm encoder supporting single-output
/// BF16 norm (`hc_inject_scale_add_rmsnorm_bf16`, `168 MiB` vs `240 MiB` per 2K chunk)
/// and BF16 `branch` input (`branch_is_bf16 = true`).
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_inject_and_rmsnorm_ext(
    encoder: &Encoder<'_>,
    tokens: usize,
    hc_count: usize,
    hidden_size: usize,
    eps: f32,
    branch_bf16_rows: usize,
    branch_is_bf16: bool,
    hyper_in: &Buffer,
    branch: &Buffer,
    inject_w: &Buffer,
    next_norm_weight: &Buffer,
    hyper_out: &Buffer,
    norm_out: &Buffer,
    norm_f16_target: Option<HcNormF16Target<'_>>,
) -> Result<Option<StagedAct>, HcError> {
    let shape = HcInjectRmsNormShape::new(tokens, hc_count, hidden_size, eps)?;
    if branch_bf16_rows == 0 {
        if let Some(HcNormF16Target::RawBf16 {
            norm_bf16,
            zero_padded_rows,
        }) = norm_f16_target
        {
            if encoder
                .device()
                .max_threads_per_threadgroup(HC_INJECT_SCALE_ADD_RMSNORM_BF16_KERNEL)
                .is_some()
            {
                let act = encode_hc_inject_scale_add_rmsnorm_bf16_into(
                    encoder,
                    shape,
                    zero_padded_rows,
                    branch_is_bf16,
                    hyper_in,
                    branch,
                    inject_w,
                    next_norm_weight,
                    hyper_out,
                    norm_bf16,
                )?;
                return Ok(Some(StagedAct::RawBf16(act)));
            }
        }
    }
    if branch_is_bf16 {
        return Err(HcError::InvalidShape {
            context: "encode_hc_inject_and_rmsnorm_ext",
            detail: "branch_is_bf16 requires HcNormF16Target::RawBf16 and hc_inject_scale_add_rmsnorm_bf16"
                .to_owned(),
        });
    }
    if branch_bf16_rows == 0 && tokens > 1 && hidden_size.is_multiple_of(64) && hidden_size <= 2048
    {
        match norm_f16_target {
            Some(HcNormF16Target::RawF16Only { norm_half })
                if norm_half.len() >= tokens * hc_count * hidden_size * size_of::<u16>()
                    && encoder
                        .device()
                        .max_threads_per_threadgroup(HC_INJECT_SCALE_ADD_RMSNORM_F16_KERNEL)
                        .is_some() =>
            {
                let act = encode_hc_inject_scale_add_rmsnorm_f16_only_into(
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
            input_mix_up_planar: None,
            down_and_inject_planar: None,
            inject_planar: None,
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
            input_mix_up_planar: None,
            down_and_inject_planar: None,
            inject_planar: None,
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
            input_mix_up_planar: None,
            down_and_inject_planar: None,
            inject_planar: None,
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
        // Verify the P4 single-output BF16 HC norm (`hc_inject_scale_add_rmsnorm_bf16`)
        // and planar Q8 BF16 inter-op activation pipeline against the CPU reference.
        assert_bf16_pipeline_single_output_hc_norm_and_planar_q8_parity();
    }

    #[cfg(feature = "device-tests")]
    fn assert_bf16_pipeline_single_output_hc_norm_and_planar_q8_parity() {
        use metal::nn::quant_tensor::PLANAR_W8A8_TENSOR_KERNELS;
        use metal::nn::{required_linear_kernels, w4a8_codes_bytes, HardwareTier, WeightFormat};
        use metal::validation::q6_q8_affine::pack_q8_words;

        use crate::weights::{bf16_to_f32, f32_to_bf16_rne, GpuAffineWeight};

        let probe = match Device::open(&[]) {
            Ok(d) => d,
            Err(_) => return,
        };
        let tier = HardwareTier::from_device(&probe);
        if tier != HardwareTier::TensorOps {
            return;
        }
        drop(probe);

        let mut kernels = required_hc_kernels();
        for k in required_linear_kernels(&[WeightFormat::Q8G64, WeightFormat::Bf16], tier, true) {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        for &k in PLANAR_W8A8_TENSOR_KERNELS {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        let device = Device::open(&kernels).expect("open device with HC BF16 + planar kernels");

        let tokens = 37usize;
        let padded_rows = tokens.div_ceil(64) * 64;
        let hc_count = 4usize;
        let hidden_size = 64usize;
        let hc_lowrank = 64usize;
        let hc_hidden = hc_count * hidden_size;
        let eps = 1e-6f32;

        let hyper_in = det_vec(tokens * hc_hidden, 411, 0.5);
        let branch_raw = det_vec(tokens * hidden_size, 412, 0.35);
        let branch_bf16_u16: Vec<u16> = branch_raw.iter().copied().map(f32_to_bf16_rne).collect();
        let branch_bf16_f32: Vec<f32> = branch_bf16_u16.iter().copied().map(bf16_to_f32).collect();
        let prev_inject_w = det_vec(tokens * hc_count, 413, 0.4);
        let hc_norm = det_vec(hc_hidden, 414, 0.15);

        // Quantize deterministic Q8G64 matrices for `folded` and `input_mix_up`.
        let make_q8 = |out_f: usize, in_f: usize, seed: u64| -> (GpuLinearWeight, Vec<f32>) {
            let groups = in_f / 64;
            let codes: Vec<u8> = (0..out_f * in_f)
                .map(|i| ((i.wrapping_mul(37 + seed as usize).wrapping_add(13)) & 0xFF) as u8)
                .collect();
            let s_u16: Vec<u16> = det_vec(out_f * groups, seed + 1, 0.002)
                .into_iter()
                .map(|v| f32_to_bf16_rne(v.abs() + 0.0004))
                .collect();
            let b_u16: Vec<u16> = det_vec(out_f * groups, seed + 2, 0.02)
                .into_iter()
                .map(f32_to_bf16_rne)
                .collect();
            let mut dequant = vec![0.0f32; out_f * in_f];
            for r in 0..out_f {
                for g in 0..groups {
                    let s = bf16_to_f32(s_u16[r * groups + g]);
                    let b = bf16_to_f32(b_u16[r * groups + g]);
                    for j in 0..64 {
                        dequant[r * in_f + g * 64 + j] =
                            f32::from(codes[r * in_f + g * 64 + j]) * s + b;
                    }
                }
            }
            let s_bytes: Vec<u8> = s_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = b_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let w = GpuLinearWeight::AffineG64(GpuAffineWeight {
                bits: QuantBits::Q8,
                group_size: 64,
                out_features: out_f,
                in_features: in_f,
                weight: buffer_from_u32(&device, &pack_q8_words(&codes)).unwrap(),
                scales: device.buffer_from_bytes(&s_bytes).unwrap(),
                biases: device.buffer_from_bytes(&b_bytes).unwrap(),
                expanded_from_g128: false,
            });
            (w, dequant)
        };

        let (folded_w, folded_f32) = make_q8(hc_lowrank + hc_count, hc_hidden, 420);
        let (up_w, up_f32) = make_q8(hc_hidden, hc_lowrank, 430);

        let cpu_hyper_out = hc_inject_cpu(
            &hyper_in,
            &branch_bf16_f32,
            &prev_inject_w,
            tokens,
            hc_count,
            hidden_size,
        )
        .unwrap();
        let cpu_weights = HcCpuWeights {
            hc_count,
            hidden_size,
            hc_lowrank,
            rms_norm_eps: eps,
            hc_norm: hc_norm.clone(),
            input_mix_up: up_f32,
            layout: HcCpuLayout::Folded {
                down_and_inject: folded_f32,
            },
        };
        let cpu_mix = hc_mix_cpu(&cpu_weights, &cpu_hyper_out, tokens).unwrap();
        let cpu_inj_w = cpu_mix.inject_weights.as_ref().unwrap();

        let mut hc_gpu = HcGpuWeights {
            hc_count,
            hidden_size,
            hc_lowrank,
            rms_norm_eps: eps,
            hc_norm_one_centered: buffer_from_f32(&device, &one_centered_norm_weights(&hc_norm))
                .unwrap(),
            input_mix_up: up_w,
            input_mix_up_mxu: None,
            down_and_inject_mxu: None,
            input_mix_up_planar: None,
            down_and_inject_planar: None,
            inject_planar: None,
            layout: HcGpuLayout::Folded {
                down_and_inject: folded_w,
            },
        };
        {
            let mut budget = PlanarRepackBudget::with_max_extra_bytes(64 * 1024 * 1024);
            let enc = device.encode().unwrap();
            hc_gpu.repack_to_planar(&device, &enc, &mut budget).unwrap();
            enc.finish().unwrap();
            assert!(hc_gpu.input_mix_up_planar.is_some());
            assert!(hc_gpu.down_and_inject_planar.is_some());
        }

        let hyper_in_buf = buffer_from_f32(&device, &hyper_in).unwrap();
        let branch_bf16_bytes: Vec<u8> = branch_bf16_u16
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let branch_bf16_buf = device.buffer_from_bytes(&branch_bf16_bytes).unwrap();
        let prev_inj_buf = buffer_from_f32(&device, &prev_inject_w).unwrap();
        let hyper_out_buf = device
            .buffer(tokens * hc_hidden * size_of::<f32>())
            .unwrap();
        let dummy_norm_out = device
            .buffer(tokens * hc_hidden * size_of::<f32>())
            .unwrap();
        let scratch =
            HcGpuScratch::new(&device, tokens, hc_count, hidden_size, hc_lowrank).unwrap();
        let mixed_f32_buf = device
            .buffer(tokens * hidden_size * size_of::<f32>())
            .unwrap();
        let mixed_bf16_buf = device
            .buffer(padded_rows * hidden_size * size_of::<u16>())
            .unwrap();
        let inject_out_buf = device.buffer(tokens * hc_count * size_of::<f32>()).unwrap();
        let w4a8_codes = device.buffer(w4a8_codes_bytes(tokens, hc_hidden)).unwrap();
        let w4a8_scales = device.buffer(w4a8_scales_bytes(tokens, hc_hidden)).unwrap();

        for prefer_w8a8 in [false, true] {
            let enc = device.encode().unwrap();
            let norm_target =
                hc_gpu.preferred_norm_target(tokens, true, prefer_w8a8, true, &enc, &scratch);
            assert!(matches!(norm_target, Some(HcNormF16Target::RawBf16 { .. })));
            let staged_norm = encode_hc_inject_and_rmsnorm_ext(
                &enc,
                tokens,
                hc_count,
                hidden_size,
                eps,
                0,
                true,
                &hyper_in_buf,
                &branch_bf16_buf,
                &prev_inj_buf,
                &hc_gpu.hc_norm_one_centered,
                &hyper_out_buf,
                &dummy_norm_out,
                norm_target,
            )
            .unwrap();
            assert!(matches!(staged_norm, Some(StagedAct::RawBf16(_))));
            let staged_mixed = encode_hc_mix_prefill_with_options(
                &enc,
                &hc_gpu,
                tokens,
                &hyper_out_buf,
                &mixed_f32_buf,
                Some(&inject_out_buf),
                &scratch,
                true,
                staged_norm,
                prefer_w8a8,
                Some((&w4a8_codes, &w4a8_scales)),
                None,
                Some((&mixed_bf16_buf, true)),
            )
            .unwrap();
            assert!(matches!(staged_mixed, Some(StagedAct::RawBf16(_))));
            enc.finish().unwrap();

            let got_hyper = read_buffer_f32(&hyper_out_buf, tokens * hc_hidden).unwrap();
            let got_mixed = read_buffer_f32(&mixed_f32_buf, tokens * hidden_size).unwrap();
            let got_inj = read_buffer_f32(&inject_out_buf, tokens * hc_count).unwrap();
            let hyper_err = max_abs_diff(&got_hyper, &cpu_hyper_out);
            let mixed_err = max_abs_diff(&got_mixed, &cpu_mix.mixed);
            let inj_err = max_abs_diff(&got_inj, cpu_inj_w);
            assert!(
                hyper_err < 1e-5,
                "prefer_w8a8={prefer_w8a8}: FP32 hyper_out drift {hyper_err}"
            );
            assert!(
                mixed_err < 2.5e-2,
                "prefer_w8a8={prefer_w8a8}: mixed BF16 pipeline drift {mixed_err}"
            );
            assert!(
                inj_err < 2.5e-2,
                "prefer_w8a8={prefer_w8a8}: inject_w BF16 pipeline drift {inj_err}"
            );
            // Verify zero-padded tail rows in `mixed_bf16_buf`.
            let tail_bytes = mixed_bf16_buf
                .read_range(
                    tokens * hidden_size * size_of::<u16>(),
                    (padded_rows - tokens) * hidden_size * size_of::<u16>(),
                )
                .unwrap();
            assert!(
                tail_bytes.iter().all(|&b| b == 0),
                "prefer_w8a8={prefer_w8a8}: mixed_bf16 tail rows must be zero-padded"
            );
        }
    }

    #[test]
    fn required_hc_kernels_includes_bf16_splitk() {
        let kernels = required_hc_kernels();
        for &k in BF16_SPLITK_KERNELS {
            assert!(kernels.contains(&k), "required_hc_kernels missing {k}");
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_parity_separate_q8g64_down_bf16_inject_fast_paths_2b_and_2c() {
        use metal::nn::moe::EXTRA_SMALL_M_KERNELS;
        use metal::nn::{required_linear_kernels, HardwareTier, WeightFormat};
        use metal::validation::q6_q8_affine::pack_q8_words;

        use crate::weights::{bf16_to_f32, f32_to_bf16_rne, GpuAffineWeight};

        let probe = match Device::open(&[]) {
            Ok(d) => d,
            Err(_) => return,
        };
        let tier = HardwareTier::from_device(&probe);
        drop(probe);

        let mut kernels = required_hc_kernels();
        for k in required_linear_kernels(&[WeightFormat::Q8G64, WeightFormat::Bf16], tier, false) {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        if tier == HardwareTier::TensorOps {
            for &k in EXTRA_SMALL_M_KERNELS {
                if !kernels.contains(&k) {
                    kernels.push(k);
                }
            }
        }
        let device = Device::open(&kernels).expect("open device with HC + Q8G64 + BF16 kernels");
        assert!(
            device.supports_bf16_splitk(),
            "device opened with required_hc_kernels() must support bf16_matmul_splitk"
        );

        // `hc_count = 4`, `hidden_size = 512` => `hc_hidden = 2048` satisfies the
        // `hc_hidden >= 2048` Fast Path 2b gate while keeping test runtime fast.
        let hc_count = 4usize;
        let hidden_size = 512usize;
        let hc_lowrank = 64usize;
        let hc_hidden = hc_count * hidden_size;
        let eps = 1e-6f32;
        let max_tokens = 64usize;

        let hc_norm = det_vec(hc_hidden, 501, 0.15);

        let make_q8 = |out_f: usize, in_f: usize, seed: u64| -> (GpuLinearWeight, Vec<f32>) {
            let groups = in_f / 64;
            let codes: Vec<u8> = (0..out_f * in_f)
                .map(|i| ((i.wrapping_mul(37 + seed as usize).wrapping_add(13)) & 0xFF) as u8)
                .collect();
            let s_u16: Vec<u16> = det_vec(out_f * groups, seed + 1, 0.0015)
                .into_iter()
                .map(|v| f32_to_bf16_rne(v.abs() + 0.0003))
                .collect();
            let b_u16: Vec<u16> = det_vec(out_f * groups, seed + 2, 0.015)
                .into_iter()
                .map(f32_to_bf16_rne)
                .collect();
            let mut dequant = vec![0.0f32; out_f * in_f];
            for r in 0..out_f {
                for g in 0..groups {
                    let s = bf16_to_f32(s_u16[r * groups + g]);
                    let b = bf16_to_f32(b_u16[r * groups + g]);
                    for j in 0..64 {
                        dequant[r * in_f + g * 64 + j] =
                            f32::from(codes[r * in_f + g * 64 + j]) * s + b;
                    }
                }
            }
            let s_bytes: Vec<u8> = s_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = b_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let w = GpuLinearWeight::AffineG64(GpuAffineWeight {
                bits: QuantBits::Q8,
                group_size: 64,
                out_features: out_f,
                in_features: in_f,
                weight: buffer_from_u32(&device, &pack_q8_words(&codes)).unwrap(),
                scales: device.buffer_from_bytes(&s_bytes).unwrap(),
                biases: device.buffer_from_bytes(&b_bytes).unwrap(),
                expanded_from_g128: false,
            });
            (w, dequant)
        };

        let (down_w, down_f32) = make_q8(hc_lowrank, hc_hidden, 510);
        let (up_w, up_f32) = make_q8(hc_hidden, hc_lowrank, 520);

        let inj_raw = det_vec(hc_count * hc_hidden, 530, 0.05);
        let mut inj_bf16_bytes = Vec::with_capacity(inj_raw.len() * 2);
        let mut inj_f32 = Vec::with_capacity(inj_raw.len());
        for &v in &inj_raw {
            let bits = f32_to_bf16_rne(v);
            inj_bf16_bytes.extend_from_slice(&bits.to_le_bytes());
            inj_f32.push(bf16_to_f32(bits));
        }
        let inj_w = GpuLinearWeight::Bf16 {
            out_features: hc_count,
            in_features: hc_hidden,
            weight: device.buffer_from_bytes(&inj_bf16_bytes).unwrap(),
        };

        let cpu_weights = HcCpuWeights {
            hc_count,
            hidden_size,
            hc_lowrank,
            rms_norm_eps: eps,
            hc_norm: hc_norm.clone(),
            input_mix_up: up_f32,
            layout: HcCpuLayout::Separate {
                down: down_f32,
                inject: inj_f32,
            },
        };
        let gpu_weights = HcGpuWeights {
            hc_count,
            hidden_size,
            hc_lowrank,
            rms_norm_eps: eps,
            hc_norm_one_centered: buffer_from_f32(&device, &one_centered_norm_weights(&hc_norm))
                .unwrap(),
            input_mix_up: up_w,
            input_mix_up_mxu: None,
            down_and_inject_mxu: None,
            input_mix_up_planar: None,
            down_and_inject_planar: None,
            inject_planar: None,
            layout: HcGpuLayout::Separate {
                down: down_w,
                inject: inj_w,
            },
        };

        let scratch =
            HcGpuScratch::new(&device, max_tokens, hc_count, hidden_size, hc_lowrank).unwrap();
        let mixed_buf = device
            .buffer(max_tokens * hidden_size * size_of::<f32>())
            .unwrap();
        let mixed_f16_buf = device
            .buffer(q4_tensor_padded_rows(max_tokens) * hidden_size * size_of::<u16>())
            .unwrap();
        let mixed_f16_scales = device
            .buffer(w4a8_scales_bytes(max_tokens, hidden_size))
            .unwrap();
        let inject_buf = device
            .buffer(max_tokens * hc_count * size_of::<f32>())
            .unwrap();

        let max_rel_diff = |got: &[f32], want: &[f32]| -> f32 {
            got.iter()
                .zip(want.iter())
                .map(|(&g, &w)| (g - w).abs() / w.abs().max(1e-2))
                .fold(0.0f32, f32::max)
        };

        // Negative control: `Separate` layout must reject `inject_w_out = None`.
        {
            let hyper_in = buffer_from_f32(&device, &det_vec(2 * hc_hidden, 540, 0.4)).unwrap();
            let enc = device.encode().unwrap();
            let err = encode_hc_mix_with_options(
                &enc,
                &gpu_weights,
                2,
                &hyper_in,
                &mixed_buf,
                None,
                &scratch,
                false,
                None,
                None,
                Some((&mixed_f16_buf, &mixed_f16_scales)),
            );
            assert!(
                matches!(err, Err(HcError::InvalidShape { .. })),
                "Separate HC layout must reject missing inject_w_out, got {err:?}"
            );
        }

        let has_fast_2b = tier == HardwareTier::TensorOps
            && device
                .max_threads_per_threadgroup(Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL)
                .is_some()
            && device
                .max_threads_per_threadgroup(HC_SPLIT_SILU_INJECT_TO_F16_KERNEL)
                .is_some()
            && device
                .max_threads_per_threadgroup(HC_UP_GATED_MIX_Q8_G64_M16_KERNEL)
                .is_some();
        let has_fast_2b_r32 = tier == HardwareTier::TensorOps
            && device
                .max_threads_per_threadgroup(Q8_MATMUL_SG_TENSOR_R32_SK8_PART_KERNEL)
                .is_some()
            && device
                .max_threads_per_threadgroup(HC_SPLIT_SILU_INJECT_TO_F16_KERNEL)
                .is_some()
            && device
                .max_threads_per_threadgroup(HC_UP_GATED_MIX_Q8_G64_R32_KERNEL)
                .is_some();
        let has_fast_2c = tier == HardwareTier::TensorOps
            && device
                .max_threads_per_threadgroup(HC_SPLIT_SILU_INJECT_TO_F16_KERNEL)
                .is_some()
            && device
                .max_threads_per_threadgroup(HC_UP_GATED_MIX_Q8_G64_M16_KERNEL)
                .is_some();
        let has_fast_2c_r32 = has_fast_2c
            && device
                .max_threads_per_threadgroup(HC_UP_GATED_MIX_Q8_G64_R32_KERNEL)
                .is_some();

        for &tokens in &[1usize, 2, 5, 8, 16, 17, 24, 32, 64] {
            let hyper_in = det_vec(tokens * hc_hidden, 600 + tokens as u64, 0.5);
            let cpu_mix = hc_mix_cpu(&cpu_weights, &hyper_in, tokens).unwrap();
            let cpu_inj = cpu_mix.inject_weights.as_ref().unwrap();
            let hyper_buf = buffer_from_f32(&device, &hyper_in).unwrap();

            // Exercise both un-staged (`normed_ready = false`) and pre-staged RawF16
            // (`normed_ready = true`, matching inter-sublayer fused inject+rmsnorm in Qwen4Model).
            let staged_modes: &[bool] = if (2..=32).contains(&tokens) {
                &[false, true]
            } else {
                &[false]
            };
            for &pre_staged in staged_modes {
                let instrument = std::sync::Arc::new(metal::attribution::Instrument::new());
                let setting = metal::attribution::Setting {
                    instrument: instrument.clone(),
                    split: metal::attribution::Split::Off,
                    wait_each: false,
                };
                let staged_mixed = metal::attribution::with_setting(setting, || {
                    let enc = device.encode().unwrap();
                    let norm_f16 = if pre_staged {
                        let norm_shape =
                            GroupedRmsNormShape::new(tokens, hc_count, hidden_size, eps).unwrap();
                        encode_grouped_rmsnorm(
                            &enc,
                            norm_shape,
                            &hyper_buf,
                            &gpu_weights.hc_norm_one_centered,
                            &scratch.normed,
                        )
                        .unwrap();
                        let raw = encode_f32_to_f16_into(
                            &enc,
                            &scratch.normed,
                            &scratch.linear_activation,
                            tokens,
                            hc_hidden,
                        )
                        .unwrap();
                        Some(StagedAct::RawF16(raw))
                    } else {
                        None
                    };
                    let res = encode_hc_mix_with_options(
                        &enc,
                        &gpu_weights,
                        tokens,
                        &hyper_buf,
                        &mixed_buf,
                        Some(&inject_buf),
                        &scratch,
                        pre_staged,
                        norm_f16,
                        None,
                        Some((&mixed_f16_buf, &mixed_f16_scales)),
                    )
                    .unwrap();
                    enc.finish().unwrap();
                    res
                });
                let forwards = instrument.take_forwards();
                let dispatches = &forwards[0].kernel_dispatches;

                if tokens == 1 {
                    for expected in [
                        HC_DOWN_INJECT_Q8_G64_R1_KERNEL,
                        HC_UP_GATED_MIX_Q8_G64_R1_KERNEL,
                    ] {
                        assert!(
                            dispatches.get(expected).copied().unwrap_or(0) >= 1,
                            "tokens=1 Separate Q8G64+BF16 Fast Path 1b missing kernel {expected}: {dispatches:?}"
                        );
                    }
                }
                if (2..=16).contains(&tokens) && has_fast_2b {
                    assert!(
                        matches!(staged_mixed, Some(StagedAct::RawF16(_))),
                        "tokens={tokens} pre_staged={pre_staged} must hit Fast Path 2b and emit RawF16"
                    );
                    for expected in [
                        Q8_MATMUL_SG_TENSOR_M16_SK8_PART_KERNEL,
                        HC_UP_GATED_MIX_Q8_G64_M16_KERNEL,
                        metal::nn::BF16_SPLITK_PARTIAL_KERNEL,
                        metal::nn::BF16_SPLITK_REDUCE_KERNEL,
                    ] {
                        assert!(
                            dispatches.get(expected).copied().unwrap_or(0) >= 1,
                            "tokens={tokens} pre_staged={pre_staged} Fast Path 2b missing kernel {expected}: {dispatches:?}"
                        );
                    }
                }
                if (17..=32).contains(&tokens) && has_fast_2b_r32 {
                    assert!(
                        matches!(staged_mixed, Some(StagedAct::RawF16(_))),
                        "tokens={tokens} pre_staged={pre_staged} must hit Fast Path 2b (r32) and emit RawF16"
                    );
                    for expected in [
                        Q8_MATMUL_SG_TENSOR_R32_SK8_PART_KERNEL,
                        HC_UP_GATED_MIX_Q8_G64_R32_KERNEL,
                        metal::nn::BF16_SPLITK_PARTIAL_KERNEL,
                        metal::nn::BF16_SPLITK_REDUCE_KERNEL,
                    ] {
                        assert!(
                            dispatches.get(expected).copied().unwrap_or(0) >= 1,
                            "tokens={tokens} pre_staged={pre_staged} Fast Path 2b (r32) missing kernel {expected}: {dispatches:?}"
                        );
                    }
                } else if tokens > 16
                    && (tokens <= 32 || tokens == q4_tensor_padded_rows(tokens))
                    && has_fast_2c
                {
                    assert!(
                        matches!(staged_mixed, Some(StagedAct::RawF16(_))),
                        "tokens={tokens} pre_staged={pre_staged} must hit Fast Path 2c and emit RawF16"
                    );
                    let expected_hc_up = if (17..=32).contains(&tokens) && has_fast_2c_r32 {
                        HC_UP_GATED_MIX_Q8_G64_R32_KERNEL
                    } else {
                        HC_UP_GATED_MIX_Q8_G64_M16_KERNEL
                    };
                    assert!(
                        dispatches.get(expected_hc_up).copied().unwrap_or(0) >= 1,
                        "tokens={tokens} pre_staged={pre_staged} Fast Path 2c missing {expected_hc_up}: {dispatches:?}"
                    );
                }

                let got_mixed = read_buffer_f32(&mixed_buf, tokens * hidden_size).unwrap();
                let got_inj = read_buffer_f32(&inject_buf, tokens * hc_count).unwrap();
                let mixed_abs = max_abs_diff(&got_mixed, &cpu_mix.mixed);
                let mixed_rel = max_rel_diff(&got_mixed, &cpu_mix.mixed);
                let inj_abs = max_abs_diff(&got_inj, cpu_inj);
                let inj_rel = max_rel_diff(&got_inj, cpu_inj);
                let mixed_rel_tol = if (17..=32).contains(&tokens) {
                    3.5e-2
                } else {
                    2e-2
                };
                assert!(
                    mixed_abs < 1.5e-2 && mixed_rel < mixed_rel_tol,
                    "Separate Q8G64+BF16 mixed parity failed at tokens={tokens} pre_staged={pre_staged}: max_abs={mixed_abs}, max_rel={mixed_rel} (tol={mixed_rel_tol})"
                );
                assert!(
                    inj_abs < 5e-3 && inj_rel < 1e-2,
                    "Separate Q8G64+BF16 inject parity failed at tokens={tokens} pre_staged={pre_staged}: max_abs={inj_abs}, max_rel={inj_rel}"
                );
            }
        }

        // Fix #1 regression check: when planar weights are present (`input_mix_up_planar.is_some()`),
        // `Separate` must still hit Fast Path 2c at `tokens = 24` (`<= 32`), but MUST skip Fast Path 2c
        // at `tokens = 64` (`> 32`) so large-batch prefill stays on the fast W8A8 planar path.
        if tier == HardwareTier::TensorOps
            && device
                .max_threads_per_threadgroup(Q8_REPACK_PLANAR_G64_KERNEL)
                .is_some()
        {
            let mut planar_weights = gpu_weights;
            {
                let mut budget = PlanarRepackBudget::with_max_extra_bytes(64 * 1024 * 1024);
                let enc = device.encode().unwrap();
                planar_weights
                    .repack_to_planar(&device, &enc, &mut budget)
                    .unwrap();
                enc.finish().unwrap();
            }
            assert!(
                planar_weights.input_mix_up_planar.is_some(),
                "Separate Q8G64 HC must populate input_mix_up_planar on TensorOps"
            );

            for &tokens in &[24usize, 64] {
                let hyper_in = det_vec(tokens * hc_hidden, 700 + tokens as u64, 0.5);
                let cpu_mix = hc_mix_cpu(&cpu_weights, &hyper_in, tokens).unwrap();
                let cpu_inj = cpu_mix.inject_weights.as_ref().unwrap();
                let hyper_buf = buffer_from_f32(&device, &hyper_in).unwrap();

                let instrument = std::sync::Arc::new(metal::attribution::Instrument::new());
                let setting = metal::attribution::Setting {
                    instrument: instrument.clone(),
                    split: metal::attribution::Split::Off,
                    wait_each: false,
                };
                metal::attribution::with_setting(setting, || {
                    let enc = device.encode().unwrap();
                    let _ = encode_hc_mix_with_options(
                        &enc,
                        &planar_weights,
                        tokens,
                        &hyper_buf,
                        &mixed_buf,
                        Some(&inject_buf),
                        &scratch,
                        false,
                        None,
                        None,
                        Some((&mixed_f16_buf, &mixed_f16_scales)),
                    )
                    .unwrap();
                    enc.finish().unwrap();
                });
                let forwards = instrument.take_forwards();
                let dispatches = &forwards[0].kernel_dispatches;
                let fp2c_m16_count = dispatches
                    .get(HC_UP_GATED_MIX_Q8_G64_M16_KERNEL)
                    .copied()
                    .unwrap_or(0);
                let fp2c_r32_count = dispatches
                    .get(HC_UP_GATED_MIX_Q8_G64_R32_KERNEL)
                    .copied()
                    .unwrap_or(0);
                if tokens <= 32 && has_fast_2c {
                    let expected_count = if has_fast_2c_r32 {
                        fp2c_r32_count
                    } else {
                        fp2c_m16_count
                    };
                    assert!(
                        expected_count >= 1,
                        "tokens={tokens} Separate with planar weights must still hit Fast Path 2c: {dispatches:?}"
                    );
                } else {
                    assert_eq!(
                        fp2c_m16_count + fp2c_r32_count,
                        0,
                        "tokens={tokens} Separate with planar weights must NOT hijack into Fast Path 2c: {dispatches:?}"
                    );
                }

                let got_mixed = read_buffer_f32(&mixed_buf, tokens * hidden_size).unwrap();
                let got_inj = read_buffer_f32(&inject_buf, tokens * hc_count).unwrap();
                let mixed_abs = max_abs_diff(&got_mixed, &cpu_mix.mixed);
                let mixed_rel = max_rel_diff(&got_mixed, &cpu_mix.mixed);
                let inj_abs = max_abs_diff(&got_inj, cpu_inj);
                let inj_rel = max_rel_diff(&got_inj, cpu_inj);
                assert!(
                    mixed_abs < 1.5e-2 && mixed_rel < 5e-2,
                    "Separate Q8G64+BF16 (planar) mixed parity failed at tokens={tokens}: max_abs={mixed_abs}, max_rel={mixed_rel}"
                );
                assert!(
                    inj_abs < 5e-3 && inj_rel < 1e-2,
                    "Separate Q8G64+BF16 (planar) inject parity failed at tokens={tokens}: max_abs={inj_abs}, max_rel={inj_rel}"
                );
            }
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_parity_q8g64_r1_fast_path_1b_folded_separate_and_mix_only() {
        use metal::nn::{required_linear_kernels, HardwareTier, WeightFormat};
        use metal::validation::q6_q8_affine::pack_q8_words;

        use crate::weights::{bf16_to_f32, f32_to_bf16_rne, GpuAffineWeight};

        let probe = match Device::open(&[]) {
            Ok(d) => d,
            Err(_) => return,
        };
        let tier = HardwareTier::from_device(&probe);
        drop(probe);

        let mut kernels = required_hc_kernels();
        for k in required_linear_kernels(&[WeightFormat::Q8G64, WeightFormat::Bf16], tier, false) {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        let device = Device::open(&kernels).expect("open device with HC + Q8G64 + BF16 kernels");

        let hc_count = 4usize;
        let hidden_size = 256usize;
        let hc_lowrank = 64usize;
        let hc_hidden = hc_count * hidden_size;
        let eps = 1e-6f32;

        let hc_norm = det_vec(hc_hidden, 801, 0.15);
        let hyper_in = det_vec(hc_hidden, 802, 0.5);
        let hyper_buf = buffer_from_f32(&device, &hyper_in).unwrap();

        let make_q8 = |out_f: usize, in_f: usize, seed: u64| -> (GpuLinearWeight, Vec<f32>) {
            let groups = in_f / 64;
            let codes: Vec<u8> = (0..out_f * in_f)
                .map(|i| ((i.wrapping_mul(41 + seed as usize).wrapping_add(19)) & 0xFF) as u8)
                .collect();
            let s_u16: Vec<u16> = det_vec(out_f * groups, seed + 1, 0.002)
                .into_iter()
                .map(|v| f32_to_bf16_rne(v.abs() + 0.0004))
                .collect();
            let b_u16: Vec<u16> = det_vec(out_f * groups, seed + 2, 0.02)
                .into_iter()
                .map(f32_to_bf16_rne)
                .collect();
            let mut dequant = vec![0.0f32; out_f * in_f];
            for r in 0..out_f {
                for g in 0..groups {
                    let s = bf16_to_f32(s_u16[r * groups + g]);
                    let b = bf16_to_f32(b_u16[r * groups + g]);
                    for j in 0..64 {
                        dequant[r * in_f + g * 64 + j] =
                            f32::from(codes[r * in_f + g * 64 + j]) * s + b;
                    }
                }
            }
            let s_bytes: Vec<u8> = s_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let b_bytes: Vec<u8> = b_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let w = GpuLinearWeight::AffineG64(GpuAffineWeight {
                bits: QuantBits::Q8,
                group_size: 64,
                out_features: out_f,
                in_features: in_f,
                weight: buffer_from_u32(&device, &pack_q8_words(&codes)).unwrap(),
                scales: device.buffer_from_bytes(&s_bytes).unwrap(),
                biases: device.buffer_from_bytes(&b_bytes).unwrap(),
                expanded_from_g128: false,
            });
            (w, dequant)
        };

        let scratch = HcGpuScratch::new(&device, 1, hc_count, hidden_size, hc_lowrank).unwrap();
        let mixed_buf = device.buffer(hidden_size * size_of::<f32>()).unwrap();
        let inject_buf = device.buffer(hc_count * size_of::<f32>()).unwrap();
        let norm_buf = buffer_from_f32(&device, &one_centered_norm_weights(&hc_norm)).unwrap();

        // 1) Folded Q8G64
        {
            let (folded_w, folded_f32) = make_q8(hc_lowrank + hc_count, hc_hidden, 810);
            let (up_w, up_f32) = make_q8(hc_hidden, hc_lowrank, 820);
            let cpu_w = HcCpuWeights {
                hc_count,
                hidden_size,
                hc_lowrank,
                rms_norm_eps: eps,
                hc_norm: hc_norm.clone(),
                input_mix_up: up_f32,
                layout: HcCpuLayout::Folded {
                    down_and_inject: folded_f32,
                },
            };
            let gpu_w = HcGpuWeights {
                hc_count,
                hidden_size,
                hc_lowrank,
                rms_norm_eps: eps,
                hc_norm_one_centered: norm_buf.clone(),
                input_mix_up: up_w,
                input_mix_up_mxu: None,
                down_and_inject_mxu: None,
                input_mix_up_planar: None,
                down_and_inject_planar: None,
                inject_planar: None,
                layout: HcGpuLayout::Folded {
                    down_and_inject: folded_w,
                },
            };
            let cpu_out = hc_mix_cpu(&cpu_w, &hyper_in, 1).unwrap();
            let instrument = std::sync::Arc::new(metal::attribution::Instrument::new());
            let setting = metal::attribution::Setting {
                instrument: instrument.clone(),
                split: metal::attribution::Split::Off,
                wait_each: false,
            };
            metal::attribution::with_setting(setting, || {
                let enc = device.encode().unwrap();
                encode_hc_mix(
                    &enc,
                    &gpu_w,
                    1,
                    &hyper_buf,
                    &mixed_buf,
                    Some(&inject_buf),
                    &scratch,
                )
                .unwrap();
                enc.finish().unwrap();
            });
            let dispatches = &instrument.take_forwards()[0].kernel_dispatches;
            assert_eq!(
                dispatches
                    .get(HC_DOWN_INJECT_Q8_G64_R1_KERNEL)
                    .copied()
                    .unwrap_or(0),
                1,
                "Folded Q8G64 r=1 must dispatch {HC_DOWN_INJECT_Q8_G64_R1_KERNEL}: {dispatches:?}"
            );
            assert_eq!(
                dispatches
                    .get(HC_UP_GATED_MIX_Q8_G64_R1_KERNEL)
                    .copied()
                    .unwrap_or(0),
                1,
                "Folded Q8G64 r=1 must dispatch {HC_UP_GATED_MIX_Q8_G64_R1_KERNEL}: {dispatches:?}"
            );
            let got_mixed = read_buffer_f32(&mixed_buf, hidden_size).unwrap();
            let got_inj = read_buffer_f32(&inject_buf, hc_count).unwrap();
            assert!(
                max_abs_diff(&got_mixed, &cpu_out.mixed) < 2e-4,
                "Folded Q8G64 r=1 mixed max_abs={}",
                max_abs_diff(&got_mixed, &cpu_out.mixed)
            );
            assert!(
                max_abs_diff(&got_inj, cpu_out.inject_weights.as_ref().unwrap()) < 2e-4,
                "Folded Q8G64 r=1 inject max_abs={}",
                max_abs_diff(&got_inj, cpu_out.inject_weights.as_ref().unwrap())
            );
        }

        // 2) Separate Q8G64 down + BF16 inject
        {
            let (down_w, down_f32) = make_q8(hc_lowrank, hc_hidden, 830);
            let (up_w, up_f32) = make_q8(hc_hidden, hc_lowrank, 840);
            let inj_raw = det_vec(hc_count * hc_hidden, 850, 0.05);
            let mut inj_bf16_bytes = Vec::with_capacity(inj_raw.len() * 2);
            let mut inj_f32 = Vec::with_capacity(inj_raw.len());
            for &v in &inj_raw {
                let bits = f32_to_bf16_rne(v);
                inj_bf16_bytes.extend_from_slice(&bits.to_le_bytes());
                inj_f32.push(bf16_to_f32(bits));
            }
            let inj_w = GpuLinearWeight::Bf16 {
                out_features: hc_count,
                in_features: hc_hidden,
                weight: device.buffer_from_bytes(&inj_bf16_bytes).unwrap(),
            };
            let cpu_w = HcCpuWeights {
                hc_count,
                hidden_size,
                hc_lowrank,
                rms_norm_eps: eps,
                hc_norm: hc_norm.clone(),
                input_mix_up: up_f32,
                layout: HcCpuLayout::Separate {
                    down: down_f32,
                    inject: inj_f32,
                },
            };
            let gpu_w = HcGpuWeights {
                hc_count,
                hidden_size,
                hc_lowrank,
                rms_norm_eps: eps,
                hc_norm_one_centered: norm_buf.clone(),
                input_mix_up: up_w,
                input_mix_up_mxu: None,
                down_and_inject_mxu: None,
                input_mix_up_planar: None,
                down_and_inject_planar: None,
                inject_planar: None,
                layout: HcGpuLayout::Separate {
                    down: down_w,
                    inject: inj_w,
                },
            };
            let cpu_out = hc_mix_cpu(&cpu_w, &hyper_in, 1).unwrap();
            let instrument = std::sync::Arc::new(metal::attribution::Instrument::new());
            let setting = metal::attribution::Setting {
                instrument: instrument.clone(),
                split: metal::attribution::Split::Off,
                wait_each: false,
            };
            metal::attribution::with_setting(setting, || {
                let enc = device.encode().unwrap();
                encode_hc_mix(
                    &enc,
                    &gpu_w,
                    1,
                    &hyper_buf,
                    &mixed_buf,
                    Some(&inject_buf),
                    &scratch,
                )
                .unwrap();
                enc.finish().unwrap();
            });
            let dispatches = &instrument.take_forwards()[0].kernel_dispatches;
            assert_eq!(
                dispatches.get(HC_DOWN_INJECT_Q8_G64_R1_KERNEL).copied().unwrap_or(0),
                1,
                "Separate Q8G64+BF16 r=1 must dispatch {HC_DOWN_INJECT_Q8_G64_R1_KERNEL}: {dispatches:?}"
            );
            assert_eq!(
                dispatches.get(HC_UP_GATED_MIX_Q8_G64_R1_KERNEL).copied().unwrap_or(0),
                1,
                "Separate Q8G64+BF16 r=1 must dispatch {HC_UP_GATED_MIX_Q8_G64_R1_KERNEL}: {dispatches:?}"
            );
            let got_mixed = read_buffer_f32(&mixed_buf, hidden_size).unwrap();
            let got_inj = read_buffer_f32(&inject_buf, hc_count).unwrap();
            assert!(
                max_abs_diff(&got_mixed, &cpu_out.mixed) < 2e-4,
                "Separate Q8G64+BF16 r=1 mixed max_abs={}",
                max_abs_diff(&got_mixed, &cpu_out.mixed)
            );
            assert!(
                max_abs_diff(&got_inj, cpu_out.inject_weights.as_ref().unwrap()) < 2e-4,
                "Separate Q8G64+BF16 r=1 inject max_abs={}",
                max_abs_diff(&got_inj, cpu_out.inject_weights.as_ref().unwrap())
            );
        }

        // 3) MixOnly Q8G64 (+ negative control rejecting `inject_w_out = Some(...)`)
        {
            let (down_w, down_f32) = make_q8(hc_lowrank, hc_hidden, 860);
            let (up_w, up_f32) = make_q8(hc_hidden, hc_lowrank, 870);
            let cpu_w = HcCpuWeights {
                hc_count,
                hidden_size,
                hc_lowrank,
                rms_norm_eps: eps,
                hc_norm: hc_norm.clone(),
                input_mix_up: up_f32,
                layout: HcCpuLayout::MixOnly { down: down_f32 },
            };
            let gpu_w = HcGpuWeights {
                hc_count,
                hidden_size,
                hc_lowrank,
                rms_norm_eps: eps,
                hc_norm_one_centered: norm_buf,
                input_mix_up: up_w,
                input_mix_up_mxu: None,
                down_and_inject_mxu: None,
                input_mix_up_planar: None,
                down_and_inject_planar: None,
                inject_planar: None,
                layout: HcGpuLayout::MixOnly { down: down_w },
            };

            // Negative control: MixOnly must reject `inject_w_out = Some(...)`.
            {
                let enc = device.encode().unwrap();
                let err = encode_hc_mix(
                    &enc,
                    &gpu_w,
                    1,
                    &hyper_buf,
                    &mixed_buf,
                    Some(&inject_buf),
                    &scratch,
                );
                assert!(
                    matches!(err, Err(HcError::InvalidShape { .. })),
                    "MixOnly Q8G64 r=1 must reject inject_w_out=Some, got {err:?}"
                );
            }

            let cpu_out = hc_mix_cpu(&cpu_w, &hyper_in, 1).unwrap();
            let instrument = std::sync::Arc::new(metal::attribution::Instrument::new());
            let setting = metal::attribution::Setting {
                instrument: instrument.clone(),
                split: metal::attribution::Split::Off,
                wait_each: false,
            };
            metal::attribution::with_setting(setting, || {
                let enc = device.encode().unwrap();
                encode_hc_mix(&enc, &gpu_w, 1, &hyper_buf, &mixed_buf, None, &scratch).unwrap();
                enc.finish().unwrap();
            });
            let dispatches = &instrument.take_forwards()[0].kernel_dispatches;
            assert_eq!(
                dispatches
                    .get(HC_DOWN_INJECT_Q8_G64_R1_KERNEL)
                    .copied()
                    .unwrap_or(0),
                1,
                "MixOnly Q8G64 r=1 must dispatch {HC_DOWN_INJECT_Q8_G64_R1_KERNEL}: {dispatches:?}"
            );
            assert_eq!(
                dispatches.get(HC_UP_GATED_MIX_Q8_G64_R1_KERNEL).copied().unwrap_or(0),
                1,
                "MixOnly Q8G64 r=1 must dispatch {HC_UP_GATED_MIX_Q8_G64_R1_KERNEL}: {dispatches:?}"
            );
            let got_mixed = read_buffer_f32(&mixed_buf, hidden_size).unwrap();
            assert!(
                max_abs_diff(&got_mixed, &cpu_out.mixed) < 2e-4,
                "MixOnly Q8G64 r=1 mixed max_abs={}",
                max_abs_diff(&got_mixed, &cpu_out.mixed)
            );
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn gpu_hc_mix_planar_q8_r8_folded_and_mixonly_parity() {
        use crate::GpuAffineWeight;
        use metal::nn::quant_tensor::PLANAR_W8A8_TENSOR_KERNELS;
        use metal::nn::{required_linear_kernels, HardwareTier, WeightFormat};
        use metal::validation::q6_q8_affine::pack_q8_words;

        let probe = Device::open(&[]).expect("probe Metal device");
        let tier = HardwareTier::from_device(&probe);
        drop(probe);
        if tier != HardwareTier::TensorOps {
            return;
        }
        let mut kernels = required_hc_kernels();
        for k in required_linear_kernels(&[WeightFormat::Q8G64, WeightFormat::Bf16], tier, false) {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        for &k in PLANAR_W8A8_TENSOR_KERNELS {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        let device = Device::open(&kernels).expect("open Metal device for planar Q8 r8 HC");

        let tokens = 8usize;
        let hc_count = 4usize;
        let hidden_size = 128usize;
        let hc_lowrank = 256usize;
        let hc_hidden = hc_count * hidden_size;
        let eps = 1e-6f32;

        let hyper_in = det_vec(tokens * hc_hidden, 9401, 0.7);
        let branch = det_vec(tokens * hidden_size, 9402, 0.5);
        let prev_inj = det_vec(tokens * hc_count, 9403, 0.6);
        let hc_norm = det_vec(hc_hidden, 9404, 0.25);

        let make_q8 = |out_f: usize, in_f: usize, seed: u64| -> (GpuLinearWeight, Vec<f32>) {
            let groups = in_f / 64;
            let raw = det_vec(out_f * in_f, seed, 0.25);
            let mut codes = vec![0u8; out_f * in_f];
            let mut scales = vec![0u16; out_f * groups];
            let mut biases = vec![0u16; out_f * groups];
            let mut dequant = vec![0.0f32; out_f * in_f];
            for r in 0..out_f {
                for g in 0..groups {
                    let base = r * in_f + g * 64;
                    let slice = &raw[base..base + 64];
                    let mn = slice.iter().copied().fold(f32::INFINITY, f32::min);
                    let mx = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sc = ((mx - mn) / 255.0).max(1e-5);
                    let sc_bf = (sc
                        .to_bits()
                        .wrapping_add(0x7FFF + ((sc.to_bits() >> 16) & 1))
                        >> 16) as u16;
                    let bi_bf = (mn
                        .to_bits()
                        .wrapping_add(0x7FFF + ((mn.to_bits() >> 16) & 1))
                        >> 16) as u16;
                    scales[r * groups + g] = sc_bf;
                    biases[r * groups + g] = bi_bf;
                    let sc_v = f32::from_bits(u32::from(sc_bf) << 16);
                    let bi_v = f32::from_bits(u32::from(bi_bf) << 16);
                    for j in 0..64 {
                        let q = ((slice[j] - bi_v) / sc_v).round().clamp(0.0, 255.0) as u8;
                        codes[base + j] = q;
                        dequant[base + j] = f32::from(q) * sc_v + bi_v;
                    }
                }
            }
            let mut s_bytes = Vec::with_capacity(scales.len() * 2);
            for s in scales {
                s_bytes.extend_from_slice(&s.to_le_bytes());
            }
            let mut b_bytes = Vec::with_capacity(biases.len() * 2);
            for b in biases {
                b_bytes.extend_from_slice(&b.to_le_bytes());
            }
            let w = GpuLinearWeight::AffineG64(GpuAffineWeight {
                bits: QuantBits::Q8,
                group_size: 64,
                out_features: out_f,
                in_features: in_f,
                weight: buffer_from_u32(&device, &pack_q8_words(&codes)).unwrap(),
                scales: device.buffer_from_bytes(&s_bytes).unwrap(),
                biases: device.buffer_from_bytes(&b_bytes).unwrap(),
                expanded_from_g128: false,
            });
            (w, dequant)
        };

        let scratch =
            HcGpuScratch::new(&device, tokens, hc_count, hidden_size, hc_lowrank).unwrap();
        let hyper_in_buf = buffer_from_f32(&device, &hyper_in).unwrap();
        let hyper_out_buf = device.buffer(tokens * hc_hidden * 4).unwrap();
        let branch_buf = buffer_from_f32(&device, &branch).unwrap();
        let prev_inj_buf = buffer_from_f32(&device, &prev_inj).unwrap();
        let norm_buf = buffer_from_f32(&device, &one_centered_norm_weights(&hc_norm)).unwrap();
        let mixed_buf = device.buffer(tokens * hidden_size * 4).unwrap();
        let mixed_f16_buf = device.buffer(tokens * hidden_size * 2).unwrap();
        let mixed_f16_scales = device.buffer(tokens * (hidden_size / 64) * 8).unwrap();
        let inject_buf = device.buffer(tokens * hc_count * 4).unwrap();

        let (folded_w, folded_f32) = make_q8(hc_lowrank + hc_count, hc_hidden, 9410);
        let (up_w, up_f32) = make_q8(hc_hidden, hc_lowrank, 9420);
        let mut gpu_w = HcGpuWeights {
            hc_count,
            hidden_size,
            hc_lowrank,
            rms_norm_eps: eps,
            hc_norm_one_centered: norm_buf,
            input_mix_up: up_w,
            input_mix_up_mxu: None,
            down_and_inject_mxu: None,
            input_mix_up_planar: None,
            down_and_inject_planar: None,
            inject_planar: None,
            layout: HcGpuLayout::Folded {
                down_and_inject: folded_w,
            },
        };
        let mut budget = PlanarRepackBudget::with_max_extra_bytes(64 * 1024 * 1024);
        {
            let enc = device.encode().unwrap();
            gpu_w.repack_to_planar(&device, &enc, &mut budget).unwrap();
            enc.finish().unwrap();
        }

        // Compute CPU reference after residual inject + HC mix.
        let mut injected = hyper_in.clone();
        for t in 0..tokens {
            for s in 0..hc_count {
                let w = prev_inj[t * hc_count + s];
                for d in 0..hidden_size {
                    injected[(t * hc_count + s) * hidden_size + d] +=
                        w * branch[t * hidden_size + d];
                }
            }
        }
        let cpu_w = HcCpuWeights {
            hc_count,
            hidden_size,
            hc_lowrank,
            rms_norm_eps: eps,
            hc_norm,
            input_mix_up: up_f32,
            layout: HcCpuLayout::Folded {
                down_and_inject: folded_f32,
            },
        };
        let cpu_out = hc_mix_cpu(&cpu_w, &injected, tokens).unwrap();

        let instrument = std::sync::Arc::new(metal::attribution::Instrument::new());
        let setting = metal::attribution::Setting {
            instrument: instrument.clone(),
            split: metal::attribution::Split::Off,
            wait_each: false,
        };
        let staged = metal::attribution::with_setting(setting, || {
            let enc = device.encode().unwrap();
            let target = gpu_w.preferred_norm_target(tokens, false, false, false, &enc, &scratch);
            assert!(
                matches!(target, Some(HcNormF16Target::RawF16Only { .. })),
                "Folded planar Q8 at tokens=8 must select RawF16Only norm target"
            );
            let mut undersized = HcGpuScratch::new(&device, 1, hc_count, hidden_size, hc_lowrank)
                .expect("undersized scratch");
            undersized.linear_activation = scratch.linear_activation.clone();
            let fallback_target =
                gpu_w.preferred_norm_target(tokens, false, false, false, &enc, &undersized);
            assert!(
                !matches!(fallback_target, Some(HcNormF16Target::RawF16Only { .. })),
                "undersized down_raw/down_act scratch must decline RawF16Only so FP32 normed is populated"
            );
            let norm_f16 = encode_hc_inject_and_rmsnorm_ext(
                &enc,
                tokens,
                hc_count,
                hidden_size,
                eps,
                0,
                false,
                &hyper_in_buf,
                &branch_buf,
                &prev_inj_buf,
                &gpu_w.hc_norm_one_centered,
                &hyper_out_buf,
                &scratch.normed,
                target,
            )
            .unwrap();
            let res = encode_hc_mix_prefill_with_options(
                &enc,
                &gpu_w,
                tokens,
                &hyper_out_buf,
                &mixed_buf,
                Some(&inject_buf),
                &scratch,
                true,
                norm_f16,
                false,
                None,
                Some((&mixed_f16_buf, &mixed_f16_scales)),
                None,
            )
            .unwrap();
            enc.finish().unwrap();
            res
        });

        assert!(matches!(staged, Some(StagedAct::RawF16(_))));
        let dispatches = &instrument.take_forwards()[0].kernel_dispatches;
        assert_eq!(
            dispatches
                .get(Q8_PLANAR_HC_DOWN_SILU_INJECT_TENSOR_R8_SK8_KERNEL)
                .copied()
                .unwrap_or(0),
            1,
            "planar Q8 r8 must dispatch down_silu_inject_r8_sk8: {dispatches:?}"
        );
        assert_eq!(
            dispatches
                .get(HC_UP_GATED_MIX_PLANAR_Q8_R8_KERNEL)
                .copied()
                .unwrap_or(0),
            1,
            "planar Q8 r8 must dispatch hc_up_gated_mix_planar_q8_r8: {dispatches:?}"
        );
        assert_eq!(
            dispatches
                .get(HC_SPLIT_SILU_INJECT_TO_F16_KERNEL)
                .copied()
                .unwrap_or(0),
            0,
            "planar Q8 r8 must eliminate hc_split_silu_inject_to_f16: {dispatches:?}"
        );
        let got_mixed = read_buffer_f32(&mixed_buf, tokens * hidden_size).unwrap();
        let got_inj = read_buffer_f32(&inject_buf, tokens * hc_count).unwrap();
        assert!(
            max_abs_diff(&got_mixed, &cpu_out.mixed) < 2.5e-2,
            "planar Q8 r8 mixed max_abs={}",
            max_abs_diff(&got_mixed, &cpu_out.mixed)
        );
        assert!(
            max_abs_diff(&got_inj, cpu_out.inject_weights.as_ref().unwrap()) < 2.5e-2,
            "planar Q8 r8 inject max_abs={}",
            max_abs_diff(&got_inj, cpu_out.inject_weights.as_ref().unwrap())
        );
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn apple8_skinny_bf16_uses_row_f32_and_pair_without_dflash_matmul() {
        // Open a device WITHOUT `bf16_matmul`, `bf16_matmul_row` (which auto-loads
        // `bf16_matmul_tensor` on Apple10), `bf16_matmul_tensor*`, or
        // `bf16_matmul_bfloat_mma` so `supports_bf16_tensor_matmul() == false`,
        // `supports_bf16_bfloat_mma() == false`, `supports_bf16_multi_proj() == true`,
        // and any accidental fallback to `dflash::bf16_matmul` fails immediately.
        let mut kernels: Vec<&'static str> = vec![
            "bf16_matmul_row_f32",
            BF16_MATMUL_F32_MMA_R8_KERNEL,
            "bf16_matmul_row_pair",
            "bf16_matmul_row_triple",
            "bf16_matmul_row_quad",
        ];
        kernels.extend_from_slice(BF16_SPLITK_KERNELS);
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        assert!(!device.supports_bf16_bfloat_mma());
        assert!(!device.supports_bf16_tensor_matmul());

        let rows = 4usize;
        let in_features = 2560usize;
        let mut x_host = vec![0.0f32; rows * in_features];
        for (idx, dst) in x_host.iter_mut().enumerate() {
            *dst = (((idx * 37 + 11) % 251) as f32 - 125.0) * 0.008;
        }
        let x_buf = buffer_from_f32(&device, &x_host).unwrap();
        let scratch_act = device
            .buffer(rows * in_features * size_of::<f32>())
            .unwrap();

        let make_bf16_weight = |out_f: usize, in_f: usize, seed: usize| {
            let mut w_f32 = vec![0.0f32; out_f * in_f];
            let mut w_bytes = Vec::with_capacity(out_f * in_f * 2);
            for (idx, dst) in w_f32.iter_mut().enumerate() {
                let raw = (((idx * 53 + seed * 19 + 7) % 199) as f32 - 99.0) * 0.006;
                let bits = crate::weights::f32_to_bf16_rne(raw);
                *dst = crate::weights::bf16_to_f32(bits);
                w_bytes.extend_from_slice(&bits.to_le_bytes());
            }
            let buf = device.buffer_from_bytes(&w_bytes).unwrap();
            (
                w_f32,
                GpuLinearWeight::Bf16 {
                    out_features: out_f,
                    in_features: in_f,
                    weight: buf,
                },
            )
        };

        let run_attributed = |f: &dyn Fn()| {
            let instrument = std::sync::Arc::new(metal::attribution::Instrument::new());
            let setting = metal::attribution::Setting {
                instrument: instrument.clone(),
                split: metal::attribution::Split::Off,
                wait_each: false,
            };
            metal::attribution::with_setting(setting, f);
            instrument.take_forwards().pop().unwrap().kernel_dispatches
        };

        // 1. Standalone single projections across canonical narrow & wide N.
        //    `N < 1024` routes to `bf16_matmul_row_f32`; `N >= 1024 && K % 32 == 0`
        //    routes to `bf16_matmul_f32_mma_r8`.
        for (idx, &out_f) in [4usize, 16, 256, 320, 2560].iter().enumerate() {
            let (w_f32, w_gpu) = make_bf16_weight(out_f, in_features, idx + 1);
            let expected = matmul_nt_cpu(&x_host, &w_f32, rows, out_f, in_features);
            let out_buf = device.buffer(rows * out_f * size_of::<f32>()).unwrap();

            let dispatches = run_attributed(&|| {
                let enc = device.encode().unwrap();
                let backend = encode_gpu_linear_with_w_tiled(
                    &enc,
                    rows,
                    &w_gpu,
                    &x_buf,
                    &out_buf,
                    Some(&scratch_act),
                    None,
                    None,
                    None,
                )
                .unwrap();
                assert_eq!(backend, LinearBackend::Bf16Row);
                enc.finish().unwrap();
            });

            assert_eq!(
                dispatches.get("bf16_matmul").copied().unwrap_or(0),
                0,
                "N={out_f} must never call dflash::bf16_matmul: {dispatches:?}"
            );
            assert_eq!(
                dispatches
                    .get("bf16_matmul_splitk_partial")
                    .copied()
                    .unwrap_or(0),
                0,
                "N={out_f} must not fall into 2-pass bf16_matmul_splitk at M=4: {dispatches:?}"
            );
            let expected_kernel = if out_f >= 1024 {
                BF16_MATMUL_F32_MMA_R8_KERNEL
            } else {
                "bf16_matmul_row_f32"
            };
            assert_eq!(
                dispatches.get(expected_kernel).copied().unwrap_or(0),
                1,
                "N={out_f} must route to {expected_kernel}: {dispatches:?}"
            );

            let got = read_buffer_f32(&out_buf, rows * out_f).unwrap();
            let err = max_abs_diff(&got, &expected);
            assert!(
                err < 1e-3,
                "{expected_kernel} parity failed at M={rows} N={out_f} K={in_features}: max_abs={err}"
            );
        }

        // 2. Small L2-resident sibling pair (`router [256, 2560]` + `shared_gate [1, 2560]`)
        //    must fuse into ONE `bf16_matmul_row_pair` dispatch at M = 4.
        let (w_r_f32, w_r_gpu) = make_bf16_weight(256, in_features, 11);
        let (w_s_f32, w_s_gpu) = make_bf16_weight(1, in_features, 12);
        let exp_r = matmul_nt_cpu(&x_host, &w_r_f32, rows, 256, in_features);
        let exp_s = matmul_nt_cpu(&x_host, &w_s_f32, rows, 1, in_features);
        let out_r = device.buffer(rows * 256 * size_of::<f32>()).unwrap();
        let out_s = device.buffer(rows * size_of::<f32>()).unwrap();

        let dispatches = run_attributed(&|| {
            let enc = device.encode().unwrap();
            encode_gpu_linear_pair_with_w_tiled(
                &enc,
                rows,
                &x_buf,
                &w_r_gpu,
                &out_r,
                &w_s_gpu,
                &out_s,
                Some(&scratch_act),
                None,
                None,
            )
            .unwrap();
            enc.finish().unwrap();
        });
        assert_eq!(
            dispatches.get("bf16_matmul_row_pair").copied().unwrap_or(0),
            1,
            "L2-resident router+shared_gate pair must fuse into bf16_matmul_row_pair: {dispatches:?}"
        );
        assert_eq!(dispatches.get("bf16_matmul").copied().unwrap_or(0), 0);
        let got_r = read_buffer_f32(&out_r, rows * 256).unwrap();
        let got_s = read_buffer_f32(&out_s, rows).unwrap();
        assert!(max_abs_diff(&got_r, &exp_r) < 1e-3);
        assert!(max_abs_diff(&got_s, &exp_s) < 1e-3);

        // 3. Large multi-MB sibling pair (`hc_down [320, 4096]` + `hc_inject [4, 4096]`,
        //    `2.53 MiB > 2 MiB`) must stay on 1x-weight-read `bf16_matmul_row_f32` per leg.
        let hc_in = 4096usize;
        let mut x_hc = vec![0.0f32; rows * hc_in];
        for (idx, dst) in x_hc.iter_mut().enumerate() {
            *dst = (((idx * 29 + 5) % 211) as f32 - 105.0) * 0.005;
        }
        let x_hc_buf = buffer_from_f32(&device, &x_hc).unwrap();
        let (w_d_f32, w_d_gpu) = make_bf16_weight(320, hc_in, 21);
        let (w_i_f32, w_i_gpu) = make_bf16_weight(4, hc_in, 22);
        let exp_d = matmul_nt_cpu(&x_hc, &w_d_f32, rows, 320, hc_in);
        let exp_i = matmul_nt_cpu(&x_hc, &w_i_f32, rows, 4, hc_in);
        let out_d = device.buffer(rows * 320 * size_of::<f32>()).unwrap();
        let out_i = device.buffer(rows * 4 * size_of::<f32>()).unwrap();

        let dispatches = run_attributed(&|| {
            let enc = device.encode().unwrap();
            encode_gpu_linear_pair_with_w_tiled(
                &enc,
                rows,
                &x_hc_buf,
                &w_d_gpu,
                &out_d,
                &w_i_gpu,
                &out_i,
                Some(&scratch_act),
                None,
                None,
            )
            .unwrap();
            enc.finish().unwrap();
        });
        assert_eq!(
            dispatches.get("bf16_matmul_row_f32").copied().unwrap_or(0),
            2,
            "multi-MB hc_down+hc_inject pair must use 1x-weight-read bf16_matmul_row_f32: {dispatches:?}"
        );
        assert_eq!(dispatches.get("bf16_matmul").copied().unwrap_or(0), 0);
        let got_d = read_buffer_f32(&out_d, rows * 320).unwrap();
        let got_i = read_buffer_f32(&out_i, rows * 4).unwrap();
        assert!(max_abs_diff(&got_d, &exp_d) < 1e-3);
        assert!(max_abs_diff(&got_i, &exp_i) < 1e-3);
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn apple8_skinny_bf16_mma_r8_and_widened_splitk_parity() {
        let kernels: &[&str] = &[
            BF16_MATMUL_F32_MMA_R8_KERNEL,
            "bf16_matmul_row_f32",
            "f32_matmul_row",
        ];
        let Ok(device) = Device::open(kernels) else {
            return;
        };

        // 1. PSO occupancy & exact static TG SRAM check for `bf16_matmul_f32_mma_r8`.
        let max_tg = device
            .max_threads_per_threadgroup(BF16_MATMUL_F32_MMA_R8_KERNEL)
            .expect("bf16_matmul_f32_mma_r8 PSO missing");
        let sram = device
            .kernel_static_threadgroup_memory_length(BF16_MATMUL_F32_MMA_R8_KERNEL)
            .expect("bf16_matmul_f32_mma_r8 SRAM missing");
        println!(
            "{BF16_MATMUL_F32_MMA_R8_KERNEL}: max_threads_per_threadgroup={max_tg}, static_tg_mem={sram} B"
        );
        assert!(
            max_tg >= 256,
            "{BF16_MATMUL_F32_MMA_R8_KERNEL} occupancy regression: {max_tg} < 256"
        );
        assert_eq!(sram, 5_760, "expected 5,760 B static TG SRAM");

        let make_bf16 = |out_f: usize, in_f: usize, seed: usize| {
            let mut w_f32 = vec![0.0f32; out_f * in_f];
            let mut w_bytes = Vec::with_capacity(out_f * in_f * 2);
            for (idx, dst) in w_f32.iter_mut().enumerate() {
                let raw = (((idx * 41 + seed * 17 + 3) % 199) as f32 - 99.0) * 0.005;
                let bits = crate::weights::f32_to_bf16_rne(raw);
                *dst = crate::weights::bf16_to_f32(bits);
                w_bytes.extend_from_slice(&bits.to_le_bytes());
            }
            let buf = device.buffer_from_bytes(&w_bytes).unwrap();
            (w_f32, buf)
        };
        let make_x = |rows: usize, in_f: usize, seed: usize| {
            let mut x = vec![0.0f32; rows * in_f];
            for (idx, dst) in x.iter_mut().enumerate() {
                *dst = (((idx * 37 + seed * 13 + 7) % 251) as f32 - 125.0) * 0.006;
            }
            let buf = buffer_from_f32(&device, &x).unwrap();
            (x, buf)
        };

        // 2. Exact FP32 parity for `bf16_matmul_f32_mma_r8` across
        //    `rows in {2, 3, 4, 8}`, `out_features in {320, 2560, 10240}`, `in_features in {320, 2560}`.
        let mma_r8_cases: &[(usize, usize, usize)] = &[
            (2, 320, 320),
            (3, 2560, 320),
            (4, 10240, 320),
            (8, 10240, 320),
            (2, 2560, 2560),
            (4, 320, 2560),
            (8, 2560, 2560),
        ];
        for (idx, &(rows, out_f, in_f)) in mma_r8_cases.iter().enumerate() {
            let (x_host, x_buf) = make_x(rows, in_f, idx + 1);
            let (w_f32, w_buf) = make_bf16(out_f, in_f, idx + 101);
            let expected = matmul_nt_cpu(&x_host, &w_f32, rows, out_f, in_f);
            let out_buf = device.buffer(rows * out_f * size_of::<f32>()).unwrap();

            let enc = device.encode().unwrap();
            encode_bf16_matmul_f32_mma_r8(&enc, rows, out_f, in_f, &x_buf, &w_buf, &out_buf)
                .unwrap();
            enc.finish().unwrap();

            let got = read_buffer_f32(&out_buf, rows * out_f).unwrap();
            let err = max_abs_diff(&got, &expected);
            assert!(
                err < 1e-3,
                "bf16_matmul_f32_mma_r8 parity failed at M={rows} N={out_f} K={in_f}: max_abs={err}"
            );
        }

        // 3. Exact FP32 parity for widened `split_k` + `tile_rows <= 4` fast path in both
        //    `bf16_matmul_row_f32` and `f32_matmul_row`.
        let row_cases: &[(usize, usize, usize)] = &[
            (4, 320, 10240),
            (4, 10240, 320),
            (4, 256, 2560),
            (4, 4, 10240),
            (7, 320, 10240),
        ];
        for (idx, &(rows, out_f, in_f)) in row_cases.iter().enumerate() {
            let (x_host, x_buf) = make_x(rows, in_f, idx + 201);
            let (w_f32, w_bf16_buf) = make_bf16(out_f, in_f, idx + 301);
            let w_f32_buf = buffer_from_f32(&device, &w_f32).unwrap();
            let expected = matmul_nt_cpu(&x_host, &w_f32, rows, out_f, in_f);

            let out_bf16 = device.buffer(rows * out_f * size_of::<f32>()).unwrap();
            let out_f32 = device.buffer(rows * out_f * size_of::<f32>()).unwrap();
            let enc = device.encode().unwrap();
            encode_bf16_matmul_row_f32(&enc, rows, out_f, in_f, &x_buf, &w_bf16_buf, &out_bf16)
                .unwrap();
            encode_f32_matmul_row(&enc, rows, out_f, in_f, &x_buf, &w_f32_buf, &out_f32).unwrap();
            enc.finish().unwrap();

            let got_bf16 = read_buffer_f32(&out_bf16, rows * out_f).unwrap();
            let got_f32 = read_buffer_f32(&out_f32, rows * out_f).unwrap();
            let err_bf16 = max_abs_diff(&got_bf16, &expected);
            let err_f32 = max_abs_diff(&got_f32, &expected);
            assert!(
                err_bf16 < 2e-3,
                "bf16_matmul_row_f32 parity failed at M={rows} N={out_f} K={in_f}: max_abs={err_bf16}"
            );
            assert!(
                err_f32 < 2e-3,
                "f32_matmul_row parity failed at M={rows} N={out_f} K={in_f}: max_abs={err_f32}"
            );
        }
    }
}
