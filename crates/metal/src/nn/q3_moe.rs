//! Model-agnostic host dispatch wrappers, 1:1 `#[repr(C)]` parameter structs,
//! and exact CPU FP64 references for dual-tier affine `Q3G64` (3-bit unsigned
//! packed + per-64 `BF16` scales & biases) grouped 512-expert single-matrix MoE
//! kernels (`nn_moe_q3.metal` in `genie.metallib`, `nn_moe_q3_tensor.metal` in
//! `genie-tensor.metallib`).

#![forbid(unsafe_code)]

use std::mem::size_of;

use super::loop_ops::{
    check_buf_align16, check_buf_bytes, MoeActivationKind, MoeCombineParams, MoeGroupedWorkspace,
    MoePlanParams, MAX_MOE_EXPERTS, MAX_MOE_EXPERTS_BASE, MAX_MOE_TOPK,
    MOE_PLAN_INDIRECT_GEMV_E512_KERNEL, MOE_SCAN_E512_KERNEL,
};
use super::mxfp4::clamped_squared_relu_f64;
use super::relpos_prefill::{encode_moe_gather_x_half, MoeTensorPrefillScratch};
use super::{Buffer, Encoder, GpuError};

/// Affine Q3G64 quantization group size (`64` weights per `BF16` scale & bias pair).
pub const Q3_G64_GROUP_SIZE: usize = 64;

/// Number of packed `u32` words per 64-weight Q3G64 group (`2` half-groups of `3` words).
pub const Q3_G64_WORDS_PER_GROUP: usize = 6;

/// Packed weight byte length per 64-weight Q3G64 group (`24` bytes).
pub const Q3_G64_PACKED_BYTES_PER_GROUP: usize = 6 * core::mem::size_of::<u32>();

/// Library stem for universal Metal 3 affine Q3G64 single-matrix MoE kernels (`genie.metallib`).
pub const MOE_Q3_SINGLE_KERNEL_STEM: &str = "nn_moe_q3";

/// Library stem for Apple10+ Metal 4 affine Q3G64 single-matrix MoE TensorOps kernels
/// (`genie-tensor.metallib`).
pub const MOE_Q3_SINGLE_TENSOR_KERNEL_STEM: &str = "nn_moe_q3_tensor";

/// Universal Metal 3 indirect MoE `w1` single-matrix Q3G64 GEMV (`M = 1`, `16` cols/TG).
pub const MOE_GEMV_W1_SINGLE_Q3_G64_R1_KERNEL: &str = "moe_gemv_w1_single_q3_g64_r1";
/// Universal Metal 3 high-occupancy `16` cols/TG indirect MoE `w1` Q3G64 GEMV (`M = 2..=4`).
pub const MOE_GEMV_W1_SINGLE_Q3_G64_R4_KERNEL: &str = "moe_gemv_w1_single_q3_g64_r4";
/// Universal Metal 3 indirect MoE `w1` single-matrix Q3G64 GEMV (`M = 5..=8`, `16` cols/TG).
pub const MOE_GEMV_W1_SINGLE_Q3_G64_R8_KERNEL: &str = "moe_gemv_w1_single_q3_g64_r8";
/// Universal Metal 3 indirect MoE `w1` single-matrix Q3G64 GEMV (`M = 9..=16`, `16` cols/TG).
pub const MOE_GEMV_W1_SINGLE_Q3_G64_KERNEL: &str = "moe_gemv_w1_single_q3_g64";

/// Universal Metal 3 indirect MoE `w2` Q3G64 GEMV (`M = 1`, `8` cols/TG).
pub const MOE_GEMV_W2_Q3_G64_R1_KERNEL: &str = "moe_gemv_w2_q3_g64_r1";
/// Universal Metal 3 indirect MoE `w2` Q3G64 GEMV (`M = 2..=8`, `8` cols/TG).
pub const MOE_GEMV_W2_Q3_G64_R8_KERNEL: &str = "moe_gemv_w2_q3_g64_r8";
/// Universal Metal 3 indirect MoE `w2` Q3G64 GEMV (`M = 9..=16`, `8` cols/TG).
pub const MOE_GEMV_W2_Q3_G64_KERNEL: &str = "moe_gemv_w2_q3_g64";

/// Universal Metal 3 fused `w2` Q3G64 GEMV + atomic-accumulate combine (`M = 1`, `16` cols/TG).
pub const MOE_GEMV_W2_COMBINE_Q3_G64_R1_KERNEL: &str = "moe_gemv_w2_combine_q3_g64_r1";
/// Universal Metal 3 fused `w2` Q3G64 GEMV + atomic-accumulate combine (`M = 2..=4`, `16` cols/TG).
pub const MOE_GEMV_W2_COMBINE_Q3_G64_R4_KERNEL: &str = "moe_gemv_w2_combine_q3_g64_r4";
/// Universal Metal 3 fused `w2` Q3G64 GEMV + atomic-accumulate combine (`M = 5..=8`, `16` cols/TG).
pub const MOE_GEMV_W2_COMBINE_Q3_G64_R8_KERNEL: &str = "moe_gemv_w2_combine_q3_g64_r8";
/// Universal Metal 3 fused `w2` Q3G64 GEMV + atomic-accumulate combine (`M = 9..=16`, `16` cols/TG).
pub const MOE_GEMV_W2_COMBINE_Q3_G64_KERNEL: &str = "moe_gemv_w2_combine_q3_g64";
/// Fast `float4` FP32 zero-initializer for `out` before `moe_gemv_w2_combine_q3_g64_*`.
pub const Q3_MOE_ZERO_F32_KERNEL: &str = "q3_moe_zero_f32";

/// Universal Metal 3 bucketed MoE `w1` single-matrix Q3G64 HMMA GEMM (`BM = 64`).
pub const MOE_GEMM_W1_SINGLE_Q3_G64_M64_KERNEL: &str = "moe_gemm_w1_single_q3_g64_m64";
/// Universal Metal 3 bucketed MoE `w1` single-matrix Q3G64 HMMA GEMM (`BM = 32`).
pub const MOE_GEMM_W1_SINGLE_Q3_G64_M32_KERNEL: &str = "moe_gemm_w1_single_q3_g64_m32";
/// Universal Metal 3 bucketed MoE `w1` single-matrix Q3G64 HMMA GEMM (`BM = 16`).
pub const MOE_GEMM_W1_SINGLE_Q3_G64_M16_KERNEL: &str = "moe_gemm_w1_single_q3_g64_m16";
/// Universal Metal 3 bucketed MoE `w2` Q3G64 HMMA GEMM (`BM = 64`).
pub const MOE_GEMM_W2_Q3_G64_M64_KERNEL: &str = "moe_gemm_w2_q3_g64_m64";
/// Universal Metal 3 bucketed MoE `w2` Q3G64 HMMA GEMM (`BM = 32`).
pub const MOE_GEMM_W2_Q3_G64_M32_KERNEL: &str = "moe_gemm_w2_q3_g64_m32";
/// Universal Metal 3 bucketed MoE `w2` Q3G64 HMMA GEMM (`BM = 16`).
pub const MOE_GEMM_W2_Q3_G64_M16_KERNEL: &str = "moe_gemm_w2_q3_g64_m16";

/// Apple10+ Metal 4 TensorOps bucketed MoE `w1` single-matrix Q3G64 GEMM (`BM = 64`).
pub const MOE_GEMM_W1_SINGLE_Q3_G64_TENSOR_M64_KERNEL: &str =
    "moe_gemm_w1_single_q3_g64_tensor_m64";
/// Apple10+ Metal 4 TensorOps bucketed MoE `w1` single-matrix Q3G64 GEMM (`BM = 32`).
pub const MOE_GEMM_W1_SINGLE_Q3_G64_TENSOR_M32_KERNEL: &str =
    "moe_gemm_w1_single_q3_g64_tensor_m32";
/// Apple10+ Metal 4 TensorOps bucketed MoE `w1` single-matrix Q3G64 GEMM (`BM = 16`).
pub const MOE_GEMM_W1_SINGLE_Q3_G64_TENSOR_M16_KERNEL: &str =
    "moe_gemm_w1_single_q3_g64_tensor_m16";
/// Apple10+ Metal 4 TensorOps bucketed MoE `w2` Q3G64 GEMM (`BM = 64`).
pub const MOE_GEMM_W2_Q3_G64_TENSOR_M64_KERNEL: &str = "moe_gemm_w2_q3_g64_tensor_m64";
/// Apple10+ Metal 4 TensorOps bucketed MoE `w2` Q3G64 GEMM (`BM = 32`).
pub const MOE_GEMM_W2_Q3_G64_TENSOR_M32_KERNEL: &str = "moe_gemm_w2_q3_g64_tensor_m32";
/// Apple10+ Metal 4 TensorOps bucketed MoE `w2` Q3G64 GEMM (`BM = 16`).
pub const MOE_GEMM_W2_Q3_G64_TENSOR_M16_KERNEL: &str = "moe_gemm_w2_q3_g64_tensor_m16";

/// Every universal Metal 3 kernel compiled from `nn_moe_q3.metal`.
pub const MOE_Q3_SINGLE_KERNELS: &[&str] = &[
    MOE_GEMV_W1_SINGLE_Q3_G64_R1_KERNEL,
    MOE_GEMV_W1_SINGLE_Q3_G64_R4_KERNEL,
    MOE_GEMV_W1_SINGLE_Q3_G64_R8_KERNEL,
    MOE_GEMV_W1_SINGLE_Q3_G64_KERNEL,
    MOE_GEMV_W2_Q3_G64_R1_KERNEL,
    MOE_GEMV_W2_Q3_G64_R8_KERNEL,
    MOE_GEMV_W2_Q3_G64_KERNEL,
    MOE_GEMV_W2_COMBINE_Q3_G64_R1_KERNEL,
    MOE_GEMV_W2_COMBINE_Q3_G64_R4_KERNEL,
    MOE_GEMV_W2_COMBINE_Q3_G64_R8_KERNEL,
    MOE_GEMV_W2_COMBINE_Q3_G64_KERNEL,
    Q3_MOE_ZERO_F32_KERNEL,
    MOE_GEMM_W1_SINGLE_Q3_G64_M64_KERNEL,
    MOE_GEMM_W1_SINGLE_Q3_G64_M32_KERNEL,
    MOE_GEMM_W1_SINGLE_Q3_G64_M16_KERNEL,
    MOE_GEMM_W2_Q3_G64_M64_KERNEL,
    MOE_GEMM_W2_Q3_G64_M32_KERNEL,
    MOE_GEMM_W2_Q3_G64_M16_KERNEL,
];

/// Every Apple10+ Metal 4 TensorOps kernel compiled from `nn_moe_q3_tensor.metal`.
pub const MOE_Q3_SINGLE_TENSOR_KERNELS: &[&str] = &[
    MOE_GEMM_W1_SINGLE_Q3_G64_TENSOR_M64_KERNEL,
    MOE_GEMM_W1_SINGLE_Q3_G64_TENSOR_M32_KERNEL,
    MOE_GEMM_W1_SINGLE_Q3_G64_TENSOR_M16_KERNEL,
    MOE_GEMM_W2_Q3_G64_TENSOR_M64_KERNEL,
    MOE_GEMM_W2_Q3_G64_TENSOR_M32_KERNEL,
    MOE_GEMM_W2_Q3_G64_TENSOR_M16_KERNEL,
];

/// Collect universal + optional Metal 4 TensorOps Q3G64 single-matrix MoE kernels.
pub fn required_moe_q3_single_kernels(include_tensor: bool) -> Vec<&'static str> {
    let mut out = MOE_Q3_SINGLE_KERNELS.to_vec();
    if include_tensor {
        out.extend_from_slice(MOE_Q3_SINGLE_TENSOR_KERNELS);
    }
    out
}

/// Exact `w1_tiles_per_expert` required by `moe_route_remap_plan_e512_f32` when pairing
/// with [`encode_moe_q3_g64_single_indirect_gemv_planned_combine`] (`16` cols/TG across `M = 1..=16`).
pub const fn moe_q3_g64_w1_tiles_per_expert(_num_tokens: usize, intermediate_size: usize) -> usize {
    intermediate_size.div_ceil(16)
}

/// Exact `w2_tiles_per_expert` required by `moe_route_remap_plan_e512_f32` when pairing
/// with `moe_gemv_w2_combine_q3_g64_*` (`16` cols/TG across all `M = 1..=16`).
pub const fn moe_q3_g64_w2_combine_tiles_per_expert(hidden_size: usize) -> usize {
    hidden_size.div_ceil(16)
}

/// Pack 64 unsigned 3-bit integers (`0..=7`) into `6` little-endian `u32` words
/// matching MLX `group_size=64, bits=3` bit-exactly.
pub fn pack_q3_g64_group(codes: &[u8; Q3_G64_GROUP_SIZE]) -> [u32; Q3_G64_WORDS_PER_GROUP] {
    let mut words = [0u32; Q3_G64_WORDS_PER_GROUP];
    for half in 0..2 {
        let c = &codes[half * 32..(half + 1) * 32];
        let mut u0 = 0u32;
        for (i, &val) in c[0..10].iter().enumerate() {
            u0 |= u32::from(val & 7) << (3 * i);
        }
        let c10 = u32::from(c[10] & 7);
        u0 |= (c10 & 3) << 30;
        let mut u1 = (c10 >> 2) & 1;
        for (i, &val) in c[11..21].iter().enumerate() {
            u1 |= u32::from(val & 7) << (3 * i + 1);
        }
        let c21 = u32::from(c[21] & 7);
        u1 |= (c21 & 1) << 31;
        let mut u2 = (c21 >> 1) & 3;
        for (i, &val) in c[22..32].iter().enumerate() {
            u2 |= u32::from(val & 7) << (3 * i + 2);
        }
        words[half * 3] = u0;
        words[half * 3 + 1] = u1;
        words[half * 3 + 2] = u2;
    }
    words
}

/// Unpack `6` little-endian `u32` words into 64 unsigned 3-bit integers (`0..=7`)
/// matching MLX `group_size=64, bits=3` bit-exactly.
pub fn unpack_q3_g64_group(words: &[u32; Q3_G64_WORDS_PER_GROUP]) -> [u8; Q3_G64_GROUP_SIZE] {
    let mut codes = [0u8; Q3_G64_GROUP_SIZE];
    for half in 0..2 {
        let u0 = words[half * 3];
        let u1 = words[half * 3 + 1];
        let u2 = words[half * 3 + 2];
        let base = half * 32;
        for i in 0..10 {
            codes[base + i] = ((u0 >> (3 * i)) & 7) as u8;
        }
        codes[base + 10] = (((u0 >> 30) & 3) | ((u1 & 1) << 2)) as u8;
        for i in 11..21 {
            codes[base + i] = ((u1 >> (3 * (i - 11) + 1)) & 7) as u8;
        }
        codes[base + 21] = (((u1 >> 31) & 1) | ((u2 & 3) << 1)) as u8;
        for i in 22..32 {
            codes[base + i] = ((u2 >> (3 * (i - 22) + 2)) & 7) as u8;
        }
    }
    codes
}

#[inline]
fn bf16_bytes_to_f64(lo: u8, hi: u8) -> f64 {
    let bits = u16::from_le_bytes([lo, hi]);
    f64::from(f32::from_bits(u32::from(bits) << 16))
}

/// Validate and lower single-matrix Q3 MoE activation kind (`ClampedSquaredRelu` or `Silu`).
fn q3_single_activation_raw(activation: MoeActivationKind) -> Result<(u32, f32), GpuError> {
    match activation {
        MoeActivationKind::ClampedSquaredRelu { .. } | MoeActivationKind::Silu => {
            let (act_kind, clamp_scale, _) = activation.as_raw()?;
            Ok((act_kind, clamp_scale))
        }
        other => Err(GpuError::Encode(format!(
            "Q3 single-matrix MoE kernels do not support activation {other:?}"
        ))),
    }
}

/// Exact FP64 reference for single-matrix MoE elementwise activation.
#[inline]
pub fn eval_single_act_f64(x: f64, activation: MoeActivationKind) -> f64 {
    match activation {
        MoeActivationKind::ClampedSquaredRelu { tanh_clamp_scale } => {
            clamped_squared_relu_f64(x, f64::from(tanh_clamp_scale))
        }
        MoeActivationKind::Silu => {
            if x.is_nan() {
                x
            } else if x < -80.0 {
                0.0
            } else if x > 80.0 {
                x
            } else {
                x / (1.0 + (-x).exp())
            }
        }
        other => panic!("eval_single_act_f64: unsupported single-matrix activation {other:?}"),
    }
}

/// Exact FP64 reference for affine Q3G64 matmul `Y[M, N] = X[M, K] @ W[N, K]^T`.
pub fn q3_g64_matmul_reference_f64(
    x: &[f64],
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    rows: usize,
    out_features: usize,
    in_features: usize,
) -> Vec<f64> {
    assert_eq!(in_features % Q3_G64_GROUP_SIZE, 0);
    let num_groups = in_features / Q3_G64_GROUP_SIZE;
    let packed_row_bytes = num_groups * Q3_G64_PACKED_BYTES_PER_GROUP;
    let sb_row_bytes = num_groups * size_of::<u16>();
    let mut out = vec![0.0_f64; rows * out_features];

    for m in 0..rows {
        let x_row = &x[m * in_features..(m + 1) * in_features];
        for n in 0..out_features {
            let w_row = &packed[n * packed_row_bytes..(n + 1) * packed_row_bytes];
            let s_row = &scales[n * sb_row_bytes..(n + 1) * sb_row_bytes];
            let b_row = &biases[n * sb_row_bytes..(n + 1) * sb_row_bytes];
            let mut acc = 0.0_f64;
            for g in 0..num_groups {
                let s = bf16_bytes_to_f64(s_row[g * 2], s_row[g * 2 + 1]);
                let b = bf16_bytes_to_f64(b_row[g * 2], b_row[g * 2 + 1]);
                let mut words = [0u32; Q3_G64_WORDS_PER_GROUP];
                let gb = g * Q3_G64_PACKED_BYTES_PER_GROUP;
                for (wi, dst) in words.iter_mut().enumerate() {
                    let off = gb + wi * size_of::<u32>();
                    *dst = u32::from_le_bytes([
                        w_row[off],
                        w_row[off + 1],
                        w_row[off + 2],
                        w_row[off + 3],
                    ]);
                }
                let q = unpack_q3_g64_group(&words);
                let k_base = g * Q3_G64_GROUP_SIZE;
                let mut g_dot = 0.0_f64;
                for (i, &code) in q.iter().enumerate() {
                    g_dot += x_row[k_base + i] * (s * f64::from(code) + b);
                }
                acc += g_dot;
            }
            out[m * out_features + n] = acc;
        }
    }
    out
}

metal_params! {
    /// Mirrors `struct Q3MoeExecParams` in `nn_moe_q3.metal` and
    /// `struct Q3MoeTensorExecParams` in `nn_moe_q3_tensor.metal`.
    struct Q3MoeExecParams {
        num_tokens: u32,
        hidden_size: u32,
        intermediate_size: u32,
        act_kind: u32,
        clamp_scale: f32,
        flags: u32,
        pad0: u32,
        pad1: u32,
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_q3_moe_wave_buffers(
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w1_biases: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    w2_biases: &Buffer,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    need_buckets: bool,
    uses_ws_inter_f32: bool,
    label: &str,
) -> Result<(), GpuError> {
    if num_tokens == 0 || num_tokens > ws.max_tokens {
        return Err(GpuError::Encode(format!(
            "{label} requires 1..={} tokens, got {num_tokens}",
            ws.max_tokens
        )));
    }
    if slot_count == 0 || slot_count > MAX_MOE_EXPERTS {
        return Err(GpuError::Encode(format!(
            "{label} requires slot_count in 1..={MAX_MOE_EXPERTS}, got {slot_count}"
        )));
    }
    if top_k == 0 || top_k > MAX_MOE_TOPK {
        return Err(GpuError::Encode(format!(
            "{label} requires top_k in 1..={MAX_MOE_TOPK}, got {top_k}"
        )));
    }
    if hidden_size == 0
        || intermediate_size == 0
        || !hidden_size.is_multiple_of(Q3_G64_GROUP_SIZE)
        || !intermediate_size.is_multiple_of(Q3_G64_GROUP_SIZE)
    {
        return Err(GpuError::Encode(format!(
            "{label} requires non-zero 64-aligned hidden_size ({hidden_size}) and intermediate_size ({intermediate_size})"
        )));
    }
    let total_assign = num_tokens
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode(format!("{label} total_assign overflow")))?;
    if wave_assign > total_assign {
        return Err(GpuError::Encode(format!(
            "{label} wave_assign ({wave_assign}) exceeds total_assign ({total_assign})"
        )));
    }
    check_buf_bytes(
        x,
        num_tokens * hidden_size * size_of::<f32>(),
        &format!("{label} x"),
    )?;
    check_buf_align16(x, &format!("{label} x"))?;
    check_buf_bytes(
        topk_ids_buf,
        total_assign * size_of::<u32>(),
        &format!("{label} topk_ids"),
    )?;
    check_buf_bytes(
        &ws.topk_weights,
        total_assign * size_of::<f32>(),
        &format!("{label} ws.topk_weights"),
    )?;
    check_buf_bytes(
        &ws.assign_to_grouped,
        total_assign * size_of::<u32>(),
        &format!("{label} ws.assign_to_grouped"),
    )?;
    check_buf_bytes(
        &ws.active_experts,
        slot_count * size_of::<u32>(),
        &format!("{label} ws.active_experts"),
    )?;
    check_buf_bytes(
        &ws.expert_offsets,
        (slot_count + 1) * size_of::<u32>(),
        &format!("{label} ws.expert_offsets"),
    )?;
    let w1_groups = hidden_size / Q3_G64_GROUP_SIZE;
    let w2_groups = intermediate_size / Q3_G64_GROUP_SIZE;
    check_buf_bytes(
        w1_packed,
        slot_count * intermediate_size * w1_groups * Q3_G64_PACKED_BYTES_PER_GROUP,
        &format!("{label} w1_packed"),
    )?;
    check_buf_bytes(
        w1_scales,
        slot_count * intermediate_size * w1_groups * size_of::<u16>(),
        &format!("{label} w1_scales"),
    )?;
    check_buf_bytes(
        w1_biases,
        slot_count * intermediate_size * w1_groups * size_of::<u16>(),
        &format!("{label} w1_biases"),
    )?;
    check_buf_bytes(
        w2_packed,
        slot_count * hidden_size * w2_groups * Q3_G64_PACKED_BYTES_PER_GROUP,
        &format!("{label} w2_packed"),
    )?;
    check_buf_bytes(
        w2_scales,
        slot_count * hidden_size * w2_groups * size_of::<u16>(),
        &format!("{label} w2_scales"),
    )?;
    check_buf_bytes(
        w2_biases,
        slot_count * hidden_size * w2_groups * size_of::<u16>(),
        &format!("{label} w2_biases"),
    )?;
    if !w1_packed.span_offset().is_multiple_of(size_of::<u32>())
        || !w2_packed.span_offset().is_multiple_of(size_of::<u32>())
    {
        return Err(GpuError::Encode(format!(
            "{label} w1_packed/w2_packed must be 4-byte aligned"
        )));
    }
    if wave_assign > 0 {
        check_buf_bytes(
            &ws.grouped_tokens,
            wave_assign * size_of::<u32>(),
            &format!("{label} ws.grouped_tokens"),
        )?;
        check_buf_bytes(
            &ws.grouped_weights,
            wave_assign * size_of::<f32>(),
            &format!("{label} ws.grouped_weights"),
        )?;
        if uses_ws_inter_f32 {
            check_buf_bytes(
                &ws.inter_buf,
                wave_assign * intermediate_size * size_of::<f32>(),
                &format!("{label} ws.inter_buf"),
            )?;
            check_buf_align16(&ws.inter_buf, &format!("{label} ws.inter_buf"))?;
        }
        check_buf_bytes(
            &ws.expert_y,
            wave_assign * hidden_size * size_of::<f32>(),
            &format!("{label} ws.expert_y"),
        )?;
    }
    if need_buckets {
        check_buf_bytes(
            &ws.expert_counts,
            slot_count * size_of::<u32>(),
            &format!("{label} ws.expert_counts"),
        )?;
        let min_tiles_64 = (wave_assign / 64) + slot_count + 1;
        check_buf_bytes(
            &ws.tiles_64,
            min_tiles_64 * size_of::<[u32; 4]>(),
            &format!("{label} ws.tiles_64"),
        )?;
        check_buf_bytes(
            &ws.tiles_32,
            (slot_count + 1) * size_of::<[u32; 4]>(),
            &format!("{label} ws.tiles_32"),
        )?;
        check_buf_bytes(
            &ws.tiles_16,
            (slot_count + 1) * size_of::<[u32; 4]>(),
            &format!("{label} ws.tiles_16"),
        )?;
        check_buf_bytes(
            &ws.indirect_args,
            18 * size_of::<u32>(),
            &format!("{label} indirect_args"),
        )?;
    } else {
        check_buf_bytes(
            &ws.indirect_args,
            6 * size_of::<u32>(),
            &format!("{label} indirect_args"),
        )?;
    }
    Ok(())
}

fn encode_moe_combine_f32(
    encoder: &Encoder<'_>,
    ws: &MoeGroupedWorkspace,
    out: &Buffer,
    num_tokens: usize,
    hidden_size: usize,
    top_k: usize,
) -> Result<(), GpuError> {
    check_buf_bytes(
        out,
        num_tokens * hidden_size * size_of::<f32>(),
        "q3 moe out",
    )?;
    let use_vec4 = hidden_size.is_multiple_of(4)
        && ws.expert_y.span_offset().is_multiple_of(16)
        && out.span_offset().is_multiple_of(16);
    let comb_params = MoeCombineParams {
        num_tokens: num_tokens as u32,
        hidden_size: hidden_size as u32,
        top_k: top_k as u32,
        use_vec4: u32::from(use_vec4),
    };
    encoder.bind(0, &ws.expert_y);
    encoder.bind(1, &ws.assign_to_grouped);
    encoder.bind(2, out);
    encoder.set_bytes(3, comb_params.as_bytes());
    encoder.dispatch(
        "moe_combine_topk_f32",
        if use_vec4 {
            hidden_size / 4
        } else {
            hidden_size
        },
        num_tokens,
        1,
    )
}

/// Encode partial-wave indirect single-matrix affine Q3G64 MoE GEMV (`M <= 16`):
/// `plan -> w1 (single + act) -> w2 (weighted)`, leaving `[wave_assign, hidden_size]`
/// FP32 rows in `ws.expert_y` without running `moe_combine_topk_f32`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_q3_g64_single_indirect_gemv_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w1_biases: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    w2_biases: &Buffer,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    if num_tokens == 0 || num_tokens > 16 || num_tokens > ws.max_tokens {
        return Err(GpuError::Encode(format!(
            "Q3G64 indirect MoE GEMV wave requires 1..=16 tokens (ws max {}), got {num_tokens}",
            ws.max_tokens
        )));
    }
    validate_q3_moe_wave_buffers(
        topk_ids_buf,
        x,
        w1_packed,
        w1_scales,
        w1_biases,
        w2_packed,
        w2_scales,
        w2_biases,
        ws,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        false,
        true,
        "q3 moe gemv wave",
    )?;
    let (act_kind, clamp_scale) = q3_single_activation_raw(activation)?;
    if wave_assign == 0 {
        return Ok(());
    }

    let w13_groups_x = moe_q3_g64_w1_tiles_per_expert(num_tokens, intermediate_size);
    let plan_params = MoePlanParams {
        num_tokens: num_tokens as u32,
        num_experts: slot_count as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: w13_groups_x as u32,
        w2_groups_x: hidden_size.div_ceil(8) as u32,
        max_tile_tokens: 0,
    };
    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.active_experts);
    encoder.bind(3, &ws.expert_offsets);
    encoder.bind(4, &ws.grouped_tokens);
    encoder.bind(5, &ws.grouped_weights);
    encoder.bind(6, &ws.assign_to_grouped);
    encoder.bind(7, &ws.indirect_args);
    encoder.set_bytes(8, plan_params.as_bytes());
    let (plan_kernel, plan_threads) = if slot_count <= MAX_MOE_EXPERTS_BASE {
        ("moe_plan_indirect_gemv", 256)
    } else {
        (MOE_PLAN_INDIRECT_GEMV_E512_KERNEL, 512)
    };
    encoder.dispatch_threadgroups(plan_kernel, 1, 1, plan_threads)?;
    encoder.memory_barrier_buffers();

    let params = Q3MoeExecParams {
        num_tokens: num_tokens as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        act_kind,
        clamp_scale,
        flags: 0,
        pad0: 0,
        pad1: 0,
    };

    let (w1_kernel, w2_kernel) = if num_tokens == 1 {
        (
            MOE_GEMV_W1_SINGLE_Q3_G64_R1_KERNEL,
            MOE_GEMV_W2_Q3_G64_R1_KERNEL,
        )
    } else if num_tokens <= 4 {
        (
            MOE_GEMV_W1_SINGLE_Q3_G64_R4_KERNEL,
            MOE_GEMV_W2_Q3_G64_R8_KERNEL,
        )
    } else if num_tokens <= 8 {
        (
            MOE_GEMV_W1_SINGLE_Q3_G64_R8_KERNEL,
            MOE_GEMV_W2_Q3_G64_R8_KERNEL,
        )
    } else {
        (MOE_GEMV_W1_SINGLE_Q3_G64_KERNEL, MOE_GEMV_W2_Q3_G64_KERNEL)
    };

    encoder.bind(0, x);
    encoder.bind(1, w1_packed);
    encoder.bind(2, w1_scales);
    encoder.bind(3, w1_biases);
    encoder.bind(4, &ws.active_experts);
    encoder.bind(5, &ws.expert_offsets);
    encoder.bind(6, &ws.grouped_tokens);
    encoder.bind(7, &ws.inter_buf);
    encoder.set_bytes(8, params.as_bytes());
    encoder.dispatch_threadgroups_indirect(w1_kernel, &ws.indirect_args, 0, 128)?;
    encoder.memory_barrier_buffers();

    encoder.bind(0, &ws.inter_buf);
    encoder.bind(1, w2_packed);
    encoder.bind(2, w2_scales);
    encoder.bind(3, w2_biases);
    encoder.bind(4, &ws.active_experts);
    encoder.bind(5, &ws.expert_offsets);
    encoder.bind(6, &ws.grouped_weights);
    encoder.bind(7, &ws.expert_y);
    encoder.set_bytes(8, params.as_bytes());
    encoder.dispatch_threadgroups_indirect(w2_kernel, &ws.indirect_args, 3 * size_of::<u32>(), 128)
}

/// Encode end-to-end indirect single-matrix affine Q3G64 MoE GEMV (`M <= 16`)
/// using an explicit `topk_ids_buf` and fusing `moe_combine_topk_f32` into `out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_q3_g64_single_indirect_gemv_with_ids(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w1_biases: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    w2_biases: &Buffer,
    ws: &MoeGroupedWorkspace,
    out: &Buffer,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    let total_assign = num_tokens
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode("q3 moe gemv total_assign overflow".into()))?;
    encode_moe_q3_g64_single_indirect_gemv_wave(
        encoder,
        topk_ids_buf,
        x,
        w1_packed,
        w1_scales,
        w1_biases,
        w2_packed,
        w2_scales,
        w2_biases,
        ws,
        num_tokens,
        slot_count,
        top_k,
        total_assign,
        hidden_size,
        intermediate_size,
        activation,
    )?;
    encoder.memory_barrier_buffers();
    encode_moe_combine_f32(encoder, ws, out, num_tokens, hidden_size, top_k)
}

/// Encode end-to-end indirect single-matrix affine Q3G64 MoE GEMV (`M <= 16`):
/// `plan -> w1 (single + act) -> w2 (weighted) -> combine_topk_f32 -> out`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_q3_g64_single_indirect_gemv(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w1_biases: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    w2_biases: &Buffer,
    ws: &MoeGroupedWorkspace,
    out: &Buffer,
    num_tokens: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    encode_moe_q3_g64_single_indirect_gemv_with_ids(
        encoder,
        &ws.topk_ids,
        x,
        w1_packed,
        w1_scales,
        w1_biases,
        w2_packed,
        w2_scales,
        w2_biases,
        ws,
        out,
        num_tokens,
        ws.num_experts,
        ws.top_k,
        ws.hidden_size,
        ws.intermediate_size,
        activation,
    )
}

/// Encode pre-planned single-matrix affine Q3G64 MoE GEMV (`M <= 16`) with fused atomic
/// `w2_combine` directly into `out [num_tokens, hidden_size]`, consuming indirect args
/// already populated by `moe_route_remap_plan_e512`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_q3_g64_single_indirect_gemv_planned_combine_buffers(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w1_biases: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    w2_biases: &Buffer,
    active_experts: &Buffer,
    expert_offsets: &Buffer,
    grouped_tokens: &Buffer,
    grouped_weights: &Buffer,
    inter_buf: &Buffer,
    w1_indirect_args: &Buffer,
    w1_indirect_offset_bytes: usize,
    w2_indirect_args: &Buffer,
    w2_indirect_offset_bytes: usize,
    out: &Buffer,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    if num_tokens == 0 || num_tokens > 16 {
        return Err(GpuError::Encode(format!(
            "Q3G64 planned combine MoE GEMV requires 1..=16 tokens, got {num_tokens}"
        )));
    }
    if slot_count == 0 || slot_count > MAX_MOE_EXPERTS || top_k == 0 || top_k > MAX_MOE_TOPK {
        return Err(GpuError::Encode(format!(
            "Q3G64 planned combine MoE GEMV invalid slot_count ({slot_count}) or top_k ({top_k})"
        )));
    }
    if hidden_size == 0
        || intermediate_size == 0
        || !hidden_size.is_multiple_of(Q3_G64_GROUP_SIZE)
        || !intermediate_size.is_multiple_of(Q3_G64_GROUP_SIZE)
    {
        return Err(GpuError::Encode(format!(
            "Q3G64 planned combine MoE GEMV requires non-zero 64-aligned hidden_size ({hidden_size}) and intermediate_size ({intermediate_size})"
        )));
    }
    let total_assign = num_tokens
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode("q3 planned combine total_assign overflow".into()))?;
    let w1_groups = hidden_size / Q3_G64_GROUP_SIZE;
    let w2_groups = intermediate_size / Q3_G64_GROUP_SIZE;
    check_buf_bytes(
        x,
        num_tokens * hidden_size * size_of::<f32>(),
        "q3 planned combine x",
    )?;
    check_buf_align16(x, "q3 planned combine x")?;
    check_buf_bytes(
        w1_packed,
        slot_count * intermediate_size * w1_groups * Q3_G64_PACKED_BYTES_PER_GROUP,
        "q3 planned combine w1_packed",
    )?;
    check_buf_bytes(
        w1_scales,
        slot_count * intermediate_size * w1_groups * size_of::<u16>(),
        "q3 planned combine w1_scales",
    )?;
    check_buf_bytes(
        w1_biases,
        slot_count * intermediate_size * w1_groups * size_of::<u16>(),
        "q3 planned combine w1_biases",
    )?;
    check_buf_bytes(
        w2_packed,
        slot_count * hidden_size * w2_groups * Q3_G64_PACKED_BYTES_PER_GROUP,
        "q3 planned combine w2_packed",
    )?;
    check_buf_bytes(
        w2_scales,
        slot_count * hidden_size * w2_groups * size_of::<u16>(),
        "q3 planned combine w2_scales",
    )?;
    check_buf_bytes(
        w2_biases,
        slot_count * hidden_size * w2_groups * size_of::<u16>(),
        "q3 planned combine w2_biases",
    )?;
    if !w1_packed.span_offset().is_multiple_of(size_of::<u32>())
        || !w2_packed.span_offset().is_multiple_of(size_of::<u32>())
    {
        return Err(GpuError::Encode(
            "q3 planned combine w1_packed/w2_packed must be 4-byte aligned".into(),
        ));
    }
    check_buf_bytes(
        active_experts,
        total_assign.min(slot_count) * size_of::<u32>(),
        "q3 planned combine active_experts",
    )?;
    check_buf_bytes(
        expert_offsets,
        (total_assign.min(slot_count) + 1) * size_of::<u32>(),
        "q3 planned combine expert_offsets",
    )?;
    check_buf_bytes(
        grouped_tokens,
        total_assign * size_of::<u32>(),
        "q3 planned combine grouped_tokens",
    )?;
    check_buf_bytes(
        grouped_weights,
        total_assign * size_of::<f32>(),
        "q3 planned combine grouped_weights",
    )?;
    check_buf_bytes(
        inter_buf,
        total_assign * intermediate_size * size_of::<f32>(),
        "q3 planned combine inter_buf",
    )?;
    check_buf_align16(inter_buf, "q3 planned combine inter_buf")?;
    let out_elems = num_tokens * hidden_size;
    check_buf_bytes(out, out_elems * size_of::<f32>(), "q3 planned combine out")?;
    let (act_kind, clamp_scale) = q3_single_activation_raw(activation)?;

    let params = Q3MoeExecParams {
        num_tokens: num_tokens as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        act_kind,
        clamp_scale,
        flags: 0,
        pad0: 0,
        pad1: 0,
    };

    let (w1_kernel, w2_kernel) = if num_tokens == 1 {
        (
            MOE_GEMV_W1_SINGLE_Q3_G64_R1_KERNEL,
            MOE_GEMV_W2_COMBINE_Q3_G64_R1_KERNEL,
        )
    } else if num_tokens <= 4 {
        (
            MOE_GEMV_W1_SINGLE_Q3_G64_R4_KERNEL,
            MOE_GEMV_W2_COMBINE_Q3_G64_R4_KERNEL,
        )
    } else if num_tokens <= 8 {
        (
            MOE_GEMV_W1_SINGLE_Q3_G64_R8_KERNEL,
            MOE_GEMV_W2_COMBINE_Q3_G64_R8_KERNEL,
        )
    } else {
        (
            MOE_GEMV_W1_SINGLE_Q3_G64_KERNEL,
            MOE_GEMV_W2_COMBINE_Q3_G64_KERNEL,
        )
    };

    // Zero `out` before atomic accumulation in `w2_combine`.
    encoder.bind(0, out);
    encoder.set_u32(1, out_elems as u32);
    encoder.dispatch_threadgroups(
        Q3_MOE_ZERO_F32_KERNEL,
        out_elems.div_ceil(4).div_ceil(256),
        1,
        256,
    )?;

    encoder.bind(0, x);
    encoder.bind(1, w1_packed);
    encoder.bind(2, w1_scales);
    encoder.bind(3, w1_biases);
    encoder.bind(4, active_experts);
    encoder.bind(5, expert_offsets);
    encoder.bind(6, grouped_tokens);
    encoder.bind(7, inter_buf);
    encoder.set_bytes(8, params.as_bytes());
    encoder.dispatch_threadgroups_indirect(
        w1_kernel,
        w1_indirect_args,
        w1_indirect_offset_bytes,
        128,
    )?;
    encoder.memory_barrier_buffers();

    encoder.bind(0, inter_buf);
    encoder.bind(1, w2_packed);
    encoder.bind(2, w2_scales);
    encoder.bind(3, w2_biases);
    encoder.bind(4, active_experts);
    encoder.bind(5, expert_offsets);
    encoder.bind(6, grouped_tokens);
    encoder.bind(7, grouped_weights);
    encoder.bind(8, out);
    encoder.set_bytes(9, params.as_bytes());
    encoder.dispatch_threadgroups_indirect(
        w2_kernel,
        w2_indirect_args,
        w2_indirect_offset_bytes,
        128,
    )
}

/// Convenience wrapper for [`encode_moe_q3_g64_single_indirect_gemv_planned_combine_buffers`]
/// targeting [`MoeGroupedWorkspace`] (`w1` indirect args at offset `0`, `w2` at offset `12`).
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_q3_g64_single_indirect_gemv_planned_combine(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w1_biases: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    w2_biases: &Buffer,
    ws: &MoeGroupedWorkspace,
    out: &Buffer,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    if num_tokens > ws.max_tokens {
        return Err(GpuError::Encode(format!(
            "Q3G64 planned combine MoE GEMV num_tokens ({num_tokens}) exceeds ws.max_tokens ({})",
            ws.max_tokens
        )));
    }
    encode_moe_q3_g64_single_indirect_gemv_planned_combine_buffers(
        encoder,
        x,
        w1_packed,
        w1_scales,
        w1_biases,
        w2_packed,
        w2_scales,
        w2_biases,
        &ws.active_experts,
        &ws.expert_offsets,
        &ws.grouped_tokens,
        &ws.grouped_weights,
        &ws.inter_buf,
        &ws.indirect_args,
        0,
        &ws.indirect_args,
        3 * size_of::<u32>(),
        out,
        num_tokens,
        slot_count,
        top_k,
        hidden_size,
        intermediate_size,
        activation,
    )
}

/// Encode partial-wave universal Metal 3 bucketed (`{64, 32, 16}`) single-matrix affine
/// Q3G64 MoE HMMA GEMM: `hist -> scan/bucket -> place -> w1 (single + act) -> w2 (weighted)`,
/// leaving `[wave_assign, hidden_size]` FP32 rows in `ws.expert_y`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_q3_g64_single_bucketed_mma_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w1_biases: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    w2_biases: &Buffer,
    ws: &MoeGroupedWorkspace,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    validate_q3_moe_wave_buffers(
        topk_ids_buf,
        x,
        w1_packed,
        w1_scales,
        w1_biases,
        w2_packed,
        w2_scales,
        w2_biases,
        ws,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        true,
        true,
        "q3 moe gemm wave",
    )?;
    let (act_kind, clamp_scale) = q3_single_activation_raw(activation)?;
    if wave_assign == 0 {
        return Ok(());
    }

    let plan_params = MoePlanParams {
        num_tokens: num_tokens as u32,
        num_experts: slot_count as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: intermediate_size.div_ceil(64) as u32,
        w2_groups_x: hidden_size.div_ceil(64) as u32,
        max_tile_tokens: 0,
    };
    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.expert_counts);
    encoder.set_bytes(2, plan_params.as_bytes());
    encoder.dispatch_threadgroups("moe_hist_experts", slot_count, 1, 128)?;
    encoder.memory_barrier_buffers();

    encoder.bind(0, &ws.expert_counts);
    encoder.bind(1, &ws.expert_offsets);
    encoder.bind(2, &ws.tiles_64);
    encoder.bind(3, &ws.tiles_32);
    encoder.bind(4, &ws.tiles_16);
    encoder.bind(5, &ws.indirect_args);
    encoder.set_bytes(6, plan_params.as_bytes());
    let (scan_kernel, scan_threads) = if slot_count <= MAX_MOE_EXPERTS_BASE {
        ("moe_scan_and_emit_buckets", 256)
    } else {
        (MOE_SCAN_E512_KERNEL, 512)
    };
    encoder.dispatch_threadgroups(scan_kernel, 1, 1, scan_threads)?;
    encoder.memory_barrier_buffers();

    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.expert_offsets);
    encoder.bind(3, &ws.grouped_tokens);
    encoder.bind(4, &ws.grouped_weights);
    encoder.bind(5, &ws.assign_to_grouped);
    encoder.set_bytes(6, plan_params.as_bytes());
    encoder.dispatch_threadgroups("moe_place_tokens", slot_count, 1, 32)?;
    encoder.memory_barrier_buffers();

    let params = Q3MoeExecParams {
        num_tokens: num_tokens as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        act_kind,
        clamp_scale,
        flags: 0,
        pad0: 0,
        pad1: 0,
    };

    let arg_stride = 3 * size_of::<u32>();
    let buckets = [
        (
            MOE_GEMM_W1_SINGLE_Q3_G64_M64_KERNEL,
            MOE_GEMM_W2_Q3_G64_M64_KERNEL,
            &ws.tiles_64,
            0,
            3 * arg_stride,
        ),
        (
            MOE_GEMM_W1_SINGLE_Q3_G64_M32_KERNEL,
            MOE_GEMM_W2_Q3_G64_M32_KERNEL,
            &ws.tiles_32,
            arg_stride,
            4 * arg_stride,
        ),
        (
            MOE_GEMM_W1_SINGLE_Q3_G64_M16_KERNEL,
            MOE_GEMM_W2_Q3_G64_M16_KERNEL,
            &ws.tiles_16,
            2 * arg_stride,
            5 * arg_stride,
        ),
    ];

    for (w1_k, _, tiles, w1_off, _) in buckets {
        encoder.bind(0, x);
        encoder.bind(1, w1_packed);
        encoder.bind(2, w1_scales);
        encoder.bind(3, w1_biases);
        encoder.bind(4, tiles);
        encoder.bind(5, &ws.grouped_tokens);
        encoder.bind(6, &ws.inter_buf);
        encoder.set_bytes(7, params.as_bytes());
        encoder.dispatch_threadgroups_indirect(w1_k, &ws.indirect_args, w1_off, 128)?;
    }
    encoder.memory_barrier_buffers();

    for (_, w2_k, tiles, _, w2_off) in buckets {
        encoder.bind(0, &ws.inter_buf);
        encoder.bind(1, w2_packed);
        encoder.bind(2, w2_scales);
        encoder.bind(3, w2_biases);
        encoder.bind(4, tiles);
        encoder.bind(5, &ws.grouped_weights);
        encoder.bind(6, &ws.expert_y);
        encoder.set_bytes(7, params.as_bytes());
        encoder.dispatch_threadgroups_indirect(w2_k, &ws.indirect_args, w2_off, 128)?;
    }
    Ok(())
}

/// Encode end-to-end universal Metal 3 bucketed (`{64, 32, 16}`) single-matrix affine
/// Q3G64 MoE GEMM using an explicit `topk_ids_buf`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_q3_g64_single_bucketed_mma_with_ids(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w1_biases: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    w2_biases: &Buffer,
    ws: &MoeGroupedWorkspace,
    out: &Buffer,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    let total_assign = num_tokens
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode("q3 moe gemm total_assign overflow".into()))?;
    encode_moe_q3_g64_single_bucketed_mma_wave(
        encoder,
        topk_ids_buf,
        x,
        w1_packed,
        w1_scales,
        w1_biases,
        w2_packed,
        w2_scales,
        w2_biases,
        ws,
        num_tokens,
        slot_count,
        top_k,
        total_assign,
        hidden_size,
        intermediate_size,
        activation,
    )?;
    encoder.memory_barrier_buffers();
    encode_moe_combine_f32(encoder, ws, out, num_tokens, hidden_size, top_k)
}

/// Encode end-to-end universal Metal 3 bucketed (`{64, 32, 16}`) single-matrix affine Q3G64 MoE GEMM.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_q3_g64_single_bucketed_mma(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w1_biases: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    w2_biases: &Buffer,
    ws: &MoeGroupedWorkspace,
    out: &Buffer,
    num_tokens: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    encode_moe_q3_g64_single_bucketed_mma_with_ids(
        encoder,
        &ws.topk_ids,
        x,
        w1_packed,
        w1_scales,
        w1_biases,
        w2_packed,
        w2_scales,
        w2_biases,
        ws,
        out,
        num_tokens,
        ws.num_experts,
        ws.top_k,
        ws.hidden_size,
        ws.intermediate_size,
        activation,
    )
}

/// Encode partial-wave Apple10+ Metal 4 TensorOps bucketed (`{64, 32, 16}`) single-matrix
/// affine Q3G64 MoE GEMM: `hist -> scan/bucket -> place -> gather_x_half -> w1 -> w2`,
/// leaving `[wave_assign, hidden_size]` FP32 rows in `ws.expert_y`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_q3_g64_single_bucketed_tensor_wave(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w1_biases: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    w2_biases: &Buffer,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    wave_assign: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    validate_q3_moe_wave_buffers(
        topk_ids_buf,
        x,
        w1_packed,
        w1_scales,
        w1_biases,
        w2_packed,
        w2_scales,
        w2_biases,
        ws,
        num_tokens,
        slot_count,
        top_k,
        wave_assign,
        hidden_size,
        intermediate_size,
        true,
        false,
        "q3 tensor moe wave",
    )?;
    if wave_assign > scratch.max_assign()
        || hidden_size != scratch.hidden_size()
        || intermediate_size > scratch.max_inter_cols()
    {
        return Err(GpuError::Encode(
            "MoeTensorPrefillScratch incompatible with Q3G64 TensorOps MoE shape".into(),
        ));
    }
    check_buf_align16(&scratch.x_grouped_half, "q3 tensor moe x_grouped_half")?;
    check_buf_align16(
        &scratch.inter_padded_half,
        "q3 tensor moe inter_padded_half",
    )?;
    let (act_kind, clamp_scale) = q3_single_activation_raw(activation)?;
    if wave_assign == 0 {
        return Ok(());
    }

    let plan_params = MoePlanParams {
        num_tokens: num_tokens as u32,
        num_experts: slot_count as u32,
        top_k: top_k as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        w13_groups_x: intermediate_size.div_ceil(64) as u32,
        w2_groups_x: hidden_size.div_ceil(64) as u32,
        max_tile_tokens: 0,
    };
    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.expert_counts);
    encoder.set_bytes(2, plan_params.as_bytes());
    encoder.dispatch_threadgroups("moe_hist_experts", slot_count, 1, 128)?;
    encoder.memory_barrier_buffers();

    encoder.bind(0, &ws.expert_counts);
    encoder.bind(1, &ws.expert_offsets);
    encoder.bind(2, &ws.tiles_64);
    encoder.bind(3, &ws.tiles_32);
    encoder.bind(4, &ws.tiles_16);
    encoder.bind(5, &ws.indirect_args);
    encoder.set_bytes(6, plan_params.as_bytes());
    let (scan_kernel, scan_threads) = if slot_count <= MAX_MOE_EXPERTS_BASE {
        ("moe_scan_and_emit_buckets", 256)
    } else {
        (MOE_SCAN_E512_KERNEL, 512)
    };
    encoder.dispatch_threadgroups(scan_kernel, 1, 1, scan_threads)?;
    encoder.memory_barrier_buffers();

    encoder.bind(0, topk_ids_buf);
    encoder.bind(1, &ws.topk_weights);
    encoder.bind(2, &ws.expert_offsets);
    encoder.bind(3, &ws.grouped_tokens);
    encoder.bind(4, &ws.grouped_weights);
    encoder.bind(5, &ws.assign_to_grouped);
    encoder.set_bytes(6, plan_params.as_bytes());
    encoder.dispatch_threadgroups("moe_place_tokens", slot_count, 1, 32)?;
    encoder.memory_barrier_buffers();

    encode_moe_gather_x_half(
        encoder,
        x,
        &ws.grouped_tokens,
        &scratch.x_grouped_half,
        wave_assign,
        hidden_size,
    )?;
    encoder.memory_barrier_buffers();

    let w1_params = Q3MoeExecParams {
        num_tokens: num_tokens as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        act_kind,
        clamp_scale,
        flags: 2, // bit 1: emit FP16 inter directly for w2
        pad0: 0,
        pad1: 0,
    };
    let w2_params = Q3MoeExecParams {
        num_tokens: num_tokens as u32,
        hidden_size: hidden_size as u32,
        intermediate_size: intermediate_size as u32,
        act_kind,
        clamp_scale,
        flags: 0, // FP32 expert_y for scatter/combine
        pad0: 0,
        pad1: 0,
    };

    let arg_stride = 3 * size_of::<u32>();
    let buckets = [
        (
            MOE_GEMM_W1_SINGLE_Q3_G64_TENSOR_M64_KERNEL,
            MOE_GEMM_W2_Q3_G64_TENSOR_M64_KERNEL,
            &ws.tiles_64,
            0,
            3 * arg_stride,
        ),
        (
            MOE_GEMM_W1_SINGLE_Q3_G64_TENSOR_M32_KERNEL,
            MOE_GEMM_W2_Q3_G64_TENSOR_M32_KERNEL,
            &ws.tiles_32,
            arg_stride,
            4 * arg_stride,
        ),
        (
            MOE_GEMM_W1_SINGLE_Q3_G64_TENSOR_M16_KERNEL,
            MOE_GEMM_W2_Q3_G64_TENSOR_M16_KERNEL,
            &ws.tiles_16,
            2 * arg_stride,
            5 * arg_stride,
        ),
    ];

    for (w1_k, _, tiles, w1_off, _) in buckets {
        encoder.bind(0, &scratch.x_grouped_half);
        encoder.bind(1, w1_packed);
        encoder.bind(2, w1_scales);
        encoder.bind(3, w1_biases);
        encoder.bind(4, tiles);
        encoder.bind(5, &ws.grouped_weights);
        encoder.bind(6, &scratch.inter_padded_half);
        encoder.set_bytes(7, w1_params.as_bytes());
        encoder.dispatch_threadgroups_indirect(w1_k, &ws.indirect_args, w1_off, 128)?;
    }
    encoder.memory_barrier_buffers();

    for (_, w2_k, tiles, _, w2_off) in buckets {
        encoder.bind(0, &scratch.inter_padded_half);
        encoder.bind(1, w2_packed);
        encoder.bind(2, w2_scales);
        encoder.bind(3, w2_biases);
        encoder.bind(4, tiles);
        encoder.bind(5, &ws.grouped_weights);
        encoder.bind(6, &ws.expert_y);
        encoder.set_bytes(7, w2_params.as_bytes());
        encoder.dispatch_threadgroups_indirect(w2_k, &ws.indirect_args, w2_off, 128)?;
    }
    Ok(())
}

/// Encode end-to-end Apple10+ Metal 4 TensorOps bucketed (`{64, 32, 16}`) single-matrix
/// affine Q3G64 MoE GEMM using an explicit `topk_ids_buf`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_q3_g64_single_bucketed_tensor_with_ids(
    encoder: &Encoder<'_>,
    topk_ids_buf: &Buffer,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w1_biases: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    w2_biases: &Buffer,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    out: &Buffer,
    num_tokens: usize,
    slot_count: usize,
    top_k: usize,
    hidden_size: usize,
    intermediate_size: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    let total_assign = num_tokens
        .checked_mul(top_k)
        .ok_or_else(|| GpuError::Encode("q3 tensor moe total_assign overflow".into()))?;
    encode_moe_q3_g64_single_bucketed_tensor_wave(
        encoder,
        topk_ids_buf,
        x,
        w1_packed,
        w1_scales,
        w1_biases,
        w2_packed,
        w2_scales,
        w2_biases,
        ws,
        scratch,
        num_tokens,
        slot_count,
        top_k,
        total_assign,
        hidden_size,
        intermediate_size,
        activation,
    )?;
    encoder.memory_barrier_buffers();
    encode_moe_combine_f32(encoder, ws, out, num_tokens, hidden_size, top_k)
}

/// Encode end-to-end Apple10+ Metal 4 TensorOps bucketed (`{64, 32, 16}`) single-matrix
/// affine Q3G64 MoE GEMM.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_q3_g64_single_bucketed_tensor(
    encoder: &Encoder<'_>,
    x: &Buffer,
    w1_packed: &Buffer,
    w1_scales: &Buffer,
    w1_biases: &Buffer,
    w2_packed: &Buffer,
    w2_scales: &Buffer,
    w2_biases: &Buffer,
    ws: &MoeGroupedWorkspace,
    scratch: &MoeTensorPrefillScratch,
    out: &Buffer,
    num_tokens: usize,
    activation: MoeActivationKind,
) -> Result<(), GpuError> {
    encode_moe_q3_g64_single_bucketed_tensor_with_ids(
        encoder,
        &ws.topk_ids,
        x,
        w1_packed,
        w1_scales,
        w1_biases,
        w2_packed,
        w2_scales,
        w2_biases,
        ws,
        scratch,
        out,
        num_tokens,
        ws.num_experts,
        ws.top_k,
        ws.hidden_size,
        ws.intermediate_size,
        activation,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::loop_ops::{MoeScoringKind, MOE_E512_KERNELS};
    use crate::nn::moe_pool::{
        MoeLayerSlotPool, MoePoolBackingPolicy, MoeSlotOffsets, MoeSlotPrecision,
        MoeSlotWriteTarget, MoeW13Layout,
    };
    use crate::nn::relpos_prefill::MOE_GATHER_X_HALF_KERNEL;
    use crate::nn::{encode_moe_route_remap_plan_e512_ws, Device, HardwareTier, F32_TO_F16_KERNEL};

    fn f32_to_bf16_rne(v: f32) -> u16 {
        let bits = v.to_bits();
        let round = 0x7FFFu32 + ((bits >> 16) & 1);
        (bits.wrapping_add(round) >> 16) as u16
    }

    fn make_q3_weights(
        num_experts: usize,
        out_features: usize,
        in_features: usize,
        seed: u64,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        assert_eq!(in_features % Q3_G64_GROUP_SIZE, 0);
        let groups = in_features / Q3_G64_GROUP_SIZE;
        let total_rows = num_experts * out_features;
        let mut packed = Vec::with_capacity(total_rows * groups * Q3_G64_PACKED_BYTES_PER_GROUP);
        let mut scales = Vec::with_capacity(total_rows * groups * size_of::<u16>());
        let mut biases = Vec::with_capacity(total_rows * groups * size_of::<u16>());
        let mut st = seed | 1;
        let mut next_u32 = || -> u32 {
            st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (st >> 32) as u32
        };
        let inv_sqrt = 1.0f32 / (in_features as f32).sqrt();
        for _ in 0..total_rows {
            for _ in 0..groups {
                let s_u = ((next_u32() >> 8) as f32) / ((1u32 << 24) as f32);
                let b_u = ((next_u32() >> 8) as f32) / ((1u32 << 24) as f32);
                let sc = f32_to_bf16_rne((0.25 + s_u * 0.5) * inv_sqrt * 0.3);
                let bi = f32_to_bf16_rne((b_u * 2.0 - 1.0) * 0.6 * inv_sqrt);
                scales.extend_from_slice(&sc.to_le_bytes());
                biases.extend_from_slice(&bi.to_le_bytes());
                let mut codes = [0u8; Q3_G64_GROUP_SIZE];
                for code in &mut codes {
                    *code = ((next_u32() >> 16) & 7) as u8;
                }
                for word in pack_q3_g64_group(&codes) {
                    packed.extend_from_slice(&word.to_le_bytes());
                }
            }
        }
        (packed, scales, biases)
    }

    fn f32_to_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn u32_to_bytes(vals: &[u32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_moe_single_q3_ref_f64(
        x: &[f32],
        w1p: &[u8],
        w1s: &[u8],
        w1b: &[u8],
        w2p: &[u8],
        w2s: &[u8],
        w2b: &[u8],
        topk_ids: &[u32],
        topk_weights: &[f32],
        num_tokens: usize,
        top_k: usize,
        hidden_size: usize,
        intermediate_size: usize,
        activation: MoeActivationKind,
    ) -> Vec<f64> {
        let w1_p_s =
            intermediate_size * (hidden_size / Q3_G64_GROUP_SIZE) * Q3_G64_PACKED_BYTES_PER_GROUP;
        let w1_sb_s = intermediate_size * (hidden_size / Q3_G64_GROUP_SIZE) * size_of::<u16>();
        let w2_p_s =
            hidden_size * (intermediate_size / Q3_G64_GROUP_SIZE) * Q3_G64_PACKED_BYTES_PER_GROUP;
        let w2_sb_s = hidden_size * (intermediate_size / Q3_G64_GROUP_SIZE) * size_of::<u16>();

        let dequant_mat = |packed: &[u8],
                           scales: &[u8],
                           biases: &[u8],
                           out_f: usize,
                           in_f: usize| {
            let num_groups = in_f / Q3_G64_GROUP_SIZE;
            let p_row = num_groups * Q3_G64_PACKED_BYTES_PER_GROUP;
            let sb_row = num_groups * size_of::<u16>();
            let mut mat = vec![0.0_f64; out_f * in_f];
            for n in 0..out_f {
                let wr = &packed[n * p_row..(n + 1) * p_row];
                let sr = &scales[n * sb_row..(n + 1) * sb_row];
                let br = &biases[n * sb_row..(n + 1) * sb_row];
                let dst = &mut mat[n * in_f..(n + 1) * in_f];
                for g in 0..num_groups {
                    let s = bf16_bytes_to_f64(sr[g * 2], sr[g * 2 + 1]);
                    let b = bf16_bytes_to_f64(br[g * 2], br[g * 2 + 1]);
                    let mut words = [0u32; Q3_G64_WORDS_PER_GROUP];
                    let gb = g * Q3_G64_PACKED_BYTES_PER_GROUP;
                    for (wi, wd) in words.iter_mut().enumerate() {
                        let off = gb + wi * size_of::<u32>();
                        *wd = u32::from_le_bytes([wr[off], wr[off + 1], wr[off + 2], wr[off + 3]]);
                    }
                    let q = unpack_q3_g64_group(&words);
                    let k0 = g * Q3_G64_GROUP_SIZE;
                    for (i, &code) in q.iter().enumerate() {
                        dst[k0 + i] = s * f64::from(code) + b;
                    }
                }
            }
            mat
        };

        let num_experts = w1p.len() / w1_p_s;
        let mut w1_dq: Vec<Option<Vec<f64>>> = vec![None; num_experts];
        let mut w2_dq: Vec<Option<Vec<f64>>> = vec![None; num_experts];
        let mut out = vec![0.0_f64; num_tokens * hidden_size];
        let mut inter = vec![0.0_f64; intermediate_size];
        for t in 0..num_tokens {
            let xr = &x[t * hidden_size..(t + 1) * hidden_size];
            for k in 0..top_k {
                let e = topk_ids[t * top_k + k] as usize;
                let wt = f64::from(topk_weights[t * top_k + k]);
                let w1_mat = w1_dq[e].get_or_insert_with(|| {
                    dequant_mat(
                        &w1p[e * w1_p_s..(e + 1) * w1_p_s],
                        &w1s[e * w1_sb_s..(e + 1) * w1_sb_s],
                        &w1b[e * w1_sb_s..(e + 1) * w1_sb_s],
                        intermediate_size,
                        hidden_size,
                    )
                });
                for i in 0..intermediate_size {
                    let row = &w1_mat[i * hidden_size..(i + 1) * hidden_size];
                    let mut acc = 0.0_f64;
                    for d in 0..hidden_size {
                        acc += f64::from(xr[d]) * row[d];
                    }
                    inter[i] = eval_single_act_f64(acc, activation);
                }
                let w2_mat = w2_dq[e].get_or_insert_with(|| {
                    dequant_mat(
                        &w2p[e * w2_p_s..(e + 1) * w2_p_s],
                        &w2s[e * w2_sb_s..(e + 1) * w2_sb_s],
                        &w2b[e * w2_sb_s..(e + 1) * w2_sb_s],
                        hidden_size,
                        intermediate_size,
                    )
                });
                for d in 0..hidden_size {
                    let row = &w2_mat[d * intermediate_size..(d + 1) * intermediate_size];
                    let mut acc = 0.0_f64;
                    for i in 0..intermediate_size {
                        acc += inter[i] * row[i];
                    }
                    out[t * hidden_size + d] += wt * acc;
                }
            }
        }
        out
    }

    fn open_q3_device() -> Option<Device> {
        let mut kernels: Vec<&'static str> = Vec::new();
        kernels.extend_from_slice(MOE_Q3_SINGLE_KERNELS);
        kernels.extend_from_slice(MOE_Q3_SINGLE_TENSOR_KERNELS);
        kernels.extend_from_slice(MOE_E512_KERNELS);
        kernels.extend_from_slice(&[
            F32_TO_F16_KERNEL,
            MOE_GATHER_X_HALF_KERNEL,
            "moe_plan_indirect_gemv",
            "moe_hist_experts",
            "moe_scan_and_emit_buckets",
            "moe_place_tokens",
            "moe_combine_topk_f32",
        ]);
        kernels.sort_unstable();
        kernels.dedup();
        Device::open(&kernels).ok()
    }

    #[test]
    fn q3_g64_pack_unpack_roundtrip_all_positions_and_boundaries() {
        // Test every position 0..64 individually (one-hot codes) including cross-word
        // boundary indices 10, 21, 42, 53.
        for pos in 0..Q3_G64_GROUP_SIZE {
            for val in 0u8..8u8 {
                let mut codes = [0u8; Q3_G64_GROUP_SIZE];
                codes[pos] = val;
                let words = pack_q3_g64_group(&codes);
                let unpacked = unpack_q3_g64_group(&words);
                assert_eq!(unpacked, codes, "mismatch at pos={pos}, val={val}");
            }
        }
        // Dense pseudo-random pattern across all 64 slots.
        let mut codes = [0u8; Q3_G64_GROUP_SIZE];
        for (i, c) in codes.iter_mut().enumerate() {
            *c = ((i * 5 + 3) & 7) as u8;
        }
        let words = pack_q3_g64_group(&codes);
        assert_eq!(unpack_q3_g64_group(&words), codes);
    }

    #[test]
    fn moe_slot_pool_q3_g64_single_affine_geometry_and_io_targets() {
        // 1. Interleaved geometry helper supports bits == 3 (`group_bytes = 24`).
        let prec_interleaved = MoeSlotPrecision::from_affine_geometry(3, 768, 4096).unwrap();
        let MoeSlotPrecision::Affine {
            bits,
            w13_packed_stride,
            w13_sb_stride,
            w2_packed_stride,
            w2_sb_stride,
        } = prec_interleaved
        else {
            panic!("expected MoeSlotPrecision::Affine");
        };
        assert_eq!(bits, 3);
        assert_eq!(w13_packed_stride, 2 * 4096 * (768 / 64) * 24);
        assert_eq!(w13_sb_stride, 2 * 4096 * (768 / 64) * 2);
        assert_eq!(w2_packed_stride, 768 * (4096 / 64) * 24);
        assert_eq!(w2_sb_stride, 768 * (4096 / 64) * 2);

        // 2. Single-matrix Q3G64 geometry (including minimal 16-aligned out_features, 64-aligned in_features).
        for &(d, inter) in &[(64usize, 16usize), (256, 512), (768, 4096)] {
            let w1_g = d / Q3_G64_GROUP_SIZE;
            let w2_g = inter / Q3_G64_GROUP_SIZE;
            if w2_g == 0 {
                // Only check 16B alignment for w1 when inter=16, d=64 (w1: 16x64).
                let prec = MoeSlotPrecision::Affine {
                    bits: 3,
                    w13_packed_stride: inter * w1_g * Q3_G64_PACKED_BYTES_PER_GROUP,
                    w13_sb_stride: inter * w1_g * size_of::<u16>(),
                    w2_packed_stride: 64 * Q3_G64_PACKED_BYTES_PER_GROUP,
                    w2_sb_stride: 64 * size_of::<u16>(),
                };
                assert!(prec.validate().is_ok());
                assert_eq!(prec.bytes_per_expert().unwrap() % 16, 0);
                continue;
            }
            let prec_single = MoeSlotPrecision::Affine {
                bits: 3,
                w13_packed_stride: inter * w1_g * Q3_G64_PACKED_BYTES_PER_GROUP,
                w13_sb_stride: inter * w1_g * size_of::<u16>(),
                w2_packed_stride: d * w2_g * Q3_G64_PACKED_BYTES_PER_GROUP,
                w2_sb_stride: d * w2_g * size_of::<u16>(),
            };
            prec_single.validate().unwrap();
            let Some(dev) = Device::open(&[]).ok() else {
                continue;
            };
            for backing in [
                MoePoolBackingPolicy::DemandPagedIdentity,
                MoePoolBackingPolicy::BoundedStreamed,
            ] {
                let slot_count = 4usize;
                let mut pool = MoeLayerSlotPool::allocate_single_with_backing(
                    &dev,
                    slot_count,
                    prec_single,
                    backing,
                )
                .unwrap();
                assert_eq!(pool.w13_layout(), MoeW13Layout::Single);
                assert_eq!(pool.slot_count(), slot_count);
                for slot in 0..slot_count {
                    let MoeSlotOffsets::Affine {
                        packed_offset: p1,
                        scales_offset: s1,
                        biases_offset: b1,
                        ..
                    } = pool.w1_slot_offsets(slot).unwrap()
                    else {
                        panic!("expected Affine offsets");
                    };
                    let MoeSlotOffsets::Affine {
                        packed_offset: p2,
                        scales_offset: s2,
                        biases_offset: b2,
                        ..
                    } = pool.w2_slot_offsets(slot).unwrap()
                    else {
                        panic!("expected Affine offsets");
                    };
                    assert_eq!(p1 % 16, 0);
                    assert_eq!(s1 % 16, 0);
                    assert_eq!(b1 % 16, 0);
                    assert_eq!(p2 % 16, 0);
                    assert_eq!(s2 % 16, 0);
                    assert_eq!(b2 % 16, 0);

                    assert!(matches!(
                        pool.w1_slot_target(slot).unwrap(),
                        MoeSlotWriteTarget::Affine { bits: 3, .. }
                    ));
                    assert!(matches!(
                        pool.w2_slot_target(slot).unwrap(),
                        MoeSlotWriteTarget::Affine { bits: 3, .. }
                    ));
                }
                // Write and verify round-trip for slot 1 on small shape.
                if d == 256 && inter == 512 {
                    let (w1p, w1s, w1b) = make_q3_weights(1, inter, d, 0x3333);
                    let (w2p, w2s, w2b) = make_q3_weights(1, d, inter, 0x4444);
                    pool.write_w1_slot_bytes(1, &w1p, Some((&w1s, &w1b)))
                        .unwrap();
                    pool.write_w2_slot_bytes(1, &w2p, Some((&w2s, &w2b)))
                        .unwrap();
                    assert!(pool.w1_view().is_ok());
                    pool.include_in_residency(&dev);
                }
            }
        }

        // 3. Reject unsupported bit width (bits = 2) and unaligned strides.
        assert!(MoeSlotPrecision::from_affine_geometry(2, 256, 512).is_err());
        let bad_align = MoeSlotPrecision::Affine {
            bits: 3,
            w13_packed_stride: 24,
            w13_sb_stride: 16,
            w2_packed_stride: 48,
            w2_sb_stride: 16,
        };
        assert!(bad_align.validate().is_err());
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn moe_q3_g64_indirect_gemv_wave_and_planned_combine_match_fp64() {
        let Some(dev) = open_q3_device() else {
            return;
        };

        for &(d, inter, num_experts, top_k) in
            &[(256usize, 512usize, 32usize, 4usize), (768, 4096, 16, 4)]
        {
            let (w1p, w1s, w1b) = make_q3_weights(num_experts, inter, d, 0x1111 + d as u64);
            let (w2p, w2s, w2b) = make_q3_weights(num_experts, d, inter, 0x2222 + inter as u64);
            let w1p_b = dev.buffer_from_bytes(&w1p).unwrap();
            let w1s_b = dev.buffer_from_bytes(&w1s).unwrap();
            let w1b_b = dev.buffer_from_bytes(&w1b).unwrap();
            let w2p_b = dev.buffer_from_bytes(&w2p).unwrap();
            let w2s_b = dev.buffer_from_bytes(&w2s).unwrap();
            let w2b_b = dev.buffer_from_bytes(&w2b).unwrap();
            let e_to_s: Vec<u32> = (0..num_experts as u32).collect();
            let e_to_s_b = dev.buffer_from_bytes(&u32_to_bytes(&e_to_s)).unwrap();

            for &act in &[
                MoeActivationKind::ClampedSquaredRelu {
                    tanh_clamp_scale: 16.0,
                },
                MoeActivationKind::Silu,
            ] {
                for &m in &[1usize, 2, 4, 8] {
                    let x: Vec<f32> = (0..m * d)
                        .map(|k| ((k as f32 * 0.13).sin()) * 0.35)
                        .collect();
                    let mut logits = vec![-8.0f32; m * num_experts];
                    for t in 0..m {
                        logits[t * num_experts + (t * 3) % num_experts] = 5.0;
                        logits[t * num_experts + 1] = 4.5;
                        logits[t * num_experts + 5] = 4.0;
                        logits[t * num_experts + (7 + t) % num_experts] = 3.5;
                    }

                    let x_b = dev.buffer_from_bytes(&f32_to_bytes(&x)).unwrap();
                    let logits_b = dev.buffer_from_bytes(&f32_to_bytes(&logits)).unwrap();
                    let abort_b = dev.buffer_from_bytes(&0u32.to_le_bytes()).unwrap();
                    let raw_b = dev.buffer(m * top_k * size_of::<u32>()).unwrap();
                    let ws_planned =
                        MoeGroupedWorkspace::allocate(&dev, m, num_experts, top_k, d, inter)
                            .unwrap();
                    let mut ws_wave =
                        MoeGroupedWorkspace::allocate(&dev, m, num_experts, top_k, d, inter)
                            .unwrap();
                    let out_planned = dev.buffer(m * d * size_of::<f32>()).unwrap();
                    let out_wave = dev.buffer(m * d * size_of::<f32>()).unwrap();

                    let enc = dev.encode().unwrap();
                    encode_moe_route_remap_plan_e512_ws(
                        &enc,
                        &logits_b,
                        None,
                        &e_to_s_b,
                        &abort_b,
                        &raw_b,
                        &ws_planned,
                        m,
                        num_experts,
                        top_k,
                        MoeScoringKind::Sigmoid,
                        true,
                        1.0,
                        moe_q3_g64_w1_tiles_per_expert(m, inter),
                        moe_q3_g64_w2_combine_tiles_per_expert(d),
                        1,
                    )
                    .unwrap();
                    encode_moe_q3_g64_single_indirect_gemv_planned_combine(
                        &enc,
                        &x_b,
                        &w1p_b,
                        &w1s_b,
                        &w1b_b,
                        &w2p_b,
                        &w2s_b,
                        &w2b_b,
                        &ws_planned,
                        &out_planned,
                        m,
                        num_experts,
                        top_k,
                        d,
                        inter,
                        act,
                    )
                    .unwrap();
                    enc.finish().unwrap();

                    let ids = raw_b.read_u32().unwrap();
                    let wts = ws_planned.topk_weights.read_f32().unwrap();
                    ws_wave.topk_ids.write_u32(&ids).unwrap();
                    ws_wave.topk_weights.write_f32(&wts).unwrap();
                    let enc2 = dev.encode().unwrap();
                    encode_moe_q3_g64_single_indirect_gemv(
                        &enc2, &x_b, &w1p_b, &w1s_b, &w1b_b, &w2p_b, &w2s_b, &w2b_b, &ws_wave,
                        &out_wave, m, act,
                    )
                    .unwrap();
                    enc2.finish().unwrap();

                    let ref_out = cpu_moe_single_q3_ref_f64(
                        &x, &w1p, &w1s, &w1b, &w2p, &w2s, &w2b, &ids, &wts, m, top_k, d, inter, act,
                    );
                    let got_planned = out_planned.read_f32().unwrap();
                    let got_wave = out_wave.read_f32().unwrap();
                    for idx in 0..m * d {
                        let want = ref_out[idx] as f32;
                        let tol = 2e-4 + 1e-4 * want.abs();
                        let ep = (got_planned[idx] - want).abs();
                        let ew = (got_wave[idx] - want).abs();
                        assert!(
                            ep <= tol,
                            "planned_combine D={d} I={inter} M={m} act={act:?} idx={idx}: got={} want={want} err={ep} tol={tol}",
                            got_planned[idx]
                        );
                        assert!(
                            ew <= tol,
                            "wave D={d} I={inter} M={m} act={act:?} idx={idx}: got={} want={want} err={ew} tol={tol}",
                            got_wave[idx]
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn moe_q3_g64_bucketed_mma_and_tensor_match_fp64() {
        let Some(dev) = open_q3_device() else {
            return;
        };
        let is_tensor = HardwareTier::from_device(&dev) == HardwareTier::TensorOps;

        for &(d, inter, num_experts, top_k) in
            &[(256usize, 512usize, 16usize, 4usize), (768, 4096, 8, 2)]
        {
            let (w1p, w1s, w1b) = make_q3_weights(num_experts, inter, d, 0x5555 + d as u64);
            let (w2p, w2s, w2b) = make_q3_weights(num_experts, d, inter, 0x6666 + inter as u64);
            let w1p_b = dev.buffer_from_bytes(&w1p).unwrap();
            let w1s_b = dev.buffer_from_bytes(&w1s).unwrap();
            let w1b_b = dev.buffer_from_bytes(&w1b).unwrap();
            let w2p_b = dev.buffer_from_bytes(&w2p).unwrap();
            let w2s_b = dev.buffer_from_bytes(&w2s).unwrap();
            let w2b_b = dev.buffer_from_bytes(&w2b).unwrap();

            for &act in &[
                MoeActivationKind::ClampedSquaredRelu {
                    tanh_clamp_scale: 16.0,
                },
                MoeActivationKind::Silu,
            ] {
                for &m in &[16usize, 33, 64, 96] {
                    // Skew routing so all 3 buckets `{64, 32, 16}` are exercised:
                    // expert 0 gets all `m` tokens (bucket 64/32/16), other slots spread evenly.
                    let mut ids = Vec::with_capacity(m * top_k);
                    let mut wts = Vec::with_capacity(m * top_k);
                    for t in 0..m {
                        ids.push(0u32);
                        wts.push(0.55f32);
                        for k in 1..top_k {
                            let eid = if k == 1 && t < 35 {
                                1u32
                            } else {
                                ((2 + t + k) % num_experts) as u32
                            };
                            ids.push(eid);
                            wts.push(0.45f32 / ((top_k - 1) as f32));
                        }
                    }
                    let x: Vec<f32> = (0..m * d)
                        .map(|k| ((k as f32 * 0.11).cos()) * 0.35)
                        .collect();
                    let x_b = dev.buffer_from_bytes(&f32_to_bytes(&x)).unwrap();
                    let mut ws =
                        MoeGroupedWorkspace::allocate(&dev, m, num_experts, top_k, d, inter)
                            .unwrap();
                    ws.topk_ids.write_u32(&ids).unwrap();
                    ws.topk_weights.write_f32(&wts).unwrap();

                    let ref_out = cpu_moe_single_q3_ref_f64(
                        &x, &w1p, &w1s, &w1b, &w2p, &w2s, &w2b, &ids, &wts, m, top_k, d, inter, act,
                    );

                    // 1. Universal Metal 3 bucketed HMMA.
                    let out_mma = dev.buffer(m * d * size_of::<f32>()).unwrap();
                    let enc = dev.encode().unwrap();
                    encode_moe_q3_g64_single_bucketed_mma(
                        &enc, &x_b, &w1p_b, &w1s_b, &w1b_b, &w2p_b, &w2s_b, &w2b_b, &ws, &out_mma,
                        m, act,
                    )
                    .unwrap();
                    enc.finish().unwrap();
                    let got_mma = out_mma.read_f32().unwrap();
                    for idx in 0..m * d {
                        let want = ref_out[idx] as f32;
                        let tol = 3e-3 + 4e-3 * want.abs();
                        let err = (got_mma[idx] - want).abs();
                        assert!(
                            err <= tol,
                            "mma D={d} I={inter} M={m} act={act:?} idx={idx}: got={} want={want} err={err} tol={tol}",
                            got_mma[idx]
                        );
                    }

                    // 2. Apple10+ Metal 4 TensorOps bucketed GEMM with 0x7E00 NaN-poisoned scratch tail.
                    if is_tensor {
                        let mut scratch =
                            MoeTensorPrefillScratch::allocate_with_inter(&dev, m, top_k, d, inter)
                                .unwrap();
                        let poison_x =
                            vec![0x7E00u16; scratch.x_grouped_half.len() / size_of::<u16>()];
                        let poison_x_bytes: Vec<u8> =
                            poison_x.iter().flat_map(|v| v.to_le_bytes()).collect();
                        scratch.x_grouped_half.write_bytes(&poison_x_bytes).unwrap();
                        let poison_i =
                            vec![0x7E00u16; scratch.inter_padded_half.len() / size_of::<u16>()];
                        let poison_i_bytes: Vec<u8> =
                            poison_i.iter().flat_map(|v| v.to_le_bytes()).collect();
                        scratch
                            .inter_padded_half
                            .write_bytes(&poison_i_bytes)
                            .unwrap();

                        let out_t = dev.buffer(m * d * size_of::<f32>()).unwrap();
                        let enc_t = dev.encode().unwrap();
                        encode_moe_q3_g64_single_bucketed_tensor(
                            &enc_t, &x_b, &w1p_b, &w1s_b, &w1b_b, &w2p_b, &w2s_b, &w2b_b, &ws,
                            &scratch, &out_t, m, act,
                        )
                        .unwrap();
                        enc_t.finish().unwrap();
                        let got_t = out_t.read_f32().unwrap();
                        for idx in 0..m * d {
                            assert!(
                                got_t[idx].is_finite(),
                                "tensor NaN leak at D={d} I={inter} M={m} idx={idx}"
                            );
                            let want = ref_out[idx] as f32;
                            let tol = 3e-3 + 4e-3 * want.abs();
                            let err = (got_t[idx] - want).abs();
                            assert!(
                                err <= tol,
                                "tensor D={d} I={inter} M={m} act={act:?} idx={idx}: got={} want={want} err={err} tol={tol}",
                                got_t[idx]
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(feature = "device-tests")]
    #[test]
    fn moe_q3_g64_negative_controls_reject_perturbed_bits_scales_and_biases() {
        let Some(dev) = open_q3_device() else {
            return;
        };
        const E: usize = 8;
        const D: usize = 256;
        const I: usize = 512;
        const TOP_K: usize = 2;
        const M: usize = 4;
        let act = MoeActivationKind::ClampedSquaredRelu {
            tanh_clamp_scale: 16.0,
        };

        let (w1p, w1s, w1b) = make_q3_weights(E, I, D, 0x9999);
        let (w2p, w2s, w2b) = make_q3_weights(E, D, I, 0xAAAA);
        let x: Vec<f32> = (0..M * D)
            .map(|k| ((k as f32 * 0.19).sin()) * 0.4 + 0.1)
            .collect();
        let ids: Vec<u32> = (0..M * TOP_K).map(|i| (i % E) as u32).collect();
        let wts = vec![0.5f32; M * TOP_K];

        let ref_out = cpu_moe_single_q3_ref_f64(
            &x, &w1p, &w1s, &w1b, &w2p, &w2s, &w2b, &ids, &wts, M, TOP_K, D, I, act,
        );

        let x_b = dev.buffer_from_bytes(&f32_to_bytes(&x)).unwrap();
        let mut ws = MoeGroupedWorkspace::allocate(&dev, M, E, TOP_K, D, I).unwrap();
        ws.topk_ids.write_u32(&ids).unwrap();
        ws.topk_weights.write_f32(&wts).unwrap();
        let out_b = dev.buffer(M * D * size_of::<f32>()).unwrap();

        let run_max_err = |p1: &[u8], s1: &[u8], b1: &[u8]| -> f32 {
            let w1p_b = dev.buffer_from_bytes(p1).unwrap();
            let w1s_b = dev.buffer_from_bytes(s1).unwrap();
            let w1b_b = dev.buffer_from_bytes(b1).unwrap();
            let w2p_b = dev.buffer_from_bytes(&w2p).unwrap();
            let w2s_b = dev.buffer_from_bytes(&w2s).unwrap();
            let w2b_b = dev.buffer_from_bytes(&w2b).unwrap();
            let enc = dev.encode().unwrap();
            encode_moe_q3_g64_single_indirect_gemv(
                &enc, &x_b, &w1p_b, &w1s_b, &w1b_b, &w2p_b, &w2s_b, &w2b_b, &ws, &out_b, M, act,
            )
            .unwrap();
            enc.finish().unwrap();
            let got = out_b.read_f32().unwrap();
            got.iter()
                .zip(ref_out.iter())
                .map(|(&g, &r)| (g - r as f32).abs())
                .fold(0.0f32, f32::max)
        };

        // Baseline passes tight tolerance.
        let base_err = run_max_err(&w1p, &w1s, &w1b);
        assert!(base_err < 1e-3, "baseline error too high: {base_err}");

        // 1. Perturb Q3 packed bits in expert 0.
        let mut bad_p1 = w1p.clone();
        for b in bad_p1.iter_mut().take(128) {
            *b ^= 0x55;
        }
        let err_bits = run_max_err(&bad_p1, &w1s, &w1b);
        assert!(
            err_bits > 5e-3,
            "negative control failed: perturbed q3 bits not detected (err={err_bits})"
        );

        // 2. Perturb BF16 scale in expert 0.
        let mut bad_s1 = w1s.clone();
        for chunk in bad_s1.as_chunks_mut::<2>().0.iter_mut().take(64) {
            let v = f32::from_bits(u32::from(u16::from_le_bytes(*chunk)) << 16);
            *chunk = f32_to_bf16_rne(v * 2.5 + 0.15).to_le_bytes();
        }
        let err_scale = run_max_err(&w1p, &bad_s1, &w1b);
        assert!(
            err_scale > 5e-3,
            "negative control failed: perturbed q3 scale not detected (err={err_scale})"
        );

        // 3. Perturb BF16 bias in expert 0.
        let mut bad_b1 = w1b.clone();
        for chunk in bad_b1.as_chunks_mut::<2>().0.iter_mut().take(64) {
            let v = f32::from_bits(u32::from(u16::from_le_bytes(*chunk)) << 16);
            *chunk = f32_to_bf16_rne(v + 0.5).to_le_bytes();
        }
        let err_bias = run_max_err(&w1p, &w1s, &bad_b1);
        assert!(
            err_bias > 5e-3,
            "negative control failed: perturbed q3 bias not detected (err={err_bias})"
        );
    }

    #[cfg(feature = "device-tests")]
    #[test]
    #[ignore = "same-process M5 Max Q3G64 MoE throughput microbenchmark"]
    fn bench_moe_q3_g64_single_throughput() {
        use std::time::Instant;

        let Some(dev) = open_q3_device() else {
            return;
        };
        let is_tensor = HardwareTier::from_device(&dev) == HardwareTier::TensorOps;
        const E: usize = 512;
        const D: usize = 768;
        const I: usize = 4096;
        const TOP_K: usize = 10;
        let act = MoeActivationKind::ClampedSquaredRelu {
            tanh_clamp_scale: 16.0,
        };

        // Allocate full 512-expert Q3G64 bank (~1.42 GB).
        let (w1p, w1s, w1b) = make_q3_weights(E, I, D, 0xBEEF);
        let (w2p, w2s, w2b) = make_q3_weights(E, D, I, 0xCAFE);
        let w1p_b = dev.buffer_from_bytes(&w1p).unwrap();
        let w1s_b = dev.buffer_from_bytes(&w1s).unwrap();
        let w1b_b = dev.buffer_from_bytes(&w1b).unwrap();
        let w2p_b = dev.buffer_from_bytes(&w2p).unwrap();
        let w2s_b = dev.buffer_from_bytes(&w2s).unwrap();
        let w2b_b = dev.buffer_from_bytes(&w2b).unwrap();
        let bytes_per_expert = (I * (D / 64) + D * (I / 64)) * (24 + 4);
        eprintln!(
            "GPU={} tier={:?} E={E} D={D} I={I} top_k={TOP_K} expert_bytes={bytes_per_expert}",
            dev.name(),
            HardwareTier::from_device(&dev)
        );

        let e_to_s: Vec<u32> = (0..E as u32).collect();
        let e_to_s_b = dev.buffer_from_bytes(&u32_to_bytes(&e_to_s)).unwrap();

        // 1. Decode GEMV planned_combine (`M = 1, 2, 4, 8`) — warm (same experts) & cold (rotating experts > SLC).
        for &m in &[1usize, 2, 4, 8] {
            let x = vec![0.1f32; m * D];
            let batch = 16usize;
            let mut logits_bufs = Vec::with_capacity(batch);
            for b in 0..batch {
                let mut logits = vec![-10.0f32; m * E];
                for t in 0..m {
                    for k in 0..TOP_K {
                        let eid = (b * (m * TOP_K) + t * 17 + k * 41) % E;
                        logits[t * E + eid] = 5.0 - 0.1 * k as f32;
                    }
                }
                logits_bufs.push(dev.buffer_from_bytes(&f32_to_bytes(&logits)).unwrap());
            }
            let x_b = dev.buffer_from_bytes(&f32_to_bytes(&x)).unwrap();
            let abort_b = dev.buffer_from_bytes(&0u32.to_le_bytes()).unwrap();
            let raw_b = dev.buffer(m * TOP_K * size_of::<u32>()).unwrap();
            let ws = MoeGroupedWorkspace::allocate(&dev, m, E, TOP_K, D, I).unwrap();
            let out_b = dev.buffer(m * D * size_of::<f32>()).unwrap();

            for _ in 0..5 {
                let enc = dev.encode().unwrap();
                encode_moe_route_remap_plan_e512_ws(
                    &enc,
                    &logits_bufs[0],
                    None,
                    &e_to_s_b,
                    &abort_b,
                    &raw_b,
                    &ws,
                    m,
                    E,
                    TOP_K,
                    MoeScoringKind::Sigmoid,
                    true,
                    1.0,
                    moe_q3_g64_w1_tiles_per_expert(m, I),
                    moe_q3_g64_w2_combine_tiles_per_expert(D),
                    1,
                )
                .unwrap();
                encode_moe_q3_g64_single_indirect_gemv_planned_combine(
                    &enc, &x_b, &w1p_b, &w1s_b, &w1b_b, &w2p_b, &w2s_b, &w2b_b, &ws, &out_b, m, E,
                    TOP_K, D, I, act,
                )
                .unwrap();
                enc.finish().unwrap();
            }
            // Median & min timing over 21 CBs (after 8 warmups) to filter transient OS/DVFS jitter.
            let measure_us = |mut run_cb: Box<dyn FnMut()>| -> (f64, f64) {
                for _ in 0..8 {
                    run_cb();
                }
                let mut samples = Vec::with_capacity(21);
                for _ in 0..21 {
                    let s0 = Instant::now();
                    run_cb();
                    samples.push(s0.elapsed().as_secs_f64() * 1e6 / batch as f64);
                }
                samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
                (samples[0], samples[samples.len() / 2])
            };

            let (min_warm, us_warm) = measure_us(Box::new(|| {
                let enc = dev.encode().unwrap();
                for _ in 0..batch {
                    encode_moe_route_remap_plan_e512_ws(
                        &enc,
                        &logits_bufs[0],
                        None,
                        &e_to_s_b,
                        &abort_b,
                        &raw_b,
                        &ws,
                        m,
                        E,
                        TOP_K,
                        MoeScoringKind::Sigmoid,
                        true,
                        1.0,
                        moe_q3_g64_w1_tiles_per_expert(m, I),
                        moe_q3_g64_w2_combine_tiles_per_expert(D),
                        1,
                    )
                    .unwrap();
                    encode_moe_q3_g64_single_indirect_gemv_planned_combine(
                        &enc, &x_b, &w1p_b, &w1s_b, &w1b_b, &w2p_b, &w2s_b, &w2b_b, &ws, &out_b, m,
                        E, TOP_K, D, I, act,
                    )
                    .unwrap();
                    enc.memory_barrier_buffers();
                }
                enc.finish().unwrap();
            }));
            let unique_experts = (m * TOP_K).min(E);
            let bw_warm = (unique_experts * bytes_per_expert) as f64 / (us_warm * 1e3);

            let (min_cold, us_cold) = measure_us(Box::new(|| {
                let enc = dev.encode().unwrap();
                for lb in &logits_bufs {
                    encode_moe_route_remap_plan_e512_ws(
                        &enc,
                        lb,
                        None,
                        &e_to_s_b,
                        &abort_b,
                        &raw_b,
                        &ws,
                        m,
                        E,
                        TOP_K,
                        MoeScoringKind::Sigmoid,
                        true,
                        1.0,
                        moe_q3_g64_w1_tiles_per_expert(m, I),
                        moe_q3_g64_w2_combine_tiles_per_expert(D),
                        1,
                    )
                    .unwrap();
                    encode_moe_q3_g64_single_indirect_gemv_planned_combine(
                        &enc, &x_b, &w1p_b, &w1s_b, &w1b_b, &w2p_b, &w2s_b, &w2b_b, &ws, &out_b, m,
                        E, TOP_K, D, I, act,
                    )
                    .unwrap();
                    enc.memory_barrier_buffers();
                }
                enc.finish().unwrap();
            }));
            let bw_cold = (unique_experts * bytes_per_expert) as f64 / (us_cold * 1e3);
            let bw_cold_min = (unique_experts * bytes_per_expert) as f64 / (min_cold * 1e3);

            let (min_plan, us_plan) = measure_us(Box::new(|| {
                let enc = dev.encode().unwrap();
                for lb in &logits_bufs {
                    encode_moe_route_remap_plan_e512_ws(
                        &enc,
                        lb,
                        None,
                        &e_to_s_b,
                        &abort_b,
                        &raw_b,
                        &ws,
                        m,
                        E,
                        TOP_K,
                        MoeScoringKind::Sigmoid,
                        true,
                        1.0,
                        moe_q3_g64_w1_tiles_per_expert(m, I),
                        moe_q3_g64_w2_combine_tiles_per_expert(D),
                        1,
                    )
                    .unwrap();
                    enc.memory_barrier_buffers();
                }
                enc.finish().unwrap();
            }));

            let (act_kind, clamp_scale, _) = act.as_raw().unwrap();
            let w1_params = Q3MoeExecParams {
                num_tokens: m as u32,
                hidden_size: D as u32,
                intermediate_size: I as u32,
                act_kind,
                clamp_scale,
                flags: 0,
                pad0: 0,
                pad1: 0,
            };
            let w1_kernel = if m == 1 {
                MOE_GEMV_W1_SINGLE_Q3_G64_R1_KERNEL
            } else if m <= 4 {
                MOE_GEMV_W1_SINGLE_Q3_G64_R4_KERNEL
            } else if m <= 8 {
                MOE_GEMV_W1_SINGLE_Q3_G64_R8_KERNEL
            } else {
                MOE_GEMV_W1_SINGLE_Q3_G64_KERNEL
            };
            let (min_plan_w1, us_plan_w1) = measure_us(Box::new(|| {
                let enc = dev.encode().unwrap();
                for lb in &logits_bufs {
                    encode_moe_route_remap_plan_e512_ws(
                        &enc,
                        lb,
                        None,
                        &e_to_s_b,
                        &abort_b,
                        &raw_b,
                        &ws,
                        m,
                        E,
                        TOP_K,
                        MoeScoringKind::Sigmoid,
                        true,
                        1.0,
                        moe_q3_g64_w1_tiles_per_expert(m, I),
                        moe_q3_g64_w2_combine_tiles_per_expert(D),
                        1,
                    )
                    .unwrap();
                    enc.bind(0, &x_b);
                    enc.bind(1, &w1p_b);
                    enc.bind(2, &w1s_b);
                    enc.bind(3, &w1b_b);
                    enc.bind(4, &ws.active_experts);
                    enc.bind(5, &ws.expert_offsets);
                    enc.bind(6, &ws.grouped_tokens);
                    enc.bind(7, &ws.inter_buf);
                    enc.set_bytes(8, w1_params.as_bytes());
                    enc.dispatch_threadgroups_indirect(w1_kernel, &ws.indirect_args, 0, 128)
                        .unwrap();
                    enc.memory_barrier_buffers();
                }
                enc.finish().unwrap();
            }));
            let us_w1 = (min_plan_w1 - min_plan).max(0.0);
            let us_w2 = (min_cold - min_plan_w1).max(0.0);

            eprintln!(
                "GEMV planned_combine (16x batched) M={m}: warm={us_warm:.1} (min={min_warm:.1}, ~{bw_warm:.1} GB/s) | cold={us_cold:.1} (min={min_cold:.1} ~{bw_cold_min:.1} GB/s, p50 ~{bw_cold:.1} GB/s) [min: plan={min_plan:.1} w1={us_w1:.1} w2={us_w2:.1} | p50: plan={us_plan:.1} plan+w1={us_plan_w1:.1}]"
            );
        }

        // 2. Prefill bucketed MMA vs TensorOps (`M = 64, 256, 512`).
        for &m in &[64usize, 256, 512] {
            let x = vec![0.1f32; m * D];
            let mut ids = Vec::with_capacity(m * TOP_K);
            let mut wts = Vec::with_capacity(m * TOP_K);
            for t in 0..m {
                for k in 0..TOP_K {
                    ids.push(((t * 13 + k * 37) % E) as u32);
                    wts.push(0.1f32);
                }
            }
            let x_b = dev.buffer_from_bytes(&f32_to_bytes(&x)).unwrap();
            let mut ws = MoeGroupedWorkspace::allocate(&dev, m, E, TOP_K, D, I).unwrap();
            ws.topk_ids.write_u32(&ids).unwrap();
            ws.topk_weights.write_f32(&wts).unwrap();
            let out_b = dev.buffer(m * D * size_of::<f32>()).unwrap();
            let flops = 2.0 * (m * TOP_K) as f64 * (2.0 * D as f64 * I as f64);

            // Universal HMMA
            for _ in 0..3 {
                let enc = dev.encode().unwrap();
                encode_moe_q3_g64_single_bucketed_mma(
                    &enc, &x_b, &w1p_b, &w1s_b, &w1b_b, &w2p_b, &w2s_b, &w2b_b, &ws, &out_b, m, act,
                )
                .unwrap();
                enc.finish().unwrap();
            }
            let iters = 10usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                let enc = dev.encode().unwrap();
                encode_moe_q3_g64_single_bucketed_mma(
                    &enc, &x_b, &w1p_b, &w1s_b, &w1b_b, &w2p_b, &w2s_b, &w2b_b, &ws, &out_b, m, act,
                )
                .unwrap();
                enc.finish().unwrap();
            }
            let mma_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let mma_tflops = flops / (mma_ms * 1e9);

            if is_tensor {
                let scratch =
                    MoeTensorPrefillScratch::allocate_with_inter(&dev, m, TOP_K, D, I).unwrap();
                for _ in 0..3 {
                    let enc = dev.encode().unwrap();
                    encode_moe_q3_g64_single_bucketed_tensor(
                        &enc, &x_b, &w1p_b, &w1s_b, &w1b_b, &w2p_b, &w2s_b, &w2b_b, &ws, &scratch,
                        &out_b, m, act,
                    )
                    .unwrap();
                    enc.finish().unwrap();
                }
                let t1 = Instant::now();
                for _ in 0..iters {
                    let enc = dev.encode().unwrap();
                    encode_moe_q3_g64_single_bucketed_tensor(
                        &enc, &x_b, &w1p_b, &w1s_b, &w1b_b, &w2p_b, &w2s_b, &w2b_b, &ws, &scratch,
                        &out_b, m, act,
                    )
                    .unwrap();
                    enc.finish().unwrap();
                }
                let ten_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
                let ten_tflops = flops / (ten_ms * 1e9);
                let tok_s_28l = m as f64 / (ten_ms * 28.0 / 1000.0);
                eprintln!(
                    "Prefill M={m}: HMMA={mma_ms:.3} ms ({mma_tflops:.2} TFLOPS) | TensorOps={ten_ms:.3} ms ({ten_tflops:.2} TFLOPS, 28L MoE-only ~{tok_s_28l:.0} tok/s)"
                );
            } else {
                eprintln!("Prefill M={m}: HMMA={mma_ms:.3} ms ({mma_tflops:.2} TFLOPS)");
            }
        }
    }
}
