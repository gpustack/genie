//! Host dispatch wrappers for model-agnostic weightless FP32 RMSNorm,
//! sandwich post-norm residual-add + fused next pre-norm, weightless per-head
//! Q/K RMSNorm + scalar scale + NeoX RoPE/NoPE (including paged `KvPagePool`
//! writes), and scaled logit softcapping (`nn_norm_qk.metal`).

#![forbid(unsafe_code)]

use std::mem::size_of;

use super::{Buffer, Encoder, GpuError};
use crate::kv_pool::{KvFormat, KvPoolLayout};

// ---------------------------------------------------------------------------
// Kernel manifest
// ---------------------------------------------------------------------------

pub const NORM_QK_KERNEL_STEM: &str = "nn_norm_qk";
pub const RMSNORM_UNIT_F32_KERNEL: &str = "rmsnorm_unit_f32";
pub const RMSNORM_POST_ADD_F32_KERNEL: &str = "rmsnorm_post_add_f32";
pub const RMSNORM_POST_ADD_PRENORM_F32_KERNEL: &str = "rmsnorm_post_add_prenorm_f32";
pub const RMSNORM_POST_ADD_PRENORM_TO_F16_F32_KERNEL: &str = "rmsnorm_post_add_prenorm_to_f16_f32";
pub const RMSNORM_POST_ADD_PRENORM_TO_I8_G64_KERNEL: &str = "rmsnorm_post_add_prenorm_to_i8_g64";
pub const RMSNORM_POST_ADD_PRENORM_TO_F16_G64_KERNEL: &str = "rmsnorm_post_add_prenorm_to_f16_g64";
pub const MUL_SIGMOID_STRIDED_F32_KERNEL: &str = "mul_sigmoid_strided_f32";
pub const MUL_SIGMOID_STRIDED_TO_F16_KERNEL: &str = "mul_sigmoid_strided_to_f16";
pub const QK_RMSNORM_UNIT_SCALE_ROPE_F32_KERNEL: &str = "qk_rmsnorm_unit_scale_rope_f32";
pub const K_RMSNORM_UNIT_SCALE_ROPE_PAGED_F32_KERNEL: &str = "k_rmsnorm_unit_scale_rope_paged_f32";
pub const K_RMSNORM_UNIT_SCALE_ROPE_PAGED_BF16_KERNEL: &str =
    "k_rmsnorm_unit_scale_rope_paged_bf16";
pub const K_RMSNORM_UNIT_SCALE_ROPE_PAGED_I8_KERNEL: &str = "k_rmsnorm_unit_scale_rope_paged_i8";
pub const LOGIT_SCALE_SOFTCAP_F32_KERNEL: &str = "logit_scale_softcap_f32";
pub const LOGIT_SCALE_SOFTCAP_VEC4_F32_KERNEL: &str = "logit_scale_softcap_vec4_f32";

pub const NORM_QK_KERNELS: &[&str] = &[
    RMSNORM_UNIT_F32_KERNEL,
    RMSNORM_POST_ADD_F32_KERNEL,
    RMSNORM_POST_ADD_PRENORM_F32_KERNEL,
    RMSNORM_POST_ADD_PRENORM_TO_F16_F32_KERNEL,
    RMSNORM_POST_ADD_PRENORM_TO_I8_G64_KERNEL,
    RMSNORM_POST_ADD_PRENORM_TO_F16_G64_KERNEL,
    MUL_SIGMOID_STRIDED_F32_KERNEL,
    MUL_SIGMOID_STRIDED_TO_F16_KERNEL,
    QK_RMSNORM_UNIT_SCALE_ROPE_F32_KERNEL,
    K_RMSNORM_UNIT_SCALE_ROPE_PAGED_F32_KERNEL,
    K_RMSNORM_UNIT_SCALE_ROPE_PAGED_BF16_KERNEL,
    K_RMSNORM_UNIT_SCALE_ROPE_PAGED_I8_KERNEL,
    LOGIT_SCALE_SOFTCAP_F32_KERNEL,
    LOGIT_SCALE_SOFTCAP_VEC4_F32_KERNEL,
];

/// Return all kernels required by the `nn_norm_qk` wrappers.
pub fn required_norm_qk_kernels() -> Vec<&'static str> {
    NORM_QK_KERNELS.to_vec()
}

// ---------------------------------------------------------------------------
// Flags & 1:1 #[repr(C)] constant-buffer structs
// ---------------------------------------------------------------------------

/// Round normalized (and scaled) Q/K elements to IEEE BF16 RNE before RoPE.
pub const QK_UNIT_NORM_FLAG_ROUND_BF16: u32 = 1 << 0;
/// Read per-token RoPE depths from `depths[t]` instead of contiguous `t`.
pub const QK_UNIT_NORM_FLAG_USE_DEPTHS: u32 = 1 << 1;
/// Read absolute per-token RoPE positions from `positions[t]` (ignoring `pos_offset`).
pub const QK_UNIT_NORM_FLAG_USE_POSITIONS: u32 = 1 << 2;

metal_params! {
    /// Mirrors `struct RmsNormUnitParams` in `crates/metal/kernels/nn_norm_qk.metal`.
    pub struct RmsNormUnitParams {
        pub width: u32,
        pub rows: u32,
        pub eps: f32,
        pub scale: f32,
    }
}
const _: () = assert!(size_of::<RmsNormUnitParams>() == 4 * size_of::<u32>());

metal_params! {
    /// Mirrors `struct RmsNormPostAddParams` in `crates/metal/kernels/nn_norm_qk.metal`.
    pub struct RmsNormPostAddParams {
        pub width: u32,
        pub rows: u32,
        pub post_eps: f32,
        pub reserved: u32,
    }
}
const _: () = assert!(size_of::<RmsNormPostAddParams>() == 4 * size_of::<u32>());

metal_params! {
    /// Mirrors `struct RmsNormPostAddPrenormParams` in `crates/metal/kernels/nn_norm_qk.metal`.
    pub struct RmsNormPostAddPrenormParams {
        pub width: u32,
        pub rows: u32,
        pub post_eps: f32,
        pub pre_eps: f32,
    }
}
const _: () = assert!(size_of::<RmsNormPostAddPrenormParams>() == 4 * size_of::<u32>());

metal_params! {
    /// Mirrors `struct RmsNormPostAddPrenormF16Params` in `crates/metal/kernels/nn_norm_qk.metal`.
    pub struct RmsNormPostAddPrenormF16Params {
        pub width: u32,
        pub rows: u32,
        pub padded_rows: u32,
        pub post_eps: f32,
        pub pre_eps: f32,
        pub reserved: u32,
    }
}
const _: () = assert!(size_of::<RmsNormPostAddPrenormF16Params>() == 6 * size_of::<u32>());

metal_params! {
    /// Mirrors `struct RmsNormPostAddPrenormG64Params` in `crates/metal/kernels/nn_norm_qk.metal`.
    pub struct RmsNormPostAddPrenormG64Params {
        pub width: u32,
        pub rows: u32,
        pub storage_rows: u32,
        pub flags: u32,
        pub post_eps: f32,
        pub pre_eps: f32,
        pub reserved0: u32,
        pub reserved1: u32,
    }
}
const _: () = assert!(size_of::<RmsNormPostAddPrenormG64Params>() == size_of::<[u32; 8]>());

metal_params! {
    /// Mirrors `struct MulSigmoidStridedParams` in `crates/metal/kernels/nn_norm_qk.metal`.
    pub struct MulSigmoidStridedParams {
        pub rows: u32,
        pub cols: u32,
        pub padded_rows: u32,
        pub attn_row_stride: u32,
        pub gate_row_stride: u32,
        pub gate_col_offset: u32,
        pub out_row_stride: u32,
        pub reserved0: u32,
    }
}
const _: () = assert!(size_of::<MulSigmoidStridedParams>() == size_of::<[u32; 8]>());

metal_params! {
    /// Mirrors `struct QkRmsNormUnitScaleRopeParams` in `crates/metal/kernels/nn_norm_qk.metal`.
    pub struct QkRmsNormUnitScaleRopeParams {
        pub num_heads: u32,
        pub head_dim: u32,
        pub rotary_dim: u32,
        pub tokens: u32,
        pub row_stride: u32,
        pub pos_offset: u32,
        pub eps: f32,
        pub scale: f32,
        pub rope_theta: f32,
        pub flags: u32,
    }
}
const _: () = assert!(size_of::<QkRmsNormUnitScaleRopeParams>() == 10 * size_of::<u32>());

metal_params! {
    /// Mirrors `struct PagedKRmsNormUnitScaleRopeParams` in `crates/metal/kernels/nn_norm_qk.metal`.
    ///
    /// Targets Genie's slot-major `KvPagePool` layout (`slot_bytes`, `k_offset`,
    /// `k_scale_offset`, and per-`(in_page, kv_head)` FP32 INT8 scales).
    pub struct PagedKRmsNormUnitScaleRopeParams {
        pub slot_bytes: u64,
        pub k_offset: u32,
        pub k_scale_offset: u32,
        pub num_kv_heads: u32,
        pub head_dim: u32,
        pub rotary_dim: u32,
        pub tokens: u32,
        pub src_row_stride: u32,
        pub start_pos: u32,
        pub page_size: u32,
        pub eps: f32,
        pub scale: f32,
        pub rope_theta: f32,
        pub flags: u32,
        pub reserved: u32,
    }
}
const _: () = assert!(size_of::<PagedKRmsNormUnitScaleRopeParams>() == 16 * size_of::<u32>());

metal_params! {
    /// Mirrors `struct LogitScaleSoftcapParams` in `crates/metal/kernels/nn_norm_qk.metal`.
    pub struct LogitScaleSoftcapParams {
        pub count: u32,
        pub scale: f32,
        pub softcap: f32,
        pub reserved: u32,
    }
}
const _: () = assert!(size_of::<LogitScaleSoftcapParams>() == 4 * size_of::<u32>());

// ---------------------------------------------------------------------------
// Threadgroup sizing and validation helpers
// ---------------------------------------------------------------------------

fn norm_tg_threads(width: usize) -> usize {
    let vec_units = if width.is_multiple_of(4) {
        width / 4
    } else {
        width
    };
    let mut threads = 32usize;
    while threads < vec_units && threads < 1024 {
        threads *= 2;
    }
    threads.min(1024)
}

fn check_f32_len(buf: &Buffer, elems: usize, name: &str) -> Result<(), GpuError> {
    let need = elems
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| GpuError::Encode(format!("{name} byte size overflow")))?;
    if buf.len() < need {
        return Err(GpuError::Encode(format!(
            "{name} buffer too small ({} < {need} bytes)",
            buf.len()
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Encoder wrappers
// ---------------------------------------------------------------------------

/// Dispatch weightless FP32 RMSNorm with scalar output multiplier `scale`.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_unit_f32(
    encoder: &Encoder<'_>,
    src: &Buffer,
    dst: &Buffer,
    width: usize,
    rows: usize,
    eps: f32,
    scale: f32,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if width == 0 {
        return Err(GpuError::Encode(
            "rmsnorm_unit_f32 requires width > 0".into(),
        ));
    }
    let elems = rows
        .checked_mul(width)
        .ok_or_else(|| GpuError::Encode("rmsnorm_unit_f32 element count overflow".into()))?;
    check_f32_len(src, elems, "src")?;
    check_f32_len(dst, elems, "dst")?;
    let params = RmsNormUnitParams {
        width: width as u32,
        rows: rows as u32,
        eps,
        scale,
    };
    encoder.bind(0, src);
    encoder.bind(1, dst);
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch_threadgroups(RMSNORM_UNIT_F32_KERNEL, rows, 1, norm_tg_threads(width))
}

/// Dispatch sandwich post-norm + FP32 in-place residual add:
/// `residual_x += rmsnorm(sub_out, post_eps) * post_weight`.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_post_add_f32(
    encoder: &Encoder<'_>,
    residual_x: &Buffer,
    sub_out: &Buffer,
    post_weight: &Buffer,
    width: usize,
    rows: usize,
    post_eps: f32,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if width == 0 {
        return Err(GpuError::Encode(
            "rmsnorm_post_add_f32 requires width > 0".into(),
        ));
    }
    if residual_x.overlaps(sub_out) {
        return Err(GpuError::Encode(
            "rmsnorm_post_add_f32 requires residual_x disjoint from sub_out".into(),
        ));
    }
    let elems = rows
        .checked_mul(width)
        .ok_or_else(|| GpuError::Encode("rmsnorm_post_add_f32 element count overflow".into()))?;
    check_f32_len(residual_x, elems, "residual_x")?;
    check_f32_len(sub_out, elems, "sub_out")?;
    check_f32_len(post_weight, width, "post_weight")?;
    let params = RmsNormPostAddParams {
        width: width as u32,
        rows: rows as u32,
        post_eps,
        reserved: 0,
    };
    encoder.bind(0, residual_x);
    encoder.bind(1, sub_out);
    encoder.bind(2, post_weight);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(RMSNORM_POST_ADD_F32_KERNEL, rows, 1, norm_tg_threads(width))
}

/// Dispatch fused sandwich post-norm + FP32 residual add + next pre-norm:
/// `residual_x += rmsnorm(sub_out, post_eps) * post_weight`,
/// `next_norm_out = rmsnorm(residual_x, pre_eps) * pre_weight`.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_post_add_prenorm_f32(
    encoder: &Encoder<'_>,
    residual_x: &Buffer,
    sub_out: &Buffer,
    post_weight: &Buffer,
    pre_weight: &Buffer,
    next_norm_out: &Buffer,
    width: usize,
    rows: usize,
    post_eps: f32,
    pre_eps: f32,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    if width == 0 {
        return Err(GpuError::Encode(
            "rmsnorm_post_add_prenorm_f32 requires width > 0".into(),
        ));
    }
    if residual_x.overlaps(sub_out) || residual_x.overlaps(next_norm_out) {
        return Err(GpuError::Encode(
            "rmsnorm_post_add_prenorm_f32 requires residual_x disjoint from sub_out and next_norm_out"
                .into(),
        ));
    }
    let elems = rows.checked_mul(width).ok_or_else(|| {
        GpuError::Encode("rmsnorm_post_add_prenorm_f32 element count overflow".into())
    })?;
    check_f32_len(residual_x, elems, "residual_x")?;
    check_f32_len(sub_out, elems, "sub_out")?;
    check_f32_len(post_weight, width, "post_weight")?;
    check_f32_len(pre_weight, width, "pre_weight")?;
    check_f32_len(next_norm_out, elems, "next_norm_out")?;
    let params = RmsNormPostAddPrenormParams {
        width: width as u32,
        rows: rows as u32,
        post_eps,
        pre_eps,
    };
    encoder.bind(0, residual_x);
    encoder.bind(1, sub_out);
    encoder.bind(2, post_weight);
    encoder.bind(3, pre_weight);
    encoder.bind(4, next_norm_out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(
        RMSNORM_POST_ADD_PRENORM_F32_KERNEL,
        rows,
        1,
        norm_tg_threads(width),
    )
}

/// Dispatch fused sandwich post-norm + FP32 residual add + next pre-norm writing
/// tile-padded FP16 `[padded_rows, width]` activations (eliminating trailing `f32_to_f16`).
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_post_add_prenorm_to_f16_f32(
    encoder: &Encoder<'_>,
    residual_x: &Buffer,
    sub_out: &Buffer,
    post_weight: &Buffer,
    pre_weight: &Buffer,
    normed_f16: &Buffer,
    width: usize,
    rows: usize,
    padded_rows: usize,
    post_eps: f32,
    pre_eps: f32,
) -> Result<(), GpuError> {
    if padded_rows == 0 {
        return Ok(());
    }
    if width == 0 || padded_rows < rows {
        return Err(GpuError::Encode(format!(
            "rmsnorm_post_add_prenorm_to_f16_f32 requires width > 0 and padded_rows ({padded_rows}) >= rows ({rows})"
        )));
    }
    if rows > 0 && residual_x.overlaps(sub_out) {
        return Err(GpuError::Encode(
            "rmsnorm_post_add_prenorm_to_f16_f32 requires residual_x disjoint from sub_out".into(),
        ));
    }
    if rows > 0 {
        let elems = rows.checked_mul(width).ok_or_else(|| {
            GpuError::Encode("rmsnorm_post_add_prenorm_to_f16_f32 element overflow".into())
        })?;
        check_f32_len(residual_x, elems, "residual_x")?;
        check_f32_len(sub_out, elems, "sub_out")?;
        check_f32_len(post_weight, width, "post_weight")?;
        check_f32_len(pre_weight, width, "pre_weight")?;
    }
    let need_f16 = padded_rows
        .checked_mul(width)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| {
            GpuError::Encode("rmsnorm_post_add_prenorm_to_f16_f32 f16 size overflow".into())
        })?;
    if normed_f16.len() < need_f16 {
        return Err(GpuError::Encode(format!(
            "normed_f16 buffer too small ({} < {need_f16} bytes)",
            normed_f16.len()
        )));
    }
    let params = RmsNormPostAddPrenormF16Params {
        width: width as u32,
        rows: rows as u32,
        padded_rows: padded_rows as u32,
        post_eps,
        pre_eps,
        reserved: 0,
    };
    encoder.bind(0, residual_x);
    encoder.bind(1, sub_out);
    encoder.bind(2, post_weight);
    encoder.bind(3, pre_weight);
    encoder.bind(4, normed_f16);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(
        RMSNORM_POST_ADD_PRENORM_TO_F16_F32_KERNEL,
        padded_rows,
        1,
        norm_tg_threads(width),
    )
}

#[allow(clippy::too_many_arguments)]
fn validate_post_add_prenorm_g64(
    residual_x: &Buffer,
    sub_out: &Buffer,
    post_weight: &Buffer,
    pre_weight: &Buffer,
    scales: &Buffer,
    normed_out: Option<&Buffer>,
    width: usize,
    rows: usize,
    name: &str,
) -> Result<(usize, u32), GpuError> {
    if width == 0 || !width.is_multiple_of(super::Q4_GROUP) {
        return Err(GpuError::Encode(format!(
            "{name} width ({width}) must be a non-zero multiple of {}",
            super::Q4_GROUP
        )));
    }
    if residual_x.overlaps(sub_out) {
        return Err(GpuError::Encode(format!(
            "{name} requires residual_x disjoint from sub_out"
        )));
    }
    let align_f4 = size_of::<[f32; 4]>();
    if !residual_x.byte_offset().is_multiple_of(align_f4)
        || !sub_out.byte_offset().is_multiple_of(align_f4)
        || !post_weight.byte_offset().is_multiple_of(align_f4)
        || !pre_weight.byte_offset().is_multiple_of(align_f4)
    {
        return Err(GpuError::Encode(format!(
            "{name} requires 16-byte aligned FP32 inputs"
        )));
    }
    let elems = rows
        .checked_mul(width)
        .ok_or_else(|| GpuError::Encode(format!("{name} element overflow")))?;
    check_f32_len(residual_x, elems, "residual_x")?;
    check_f32_len(sub_out, elems, "sub_out")?;
    check_f32_len(post_weight, width, "post_weight")?;
    check_f32_len(pre_weight, width, "pre_weight")?;
    let storage_rows = super::w4a8_storage_rows(rows);
    let need_scales = (width / super::Q4_GROUP) * storage_rows * size_of::<[f32; 2]>();
    if scales.len() < need_scales || !scales.byte_offset().is_multiple_of(size_of::<[f32; 2]>()) {
        return Err(GpuError::Encode(format!(
            "{name} scales buffer invalid ({} < {need_scales} bytes)",
            scales.len()
        )));
    }
    let flags = if let Some(normed) = normed_out {
        if residual_x.overlaps(normed) || !normed.byte_offset().is_multiple_of(align_f4) {
            return Err(GpuError::Encode(format!(
                "{name} requires 16-byte aligned normed_out disjoint from residual_x"
            )));
        }
        check_f32_len(normed, elems, "normed_out")?;
        1u32
    } else {
        0u32
    };
    Ok((storage_rows, flags))
}

/// Dispatch fused sandwich post-norm + FP32 residual add + pre-norm G64 INT8 quantization
/// matching `rmsnorm_to_i8_g64` / `encode_q4_matmul_w4a8_mxu*` bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_post_add_prenorm_to_i8_g64(
    encoder: &Encoder<'_>,
    residual_x: &Buffer,
    sub_out: &Buffer,
    post_weight: &Buffer,
    pre_weight: &Buffer,
    codes: &Buffer,
    scales: &Buffer,
    normed_out: Option<&Buffer>,
    width: usize,
    rows: usize,
    post_eps: f32,
    pre_eps: f32,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    let (storage_rows, flags) = validate_post_add_prenorm_g64(
        residual_x,
        sub_out,
        post_weight,
        pre_weight,
        scales,
        normed_out,
        width,
        rows,
        RMSNORM_POST_ADD_PRENORM_TO_I8_G64_KERNEL,
    )?;
    let need_codes = rows * width;
    if codes.len() < need_codes || !codes.byte_offset().is_multiple_of(size_of::<u32>()) {
        return Err(GpuError::Encode(format!(
            "rmsnorm_post_add_prenorm_to_i8_g64 codes buffer invalid ({} < {need_codes} bytes)",
            codes.len()
        )));
    }
    let params = RmsNormPostAddPrenormG64Params {
        width: width as u32,
        rows: rows as u32,
        storage_rows: storage_rows as u32,
        flags,
        post_eps,
        pre_eps,
        reserved0: 0,
        reserved1: 0,
    };
    encoder.bind(0, residual_x);
    encoder.bind(1, sub_out);
    encoder.bind(2, post_weight);
    encoder.bind(3, pre_weight);
    encoder.bind(4, codes);
    encoder.bind(5, scales);
    encoder.bind(6, normed_out.unwrap_or(residual_x));
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups(RMSNORM_POST_ADD_PRENORM_TO_I8_G64_KERNEL, rows, 1, 256)
}

/// Dispatch fused sandwich post-norm + FP32 residual add + pre-norm G64 FP16 packing
/// matching `rmsnorm_to_f16_g64` / `encode_q4_matmul_w4a16_mxu*` bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_post_add_prenorm_to_f16_g64(
    encoder: &Encoder<'_>,
    residual_x: &Buffer,
    sub_out: &Buffer,
    post_weight: &Buffer,
    pre_weight: &Buffer,
    x_half: &Buffer,
    scales: &Buffer,
    normed_out: Option<&Buffer>,
    width: usize,
    rows: usize,
    post_eps: f32,
    pre_eps: f32,
) -> Result<(), GpuError> {
    if rows == 0 {
        return Ok(());
    }
    let (storage_rows, flags) = validate_post_add_prenorm_g64(
        residual_x,
        sub_out,
        post_weight,
        pre_weight,
        scales,
        normed_out,
        width,
        rows,
        RMSNORM_POST_ADD_PRENORM_TO_F16_G64_KERNEL,
    )?;
    let need_half = rows * width * size_of::<u16>();
    if x_half.len() < need_half || !x_half.byte_offset().is_multiple_of(size_of::<[u16; 4]>()) {
        return Err(GpuError::Encode(format!(
            "rmsnorm_post_add_prenorm_to_f16_g64 x_half buffer invalid ({} < {need_half} bytes)",
            x_half.len()
        )));
    }
    let params = RmsNormPostAddPrenormG64Params {
        width: width as u32,
        rows: rows as u32,
        storage_rows: storage_rows as u32,
        flags,
        post_eps,
        pre_eps,
        reserved0: 0,
        reserved1: 0,
    };
    encoder.bind(0, residual_x);
    encoder.bind(1, sub_out);
    encoder.bind(2, post_weight);
    encoder.bind(3, pre_weight);
    encoder.bind(4, x_half);
    encoder.bind(5, scales);
    encoder.bind(6, normed_out.unwrap_or(residual_x));
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups(RMSNORM_POST_ADD_PRENORM_TO_F16_G64_KERNEL, rows, 1, 256)
}

/// Dispatch strided attention-output gating (`attn * sigmoid(gate[gate_col_offset..])`)
/// writing FP32 `out`, supporting zero-split fused QKVG projections.
#[allow(clippy::too_many_arguments)]
pub fn encode_mul_sigmoid_strided_f32(
    encoder: &Encoder<'_>,
    attn: &Buffer,
    gate: &Buffer,
    out: &Buffer,
    rows: usize,
    cols: usize,
    attn_row_stride: usize,
    gate_row_stride: usize,
    gate_col_offset: usize,
    out_row_stride: usize,
) -> Result<(), GpuError> {
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    if attn_row_stride < cols
        || out_row_stride < cols
        || gate_row_stride < gate_col_offset.saturating_add(cols)
    {
        return Err(GpuError::Encode(
            "mul_sigmoid_strided_f32 row stride smaller than active columns".into(),
        ));
    }
    check_f32_len(attn, (rows - 1) * attn_row_stride + cols, "attn")?;
    check_f32_len(
        gate,
        (rows - 1) * gate_row_stride + gate_col_offset + cols,
        "gate",
    )?;
    check_f32_len(out, (rows - 1) * out_row_stride + cols, "out")?;
    let params = MulSigmoidStridedParams {
        rows: rows as u32,
        cols: cols as u32,
        padded_rows: rows as u32,
        attn_row_stride: attn_row_stride as u32,
        gate_row_stride: gate_row_stride as u32,
        gate_col_offset: gate_col_offset as u32,
        out_row_stride: out_row_stride as u32,
        reserved0: 0,
    };
    encoder.bind(0, attn);
    encoder.bind(1, gate);
    encoder.bind(2, out);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(MUL_SIGMOID_STRIDED_F32_KERNEL, cols.div_ceil(256), rows, 64)
}

/// Dispatch strided attention-output gating (`attn * sigmoid(gate[gate_col_offset..])`)
/// directly into tile-padded FP16 `[padded_rows, out_row_stride]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_mul_sigmoid_strided_to_f16(
    encoder: &Encoder<'_>,
    attn: &Buffer,
    gate: &Buffer,
    out_f16: &Buffer,
    rows: usize,
    cols: usize,
    padded_rows: usize,
    attn_row_stride: usize,
    gate_row_stride: usize,
    gate_col_offset: usize,
    out_row_stride: usize,
) -> Result<(), GpuError> {
    if padded_rows == 0 || cols == 0 {
        return Ok(());
    }
    if padded_rows < rows
        || attn_row_stride < cols
        || out_row_stride < cols
        || gate_row_stride < gate_col_offset.saturating_add(cols)
    {
        return Err(GpuError::Encode(
            "mul_sigmoid_strided_to_f16 invalid rows or row stride".into(),
        ));
    }
    if rows > 0 {
        check_f32_len(attn, (rows - 1) * attn_row_stride + cols, "attn")?;
        check_f32_len(
            gate,
            (rows - 1) * gate_row_stride + gate_col_offset + cols,
            "gate",
        )?;
    }
    let need_out = ((padded_rows - 1) * out_row_stride + cols) * size_of::<u16>();
    if out_f16.len() < need_out {
        return Err(GpuError::Encode(format!(
            "out_f16 buffer too small ({} < {need_out} bytes)",
            out_f16.len()
        )));
    }
    let params = MulSigmoidStridedParams {
        rows: rows as u32,
        cols: cols as u32,
        padded_rows: padded_rows as u32,
        attn_row_stride: attn_row_stride as u32,
        gate_row_stride: gate_row_stride as u32,
        gate_col_offset: gate_col_offset as u32,
        out_row_stride: out_row_stride as u32,
        reserved0: 0,
    };
    encoder.bind(0, attn);
    encoder.bind(1, gate);
    encoder.bind(2, out_f16);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(
        MUL_SIGMOID_STRIDED_TO_F16_KERNEL,
        cols.div_ceil(256),
        padded_rows,
        64,
    )
}

/// Dispatch in-place weightless per-head FP32 Q/K RMSNorm + scalar `scale` +
/// optional BF16 RNE rounding + NeoX RoPE using explicit absolute `positions[t]`
/// (for multi-lane batched decode/verify with distinct `start_pos_l + depth_{l,r}`).
#[allow(clippy::too_many_arguments)]
pub fn encode_qk_rmsnorm_unit_scale_rope_positions_f32(
    encoder: &Encoder<'_>,
    data: &Buffer,
    positions: &Buffer,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    tokens: usize,
    row_stride: usize,
    eps: f32,
    scale: f32,
    rope_theta: f32,
    round_bf16: bool,
) -> Result<(), GpuError> {
    if tokens == 0 || num_heads == 0 {
        return Ok(());
    }
    if head_dim == 0 || head_dim > 256 || !head_dim.is_multiple_of(32) {
        return Err(GpuError::Encode(format!(
            "qk_rmsnorm_unit_scale_rope_f32 requires head_dim multiple of 32 in 32..=256 (got {head_dim})"
        )));
    }
    if rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
        return Err(GpuError::Encode(format!(
            "qk_rmsnorm_unit_scale_rope_f32 requires even rotary_dim <= head_dim (got {rotary_dim}/{head_dim})"
        )));
    }
    let min_stride = num_heads
        .checked_mul(head_dim)
        .ok_or_else(|| GpuError::Encode("row_stride overflow".into()))?;
    if row_stride < min_stride {
        return Err(GpuError::Encode(format!(
            "row_stride {row_stride} < num_heads * head_dim ({min_stride})"
        )));
    }
    check_f32_len(data, tokens * row_stride, "data")?;
    let need_pos = tokens * size_of::<u32>();
    if positions.len() < need_pos {
        return Err(GpuError::Encode(format!(
            "positions buffer too small ({} < {need_pos} bytes)",
            positions.len()
        )));
    }
    let mut flags = QK_UNIT_NORM_FLAG_USE_POSITIONS;
    if round_bf16 {
        flags |= QK_UNIT_NORM_FLAG_ROUND_BF16;
    }
    let params = QkRmsNormUnitScaleRopeParams {
        num_heads: num_heads as u32,
        head_dim: head_dim as u32,
        rotary_dim: rotary_dim as u32,
        tokens: tokens as u32,
        row_stride: row_stride as u32,
        pos_offset: 0,
        eps,
        scale,
        rope_theta,
        flags,
    };
    encoder.bind(0, data);
    encoder.bind(1, positions);
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch_threadgroups(
        QK_RMSNORM_UNIT_SCALE_ROPE_F32_KERNEL,
        num_heads,
        tokens,
        super::SIMDGROUP_WIDTH,
    )
}

/// Dispatch in-place weightless per-head FP32 Q/K RMSNorm + scalar `scale` +
/// optional BF16 RNE rounding + NeoX RoPE (`rotary_dim > 0`) or NoPE (`rotary_dim == 0`).
#[allow(clippy::too_many_arguments)]
pub fn encode_qk_rmsnorm_unit_scale_rope_f32(
    encoder: &Encoder<'_>,
    data: &Buffer,
    depths: Option<&Buffer>,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    tokens: usize,
    row_stride: usize,
    pos_offset: usize,
    eps: f32,
    scale: f32,
    rope_theta: f32,
    round_bf16: bool,
) -> Result<(), GpuError> {
    if tokens == 0 || num_heads == 0 {
        return Ok(());
    }
    if head_dim == 0 || head_dim > 256 || !head_dim.is_multiple_of(32) {
        return Err(GpuError::Encode(format!(
            "qk_rmsnorm_unit_scale_rope_f32 requires head_dim multiple of 32 in 32..=256 (got {head_dim})"
        )));
    }
    if rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
        return Err(GpuError::Encode(format!(
            "qk_rmsnorm_unit_scale_rope_f32 requires even rotary_dim <= head_dim (got {rotary_dim}/{head_dim})"
        )));
    }
    let min_stride = num_heads
        .checked_mul(head_dim)
        .ok_or_else(|| GpuError::Encode("row_stride overflow".into()))?;
    if row_stride < min_stride {
        return Err(GpuError::Encode(format!(
            "row_stride {row_stride} < num_heads * head_dim ({min_stride})"
        )));
    }
    check_f32_len(data, tokens * row_stride, "data")?;
    let mut flags = 0u32;
    if round_bf16 {
        flags |= QK_UNIT_NORM_FLAG_ROUND_BF16;
    }
    if let Some(depth_buf) = depths {
        let need = tokens * size_of::<u32>();
        if depth_buf.len() < need {
            return Err(GpuError::Encode(format!(
                "depths buffer too small ({} < {need} bytes)",
                depth_buf.len()
            )));
        }
        flags |= QK_UNIT_NORM_FLAG_USE_DEPTHS;
    }
    let params = QkRmsNormUnitScaleRopeParams {
        num_heads: num_heads as u32,
        head_dim: head_dim as u32,
        rotary_dim: rotary_dim as u32,
        tokens: tokens as u32,
        row_stride: row_stride as u32,
        pos_offset: pos_offset as u32,
        eps,
        scale,
        rope_theta,
        flags,
    };
    encoder.bind(0, data);
    // Bind `data` as placeholder when `depths` is absent so MTL_DEBUG_LAYER=1 sees a valid slot.
    encoder.bind(1, depths.unwrap_or(data));
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch_threadgroups(
        QK_RMSNORM_UNIT_SCALE_ROPE_F32_KERNEL,
        num_heads,
        tokens,
        super::SIMDGROUP_WIDTH,
    )
}

/// Parameters for [`encode_k_rmsnorm_unit_scale_rope_paged`].
#[derive(Clone, Copy, Debug)]
pub struct PagedKUnitNormArgs {
    pub attn_layer: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub tokens: usize,
    pub src_row_stride: usize,
    pub start_pos: usize,
    pub eps: f32,
    pub scale: f32,
    pub rope_theta: f32,
    pub round_bf16: bool,
}

/// Dispatch weightless per-head FP32 K RMSNorm + scalar `scale` + optional BF16
/// RNE rounding + NeoX RoPE/NoPE, writing directly into Genie's slot-major `KvPagePool`.
pub fn encode_k_rmsnorm_unit_scale_rope_paged(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    k_src: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    depths: Option<&Buffer>,
    args: PagedKUnitNormArgs,
) -> Result<(), GpuError> {
    if args.tokens == 0 || args.num_kv_heads == 0 {
        return Ok(());
    }
    if args.head_dim == 0 || args.head_dim > 256 || !args.head_dim.is_multiple_of(32) {
        return Err(GpuError::Encode(format!(
            "k_rmsnorm_unit_scale_rope_paged requires head_dim multiple of 32 in 32..=256 (got {})",
            args.head_dim
        )));
    }
    if args.rotary_dim > args.head_dim || !args.rotary_dim.is_multiple_of(2) {
        return Err(GpuError::Encode(format!(
            "k_rmsnorm_unit_scale_rope_paged requires even rotary_dim <= head_dim (got {}/{})",
            args.rotary_dim, args.head_dim
        )));
    }
    if layout.page_size == 0 {
        return Err(GpuError::Encode(
            "KvPoolLayout page_size must be > 0".into(),
        ));
    }
    let min_stride = args.num_kv_heads * args.head_dim;
    if args.src_row_stride < min_stride {
        return Err(GpuError::Encode(format!(
            "src_row_stride {} < num_kv_heads * head_dim ({min_stride})",
            args.src_row_stride
        )));
    }
    check_f32_len(k_src, args.tokens * args.src_row_stride, "k_src")?;
    let max_page = (args.start_pos + args.tokens - 1) / layout.page_size;
    let need_pages_bytes = (max_page + 1) * size_of::<u32>();
    if page_table.len() < need_pages_bytes {
        return Err(GpuError::Encode(format!(
            "page_table buffer too small ({} < {need_pages_bytes} bytes)",
            page_table.len()
        )));
    }
    let mut flags = 0u32;
    if args.round_bf16 {
        flags |= QK_UNIT_NORM_FLAG_ROUND_BF16;
    }
    if let Some(depth_buf) = depths {
        let need = args.tokens * size_of::<u32>();
        if depth_buf.len() < need {
            return Err(GpuError::Encode(format!(
                "depths buffer too small ({} < {need} bytes)",
                depth_buf.len()
            )));
        }
        flags |= QK_UNIT_NORM_FLAG_USE_DEPTHS;
    }
    let kernel = match layout.format {
        KvFormat::Fp32 => K_RMSNORM_UNIT_SCALE_ROPE_PAGED_F32_KERNEL,
        KvFormat::Bf16 => K_RMSNORM_UNIT_SCALE_ROPE_PAGED_BF16_KERNEL,
        KvFormat::Int8 => K_RMSNORM_UNIT_SCALE_ROPE_PAGED_I8_KERNEL,
        KvFormat::HqK4V3 => {
            return Err(GpuError::Encode(
                "k_rmsnorm_unit_scale_rope_paged does not support KvFormat::HqK4V3".into(),
            ));
        }
    };
    let params = PagedKRmsNormUnitScaleRopeParams {
        slot_bytes: layout.slot_bytes() as u64,
        k_offset: layout.k_offset(args.attn_layer),
        k_scale_offset: layout.k_scale_offset(args.attn_layer),
        num_kv_heads: args.num_kv_heads as u32,
        head_dim: args.head_dim as u32,
        rotary_dim: args.rotary_dim as u32,
        tokens: args.tokens as u32,
        src_row_stride: args.src_row_stride as u32,
        start_pos: args.start_pos as u32,
        page_size: layout.page_size as u32,
        eps: args.eps,
        scale: args.scale,
        rope_theta: args.rope_theta,
        flags,
        reserved: 0,
    };
    encoder.bind(0, k_src);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, depths.unwrap_or(page_table));
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(
        kernel,
        args.num_kv_heads,
        args.tokens,
        super::SIMDGROUP_WIDTH,
    )
}

/// Dispatch output multiplier + final logit softcap:
/// `z = src[i] * scale; dst[i] = (softcap > 0) ? softcap * tanh(clamp(z / softcap, -15, 15)) : z`.
///
/// Selects `logit_scale_softcap_vec4_f32` when `count % 4 == 0` and buffers are 16-byte aligned.
pub fn encode_logit_scale_softcap_f32(
    encoder: &Encoder<'_>,
    src: &Buffer,
    dst: &Buffer,
    count: usize,
    scale: f32,
    softcap: f32,
) -> Result<(), GpuError> {
    if count == 0 {
        return Ok(());
    }
    check_f32_len(src, count, "src")?;
    check_f32_len(dst, count, "dst")?;
    let params = LogitScaleSoftcapParams {
        count: count as u32,
        scale,
        softcap,
        reserved: 0,
    };
    encoder.bind(0, src);
    encoder.bind(1, dst);
    encoder.set_bytes(2, params.as_bytes());
    let vec4_ok = count.is_multiple_of(4)
        && src.byte_offset().is_multiple_of(size_of::<[f32; 4]>())
        && dst.byte_offset().is_multiple_of(size_of::<[f32; 4]>());
    if vec4_ok {
        encoder.dispatch(LOGIT_SCALE_SOFTCAP_VEC4_F32_KERNEL, count / 4, 1, 1)
    } else {
        encoder.dispatch(LOGIT_SCALE_SOFTCAP_F32_KERNEL, count, 1, 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_pool::{KvFormat, KvPagePool, KvPoolLayout};
    use crate::nn::Device;

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Smoke-test every `nn_norm_qk` encoder wrapper under `MTL_DEBUG_LAYER=1`
    /// so Metal API validation verifies every `#[repr(C)]` constant-buffer byte length.
    #[test]
    fn norm_qk_wrappers_validate_constant_buffers_on_device() {
        let Ok(device) = Device::open(NORM_QK_KERNELS) else {
            return;
        };
        let rows = 4usize;
        let width = 128usize;
        let src = device
            .buffer_from_bytes(&f32_bytes(&vec![0.5f32; rows * width]))
            .expect("src");
        let dst = device.buffer(rows * width * size_of::<f32>()).expect("dst");
        let res = device
            .buffer_from_bytes(&f32_bytes(&vec![1.0f32; rows * width]))
            .expect("res");
        let w = device
            .buffer_from_bytes(&f32_bytes(&vec![1.0f32; width]))
            .expect("w");
        let next = device
            .buffer(rows * width * size_of::<f32>())
            .expect("next");
        let qk = device
            .buffer_from_bytes(&f32_bytes(&vec![0.25f32; rows * 4 * 128]))
            .expect("qk");
        let depths = device
            .buffer_from_bytes(
                &[0u32, 1, 2, 3]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("depths");
        let page_table = device
            .buffer_from_bytes(
                &[0u32]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("page_table");
        let logits_in = device
            .buffer_from_bytes(&f32_bytes(&vec![1.0f32; 1027]))
            .expect("logits_in");
        let logits_out = device.buffer(1027 * size_of::<f32>()).expect("logits_out");

        let enc = device.encode().expect("encode");
        encode_rmsnorm_unit_f32(&enc, &src, &dst, width, rows, 1e-5, 1.0).expect("unit");
        encode_rmsnorm_post_add_f32(&enc, &res, &src, &w, width, rows, 1e-8).expect("post_add");
        encode_rmsnorm_post_add_prenorm_f32(
            &enc, &res, &src, &w, &w, &next, width, rows, 1e-8, 1e-5,
        )
        .expect("post_add_prenorm");
        let normed_f16 = device
            .buffer(8 * width * size_of::<u16>())
            .expect("normed_f16");
        encode_rmsnorm_post_add_prenorm_to_f16_f32(
            &enc,
            &res,
            &src,
            &w,
            &w,
            &normed_f16,
            width,
            rows,
            8,
            1e-8,
            1e-5,
        )
        .expect("post_add_prenorm_to_f16");
        let codes = device.buffer(rows * width).expect("codes");
        let scales = device
            .buffer((width / crate::nn::Q4_GROUP) * crate::nn::w4a8_storage_rows(rows) * 8)
            .expect("scales");
        encode_rmsnorm_post_add_prenorm_to_i8_g64(
            &enc, &res, &src, &w, &w, &codes, &scales, None, width, rows, 1e-8, 1e-5,
        )
        .expect("post_add_prenorm_to_i8_g64");
        let x_half = device
            .buffer(rows * width * size_of::<u16>())
            .expect("x_half");
        encode_rmsnorm_post_add_prenorm_to_f16_g64(
            &enc, &res, &src, &w, &w, &x_half, &scales, None, width, rows, 1e-8, 1e-5,
        )
        .expect("post_add_prenorm_to_f16_g64");
        let attn_out = device
            .buffer_from_bytes(&f32_bytes(&vec![0.5f32; rows * width]))
            .expect("attn_out");
        let gate_strided = device
            .buffer_from_bytes(&f32_bytes(&vec![0.25f32; rows * (width * 2)]))
            .expect("gate_strided");
        let gated_f32 = device
            .buffer(rows * width * size_of::<f32>())
            .expect("gated_f32");
        let gated_f16 = device
            .buffer(8 * width * size_of::<u16>())
            .expect("gated_f16");
        encode_mul_sigmoid_strided_f32(
            &enc,
            &attn_out,
            &gate_strided,
            &gated_f32,
            rows,
            width,
            width,
            width * 2,
            width,
            width,
        )
        .expect("mul_sigmoid_strided_f32");
        encode_mul_sigmoid_strided_to_f16(
            &enc,
            &attn_out,
            &gate_strided,
            &gated_f16,
            rows,
            width,
            8,
            width,
            width * 2,
            width,
            width,
        )
        .expect("mul_sigmoid_strided_to_f16");
        encode_qk_rmsnorm_unit_scale_rope_f32(
            &enc,
            &qk,
            Some(&depths),
            4,
            128,
            128,
            rows,
            4 * 128,
            0,
            1e-5,
            3.87,
            500_000.0,
            true,
        )
        .expect("qk_norm");
        encode_qk_rmsnorm_unit_scale_rope_positions_f32(
            &enc,
            &qk,
            &depths,
            4,
            128,
            128,
            rows,
            4 * 128,
            1e-5,
            3.87,
            500_000.0,
            true,
        )
        .expect("qk_norm_positions");
        for fmt in [KvFormat::Fp32, KvFormat::Bf16, KvFormat::Int8] {
            let layout = KvPoolLayout::new(fmt, 1, 32, 2, 128).expect("layout");
            let pool = KvPagePool::new(&device, layout, 1).expect("pool");
            encode_k_rmsnorm_unit_scale_rope_paged(
                &enc,
                layout,
                &qk,
                pool.buffer(),
                &page_table,
                None,
                PagedKUnitNormArgs {
                    attn_layer: 0,
                    num_kv_heads: 2,
                    head_dim: 128,
                    rotary_dim: 0,
                    tokens: rows,
                    src_row_stride: 4 * 128,
                    start_pos: 0,
                    eps: 1e-5,
                    scale: 1.0,
                    rope_theta: 0.0,
                    round_bf16: false,
                },
            )
            .expect("paged_k");
        }
        encode_logit_scale_softcap_f32(&enc, &logits_in, &logits_out, 1024, 0.2, 20.0)
            .expect("softcap_vec4");
        encode_logit_scale_softcap_f32(&enc, &logits_in, &logits_out, 1027, 0.2, 20.0)
            .expect("softcap_scalar");
        enc.finish().expect("finish");
    }
}
