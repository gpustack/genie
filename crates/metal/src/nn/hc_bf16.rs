//! Model-agnostic host dispatch wrappers for single-output BF16 hyper-connection
//! RMSNorm (`hc_inject_scale_add_rmsnorm_bf16`) and companion BF16 inter-op
//! activation kernels (`nn_gated_hc.metal`).
//!
//! Every producer validates byte capacities, buffer disjointness, and vector
//! offset alignment before dispatch and returns a strongly typed [`RawBf16Act`]
//! view carrying explicit `zero_padded_rows` for downstream TensorOps consumers.

#![forbid(unsafe_code)]

use std::mem::size_of;

use super::activation::{ensure_disjoint_buffers, RawBf16Act};
use super::gated_hc::{GroupedRmsNormShape, HcGatedMixShape, HcInjectRmsNormShape};
use super::{Buffer, Encoder, GpuError, SIMDGROUP_WIDTH};

pub const HC_INJECT_SCALE_ADD_RMSNORM_BF16_KERNEL: &str = "hc_inject_scale_add_rmsnorm_bf16";
pub const GROUPED_RMSNORM_BF16_KERNEL: &str = "grouped_rmsnorm_bf16";
pub const HC_SPLIT_SILU_INJECT_TO_BF16_KERNEL: &str = "hc_split_silu_inject_to_bf16";
pub const HC_GATED_MIX_BF16_KERNEL: &str = "hc_gated_mix_bf16";
pub const GDN_NORM_SIGMOID_TO_BF16_KERNEL: &str = "gdn_norm_sigmoid_to_bf16";
pub const MUL_SIGMOID_TO_BF16_KERNEL: &str = "mul_sigmoid_to_bf16";

/// All BF16 inter-op HC and activation kernels compiled from `nn_gated_hc.metal`.
pub const HC_BF16_KERNELS: &[&str] = &[
    HC_INJECT_SCALE_ADD_RMSNORM_BF16_KERNEL,
    GROUPED_RMSNORM_BF16_KERNEL,
    HC_SPLIT_SILU_INJECT_TO_BF16_KERNEL,
    HC_GATED_MIX_BF16_KERNEL,
    GDN_NORM_SIGMOID_TO_BF16_KERNEL,
    MUL_SIGMOID_TO_BF16_KERNEL,
];

/// Collect all BF16 inter-op HC and activation kernels.
pub fn required_hc_bf16_kernels() -> Vec<&'static str> {
    HC_BF16_KERNELS.to_vec()
}

const HC_BF16_FLAG_VEC4_OK: u32 = 1;
const HC_BF16_FLAG_BRANCH_BF16: u32 = 2;
const HC_BF16_FLAG_WRITE_F32: u32 = 4;
const HC_BF16_FLAG_SRC_BF16: u32 = 8;
const HC_BF16_FLAG_DELTA_BF16: u32 = 16;
const HC_BF16_FLAG_Z_BF16: u32 = 32;

const BF16_ACT_MIN_ALIGN: usize = 16;

fn check_min_bytes(buf: &Buffer, min_bytes: usize, label: &str) -> Result<(), GpuError> {
    if buf.len() < min_bytes {
        return Err(GpuError::Encode(format!(
            "{label} buffer holds {} bytes, need at least {min_bytes}",
            buf.len()
        )));
    }
    Ok(())
}

fn is_aligned(buf: &Buffer, align: usize) -> bool {
    buf.span_offset().is_multiple_of(align) && (buf.gpu_address() as usize).is_multiple_of(align)
}

fn check_aligned(buf: &Buffer, align: usize, label: &str) -> Result<(), GpuError> {
    if !is_aligned(buf, align) {
        return Err(GpuError::Encode(format!(
            "{label} buffer offset/address must be {align}B-aligned (span_offset={}, gpu_address={:#x})",
            buf.span_offset(),
            buf.gpu_address()
        )));
    }
    Ok(())
}

fn reduction_threads(width: usize) -> usize {
    let simdgroups = width.div_ceil(SIMDGROUP_WIDTH * 4).clamp(1, 8);
    simdgroups * SIMDGROUP_WIDTH
}

metal_params! {
    /// Mirrors `struct HcInjectRmsNormBf16Params` in `crates/metal/kernels/nn_gated_hc.metal`.
    struct HcInjectRmsNormBf16Params {
        tokens: u32,
        zero_padded_rows: u32,
        num_streams: u32,
        hidden_size: u32,
        eps: f32,
        flags: u32,
        pad0: u32,
        pad1: u32,
    }
}

metal_params! {
    /// Mirrors `struct GroupedRmsNormBf16Params` in `crates/metal/kernels/nn_gated_hc.metal`.
    struct GroupedRmsNormBf16Params {
        tokens: u32,
        zero_padded_rows: u32,
        num_groups: u32,
        group_dim: u32,
        eps: f32,
        flags: u32,
        pad0: u32,
        pad1: u32,
    }
}

metal_params! {
    /// Mirrors `struct HcSplitSiluInjectBf16Params` in `crates/metal/kernels/nn_gated_hc.metal`.
    struct HcSplitSiluInjectBf16Params {
        tokens: u32,
        zero_padded_rows: u32,
        lowrank: u32,
        num_streams: u32,
        src_stride: u32,
        inv_scale: f32,
        flags: u32,
        pad0: u32,
    }
}

metal_params! {
    /// Mirrors `struct HcGatedMixBf16Params` in `crates/metal/kernels/nn_gated_hc.metal`.
    struct HcGatedMixBf16Params {
        tokens: u32,
        zero_padded_rows: u32,
        num_streams: u32,
        hidden_size: u32,
        inv_num_streams: f32,
        flags: u32,
        pad0: u32,
        pad1: u32,
    }
}

metal_params! {
    /// Mirrors `struct GdnNormSigmoidBf16Params` in `crates/metal/kernels/nn_gated_hc.metal`.
    struct GdnNormSigmoidBf16Params {
        rows: u32,
        zero_padded_rows: u32,
        heads: u32,
        head_dim: u32,
        z_stride: u32,
        z_col_offset: u32,
        eps: f32,
        flags: u32,
    }
}

metal_params! {
    /// Mirrors `struct MulSigmoidBf16Params` in `crates/metal/kernels/nn_gated_hc.metal`.
    struct MulSigmoidBf16Params {
        tokens: u32,
        zero_padded_rows: u32,
        width: u32,
        flags: u32,
    }
}

/// Encode single-output fused HC residual injection + grouped RMSNorm writing ONLY
/// updated FP32 4-stream `hyper_out` + RNE BF16 `norm_bf16` (eliminating redundant
/// FP32 `norm_out` writes).
///
/// `hyper_out` may alias `hyper_in`. Tail rows `tokens..zero_padded_rows` are
/// zero-filled in `norm_bf16` so the returned [`RawBf16Act`] can directly feed
/// both planar `Q6`/`Q8`, `W8A8`/`W6A8`, and 64-row-padded `bf16_matmul_tensor`.
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_inject_scale_add_rmsnorm_bf16_into(
    encoder: &Encoder<'_>,
    shape: HcInjectRmsNormShape,
    zero_padded_rows: usize,
    branch_is_bf16: bool,
    hyper_in: &Buffer,
    branch: &Buffer,
    inject_w: &Buffer,
    norm_weight: &Buffer,
    hyper_out: &Buffer,
    norm_bf16: &Buffer,
) -> Result<RawBf16Act, GpuError> {
    if zero_padded_rows < shape.tokens {
        return Err(GpuError::Encode(format!(
            "hc_inject_scale_add_rmsnorm_bf16 requires zero_padded_rows ({zero_padded_rows}) >= tokens ({})",
            shape.tokens
        )));
    }
    let hc_hidden = shape
        .num_streams
        .checked_mul(shape.hidden_size)
        .ok_or_else(|| {
            GpuError::Encode("hc_inject_scale_add_rmsnorm_bf16 width overflow".into())
        })?;
    let hyper_bytes = shape
        .tokens
        .checked_mul(hc_hidden)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| {
            GpuError::Encode("hc_inject_scale_add_rmsnorm_bf16 hyper overflow".into())
        })?;
    let branch_elem = if branch_is_bf16 {
        size_of::<u16>()
    } else {
        size_of::<f32>()
    };
    let branch_bytes = shape
        .tokens
        .checked_mul(shape.hidden_size)
        .and_then(|n| n.checked_mul(branch_elem))
        .ok_or_else(|| {
            GpuError::Encode("hc_inject_scale_add_rmsnorm_bf16 branch overflow".into())
        })?;
    let inject_bytes = shape
        .tokens
        .checked_mul(shape.num_streams)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| {
            GpuError::Encode("hc_inject_scale_add_rmsnorm_bf16 inject overflow".into())
        })?;
    let norm_w_bytes = hc_hidden.checked_mul(size_of::<f32>()).ok_or_else(|| {
        GpuError::Encode("hc_inject_scale_add_rmsnorm_bf16 norm_w overflow".into())
    })?;
    let norm_bf16_bytes = zero_padded_rows
        .checked_mul(hc_hidden)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| {
            GpuError::Encode("hc_inject_scale_add_rmsnorm_bf16 norm_bf16 overflow".into())
        })?;

    check_min_bytes(hyper_in, hyper_bytes, "hc_inject_rmsnorm_bf16.hyper_in")?;
    check_min_bytes(branch, branch_bytes, "hc_inject_rmsnorm_bf16.branch")?;
    check_min_bytes(inject_w, inject_bytes, "hc_inject_rmsnorm_bf16.inject_w")?;
    check_min_bytes(
        norm_weight,
        norm_w_bytes,
        "hc_inject_rmsnorm_bf16.norm_weight",
    )?;
    check_min_bytes(hyper_out, hyper_bytes, "hc_inject_rmsnorm_bf16.hyper_out")?;
    check_min_bytes(
        norm_bf16,
        norm_bf16_bytes,
        "hc_inject_rmsnorm_bf16.norm_bf16",
    )?;

    check_aligned(
        hyper_in,
        size_of::<f32>(),
        "hc_inject_rmsnorm_bf16.hyper_in",
    )?;
    check_aligned(branch, branch_elem, "hc_inject_rmsnorm_bf16.branch")?;
    check_aligned(
        inject_w,
        size_of::<f32>(),
        "hc_inject_rmsnorm_bf16.inject_w",
    )?;
    check_aligned(
        norm_weight,
        size_of::<f32>(),
        "hc_inject_rmsnorm_bf16.norm_weight",
    )?;
    check_aligned(
        hyper_out,
        size_of::<f32>(),
        "hc_inject_rmsnorm_bf16.hyper_out",
    )?;
    check_aligned(
        norm_bf16,
        BF16_ACT_MIN_ALIGN,
        "hc_inject_rmsnorm_bf16.norm_bf16",
    )?;

    ensure_disjoint_buffers(norm_bf16, "norm_bf16", hyper_in, "hyper_in")?;
    ensure_disjoint_buffers(norm_bf16, "norm_bf16", hyper_out, "hyper_out")?;
    ensure_disjoint_buffers(norm_bf16, "norm_bf16", branch, "branch")?;
    ensure_disjoint_buffers(norm_bf16, "norm_bf16", inject_w, "inject_w")?;
    ensure_disjoint_buffers(norm_bf16, "norm_bf16", norm_weight, "norm_weight")?;

    let branch_vec_align = if branch_is_bf16 { 8 } else { 16 };
    let vec4_ok = shape.hidden_size.is_multiple_of(4)
        && is_aligned(hyper_in, 16)
        && is_aligned(hyper_out, 16)
        && is_aligned(norm_weight, 16)
        && is_aligned(branch, branch_vec_align)
        && is_aligned(norm_bf16, 8);

    let mut flags = 0u32;
    if vec4_ok {
        flags |= HC_BF16_FLAG_VEC4_OK;
    }
    if branch_is_bf16 {
        flags |= HC_BF16_FLAG_BRANCH_BF16;
    }

    let params = HcInjectRmsNormBf16Params {
        tokens: shape.tokens as u32,
        zero_padded_rows: zero_padded_rows as u32,
        num_streams: shape.num_streams as u32,
        hidden_size: shape.hidden_size as u32,
        eps: shape.eps,
        flags,
        pad0: 0,
        pad1: 0,
    };

    let threads = if vec4_ok && shape.hidden_size <= 2048 {
        256
    } else {
        reduction_threads(shape.hidden_size)
    };
    let grid_x = zero_padded_rows
        .checked_mul(shape.num_streams)
        .ok_or_else(|| GpuError::Encode("hc_inject_scale_add_rmsnorm_bf16 grid overflow".into()))?;

    let out_act = RawBf16Act::new(norm_bf16.clone(), shape.tokens, zero_padded_rows, hc_hidden)?;
    encoder.bind(0, hyper_in);
    encoder.bind(1, branch);
    encoder.bind(2, inject_w);
    encoder.bind(3, norm_weight);
    encoder.bind(4, hyper_out);
    encoder.bind(5, norm_bf16);
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups(HC_INJECT_SCALE_ADD_RMSNORM_BF16_KERNEL, grid_x, 1, threads)?;
    Ok(out_act)
}

/// Encode grouped RMSNorm over FP32 `[tokens, num_groups, group_dim]` directly into
/// RNE BF16 [`RawBf16Act`] with tail rows `tokens..zero_padded_rows` zero-filled.
pub fn encode_grouped_rmsnorm_bf16_into(
    encoder: &Encoder<'_>,
    shape: GroupedRmsNormShape,
    zero_padded_rows: usize,
    x: &Buffer,
    weight: &Buffer,
    out_bf16: &Buffer,
) -> Result<RawBf16Act, GpuError> {
    if zero_padded_rows < shape.tokens {
        return Err(GpuError::Encode(format!(
            "grouped_rmsnorm_bf16 requires zero_padded_rows ({zero_padded_rows}) >= tokens ({})",
            shape.tokens
        )));
    }
    let cols = shape
        .num_groups
        .checked_mul(shape.group_dim)
        .ok_or_else(|| GpuError::Encode("grouped_rmsnorm_bf16 cols overflow".into()))?;
    let x_bytes = shape
        .tokens
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("grouped_rmsnorm_bf16 x overflow".into()))?;
    let w_bytes = cols
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| GpuError::Encode("grouped_rmsnorm_bf16 weight overflow".into()))?;
    let out_bytes = zero_padded_rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("grouped_rmsnorm_bf16 out overflow".into()))?;

    check_min_bytes(x, x_bytes, "grouped_rmsnorm_bf16.x")?;
    check_min_bytes(weight, w_bytes, "grouped_rmsnorm_bf16.weight")?;
    check_min_bytes(out_bf16, out_bytes, "grouped_rmsnorm_bf16.out_bf16")?;
    check_aligned(x, size_of::<f32>(), "grouped_rmsnorm_bf16.x")?;
    check_aligned(weight, size_of::<f32>(), "grouped_rmsnorm_bf16.weight")?;
    check_aligned(
        out_bf16,
        BF16_ACT_MIN_ALIGN,
        "grouped_rmsnorm_bf16.out_bf16",
    )?;
    ensure_disjoint_buffers(out_bf16, "out_bf16", x, "x")?;
    ensure_disjoint_buffers(out_bf16, "out_bf16", weight, "weight")?;

    let vec4_ok = shape.group_dim.is_multiple_of(4)
        && is_aligned(x, 16)
        && is_aligned(weight, 16)
        && is_aligned(out_bf16, 8);
    let flags = if vec4_ok { HC_BF16_FLAG_VEC4_OK } else { 0u32 };

    let params = GroupedRmsNormBf16Params {
        tokens: shape.tokens as u32,
        zero_padded_rows: zero_padded_rows as u32,
        num_groups: shape.num_groups as u32,
        group_dim: shape.group_dim as u32,
        eps: shape.eps,
        flags,
        pad0: 0,
        pad1: 0,
    };

    let threads = if vec4_ok && shape.group_dim <= 2048 {
        256
    } else {
        reduction_threads(shape.group_dim)
    };
    let grid_x = zero_padded_rows
        .checked_mul(shape.num_groups)
        .ok_or_else(|| GpuError::Encode("grouped_rmsnorm_bf16 grid overflow".into()))?;

    let out_act = RawBf16Act::new(out_bf16.clone(), shape.tokens, zero_padded_rows, cols)?;
    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, out_bf16);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(GROUPED_RMSNORM_BF16_KERNEL, grid_x, 1, threads)?;
    Ok(out_act)
}

/// Encode fused HC `[tokens, src_stride]` (`FP32` or `BF16`) ->
/// RNE BF16 `down_bf16` (`[zero_padded_rows, lowrank]`, `silu(x * inv_scale)`)
/// and optional FP32 `inject_out` (`[tokens, num_streams]`, `2 * sigmoid(x * inv_scale)`).
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_split_silu_inject_to_bf16_into(
    encoder: &Encoder<'_>,
    tokens: usize,
    zero_padded_rows: usize,
    lowrank: usize,
    num_streams: usize,
    src_stride: usize,
    inv_scale: f32,
    src_is_bf16: bool,
    src: &Buffer,
    down_bf16: &Buffer,
    inject_out: Option<&Buffer>,
) -> Result<RawBf16Act, GpuError> {
    if tokens == 0
        || lowrank == 0
        || zero_padded_rows < tokens
        || lowrank.saturating_add(num_streams) > src_stride
        || !inv_scale.is_finite()
    {
        return Err(GpuError::Encode(format!(
            "hc_split_silu_inject_to_bf16 invalid shape tokens={tokens} padded={zero_padded_rows} lowrank={lowrank} streams={num_streams} stride={src_stride}"
        )));
    }
    if num_streams > 0 && inject_out.is_none() {
        return Err(GpuError::Encode(
            "hc_split_silu_inject_to_bf16 requires inject_out when num_streams > 0".into(),
        ));
    }
    let src_elem = if src_is_bf16 {
        size_of::<u16>()
    } else {
        size_of::<f32>()
    };
    let src_bytes = tokens
        .checked_mul(src_stride)
        .and_then(|n| n.checked_mul(src_elem))
        .ok_or_else(|| GpuError::Encode("hc_split_silu_inject_to_bf16 src overflow".into()))?;
    let down_bytes = zero_padded_rows
        .checked_mul(lowrank)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("hc_split_silu_inject_to_bf16 down overflow".into()))?;

    check_min_bytes(src, src_bytes, "hc_split_silu_inject_to_bf16.src")?;
    check_min_bytes(
        down_bf16,
        down_bytes,
        "hc_split_silu_inject_to_bf16.down_bf16",
    )?;
    check_aligned(src, src_elem, "hc_split_silu_inject_to_bf16.src")?;
    check_aligned(
        down_bf16,
        BF16_ACT_MIN_ALIGN,
        "hc_split_silu_inject_to_bf16.down_bf16",
    )?;
    ensure_disjoint_buffers(down_bf16, "down_bf16", src, "src")?;

    let inj_bind = if let Some(inj) = inject_out {
        if num_streams > 0 {
            let inj_bytes = tokens
                .checked_mul(num_streams)
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                .ok_or_else(|| {
                    GpuError::Encode("hc_split_silu_inject_to_bf16 inject overflow".into())
                })?;
            check_min_bytes(inj, inj_bytes, "hc_split_silu_inject_to_bf16.inject_out")?;
            check_aligned(
                inj,
                size_of::<f32>(),
                "hc_split_silu_inject_to_bf16.inject_out",
            )?;
            ensure_disjoint_buffers(inj, "inject_out", src, "src")?;
            ensure_disjoint_buffers(inj, "inject_out", down_bf16, "down_bf16")?;
        }
        inj
    } else {
        down_bf16
    };

    let flags = if src_is_bf16 {
        HC_BF16_FLAG_SRC_BF16
    } else {
        0u32
    };
    let params = HcSplitSiluInjectBf16Params {
        tokens: tokens as u32,
        zero_padded_rows: zero_padded_rows as u32,
        lowrank: lowrank as u32,
        num_streams: num_streams as u32,
        src_stride: src_stride as u32,
        inv_scale,
        flags,
        pad0: 0,
    };

    let out_act = RawBf16Act::new(down_bf16.clone(), tokens, zero_padded_rows, lowrank)?;
    let total_cols = lowrank + num_streams;
    encoder.bind(0, src);
    encoder.bind(1, down_bf16);
    encoder.bind(2, inj_bind);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(
        HC_SPLIT_SILU_INJECT_TO_BF16_KERNEL,
        total_cols.div_ceil(128),
        zero_padded_rows,
        128,
    )?;
    Ok(out_act)
}

/// Encode BF16-native gated stream mixing consuming a typed [`RawBf16Act`] `normed_bf16`
/// and `up_gate` (`FP32` or `BF16`), writing RNE BF16 `mixed_bf16` (`[zero_padded_rows, hidden_size]`)
/// and optionally FP32 `mixed_f32` (`[tokens, hidden_size]`).
#[allow(clippy::too_many_arguments)]
pub fn encode_hc_gated_mix_bf16_into(
    encoder: &Encoder<'_>,
    shape: HcGatedMixShape,
    zero_padded_rows: usize,
    up_is_bf16: bool,
    normed_bf16: &RawBf16Act,
    up_gate: &Buffer,
    mixed_bf16: &Buffer,
    mixed_f32: Option<&Buffer>,
) -> Result<RawBf16Act, GpuError> {
    let hc_hidden = shape
        .num_streams
        .checked_mul(shape.hidden_size)
        .ok_or_else(|| GpuError::Encode("hc_gated_mix_bf16 width overflow".into()))?;
    if zero_padded_rows < shape.tokens {
        return Err(GpuError::Encode(format!(
            "hc_gated_mix_bf16 requires zero_padded_rows ({zero_padded_rows}) >= tokens ({})",
            shape.tokens
        )));
    }
    if normed_bf16.rows() != shape.tokens || normed_bf16.cols() != hc_hidden {
        return Err(GpuError::Encode(format!(
            "hc_gated_mix_bf16 normed_bf16 shape ({}, {}) != expected ({}, {hc_hidden})",
            normed_bf16.rows(),
            normed_bf16.cols(),
            shape.tokens
        )));
    }
    let up_elem = if up_is_bf16 {
        size_of::<u16>()
    } else {
        size_of::<f32>()
    };
    let up_bytes = shape
        .tokens
        .checked_mul(hc_hidden)
        .and_then(|n| n.checked_mul(up_elem))
        .ok_or_else(|| GpuError::Encode("hc_gated_mix_bf16 up_gate overflow".into()))?;
    let mixed_bf16_bytes = zero_padded_rows
        .checked_mul(shape.hidden_size)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("hc_gated_mix_bf16 mixed_bf16 overflow".into()))?;

    check_min_bytes(up_gate, up_bytes, "hc_gated_mix_bf16.up_gate")?;
    check_min_bytes(mixed_bf16, mixed_bf16_bytes, "hc_gated_mix_bf16.mixed_bf16")?;
    check_aligned(
        normed_bf16.buf(),
        size_of::<u16>(),
        "hc_gated_mix_bf16.normed_bf16",
    )?;
    check_aligned(up_gate, up_elem, "hc_gated_mix_bf16.up_gate")?;
    check_aligned(
        mixed_bf16,
        BF16_ACT_MIN_ALIGN,
        "hc_gated_mix_bf16.mixed_bf16",
    )?;
    ensure_disjoint_buffers(mixed_bf16, "mixed_bf16", normed_bf16.buf(), "normed_bf16")?;
    ensure_disjoint_buffers(mixed_bf16, "mixed_bf16", up_gate, "up_gate")?;

    let f32_bind = if let Some(dst_f32) = mixed_f32 {
        let f32_bytes = shape
            .tokens
            .checked_mul(shape.hidden_size)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or_else(|| GpuError::Encode("hc_gated_mix_bf16 mixed_f32 overflow".into()))?;
        check_min_bytes(dst_f32, f32_bytes, "hc_gated_mix_bf16.mixed_f32")?;
        check_aligned(dst_f32, size_of::<f32>(), "hc_gated_mix_bf16.mixed_f32")?;
        ensure_disjoint_buffers(dst_f32, "mixed_f32", normed_bf16.buf(), "normed_bf16")?;
        ensure_disjoint_buffers(dst_f32, "mixed_f32", up_gate, "up_gate")?;
        ensure_disjoint_buffers(dst_f32, "mixed_f32", mixed_bf16, "mixed_bf16")?;
        dst_f32
    } else {
        mixed_bf16
    };

    let up_vec_align = if up_is_bf16 { 8 } else { 16 };
    let vec4_ok = shape.hidden_size.is_multiple_of(4)
        && is_aligned(normed_bf16.buf(), 8)
        && is_aligned(up_gate, up_vec_align)
        && is_aligned(mixed_bf16, 8)
        && mixed_f32.is_none_or(|b| is_aligned(b, 16));

    let mut flags = 0u32;
    if vec4_ok {
        flags |= HC_BF16_FLAG_VEC4_OK;
    }
    if up_is_bf16 {
        flags |= HC_BF16_FLAG_SRC_BF16;
    }
    if mixed_f32.is_some() {
        flags |= HC_BF16_FLAG_WRITE_F32;
    }

    let inv_num_streams = 1.0f32 / (shape.num_streams as f32);
    let params = HcGatedMixBf16Params {
        tokens: shape.tokens as u32,
        zero_padded_rows: zero_padded_rows as u32,
        num_streams: shape.num_streams as u32,
        hidden_size: shape.hidden_size as u32,
        inv_num_streams,
        flags,
        pad0: 0,
        pad1: 0,
    };

    let work_cols = if vec4_ok {
        shape.hidden_size / 4
    } else {
        shape.hidden_size
    };
    let out_act = RawBf16Act::new(
        mixed_bf16.clone(),
        shape.tokens,
        zero_padded_rows,
        shape.hidden_size,
    )?;
    encoder.bind(0, normed_bf16.buf());
    encoder.bind(1, up_gate);
    encoder.bind(2, mixed_bf16);
    encoder.bind(3, f32_bind);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(
        HC_GATED_MIX_BF16_KERNEL,
        work_cols.div_ceil(128),
        zero_padded_rows,
        128,
    )?;
    Ok(out_act)
}

/// Encode fused per-head `RMSNorm(delta_out, norm_weight, eps) * sigmoid(z)` directly
/// into contiguous row-major RNE BF16 [`RawBf16Act`] (`head_dim == 128`) with tail rows
/// `rows..zero_padded_rows` zero-filled.
///
/// `z_bf16_layout`: `Some((z_col_offset, z_stride))` reads strided/dense BF16 `z`;
/// `None` reads dense FP32 `z` (`[rows, heads * head_dim]`).
#[allow(clippy::too_many_arguments)]
pub fn encode_gdn_norm_sigmoid_to_bf16_into(
    encoder: &Encoder<'_>,
    rows: usize,
    zero_padded_rows: usize,
    heads: usize,
    head_dim: usize,
    eps: f32,
    delta_out: &Buffer,
    delta_is_bf16: bool,
    z: &Buffer,
    z_bf16_layout: Option<(usize, usize)>,
    norm_weight: &Buffer,
    out_bf16: &Buffer,
) -> Result<RawBf16Act, GpuError> {
    if rows == 0
        || heads == 0
        || head_dim != 128
        || zero_padded_rows < rows
        || !eps.is_finite()
        || eps <= 0.0
    {
        return Err(GpuError::Encode(format!(
            "gdn_norm_sigmoid_to_bf16 invalid shape rows={rows} padded={zero_padded_rows} heads={heads} head_dim={head_dim} eps={eps}"
        )));
    }
    let cols = heads
        .checked_mul(head_dim)
        .ok_or_else(|| GpuError::Encode("gdn_norm_sigmoid_to_bf16 cols overflow".into()))?;
    let delta_elem = if delta_is_bf16 {
        size_of::<u16>()
    } else {
        size_of::<f32>()
    };
    let delta_bytes = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(delta_elem))
        .ok_or_else(|| GpuError::Encode("gdn_norm_sigmoid_to_bf16 delta overflow".into()))?;
    let (z_is_bf16, z_col_offset, z_stride, z_bytes) = match z_bf16_layout {
        Some((off, stride)) => {
            if !off.is_multiple_of(4)
                || !stride.is_multiple_of(4)
                || off.saturating_add(cols) > stride
            {
                return Err(GpuError::Encode(format!(
                    "gdn_norm_sigmoid_to_bf16 invalid BF16 z layout off={off} stride={stride} cols={cols}"
                )));
            }
            let bytes = rows
                .checked_mul(stride)
                .and_then(|n| n.checked_mul(size_of::<u16>()))
                .ok_or_else(|| GpuError::Encode("gdn_norm_sigmoid_to_bf16 z overflow".into()))?;
            (true, off, stride, bytes)
        }
        None => {
            let bytes = rows
                .checked_mul(cols)
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                .ok_or_else(|| GpuError::Encode("gdn_norm_sigmoid_to_bf16 z overflow".into()))?;
            (false, 0, cols, bytes)
        }
    };
    let out_bytes = zero_padded_rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("gdn_norm_sigmoid_to_bf16 out overflow".into()))?;

    check_min_bytes(delta_out, delta_bytes, "gdn_norm_sigmoid_to_bf16.delta_out")?;
    check_min_bytes(z, z_bytes, "gdn_norm_sigmoid_to_bf16.z")?;
    check_min_bytes(
        norm_weight,
        head_dim * size_of::<f32>(),
        "gdn_norm_sigmoid_to_bf16.norm_weight",
    )?;
    check_min_bytes(out_bf16, out_bytes, "gdn_norm_sigmoid_to_bf16.out_bf16")?;

    check_aligned(
        delta_out,
        if delta_is_bf16 { 8 } else { 16 },
        "gdn_norm_sigmoid_to_bf16.delta_out",
    )?;
    check_aligned(
        z,
        if z_is_bf16 { 8 } else { 16 },
        "gdn_norm_sigmoid_to_bf16.z",
    )?;
    check_aligned(norm_weight, 16, "gdn_norm_sigmoid_to_bf16.norm_weight")?;
    check_aligned(
        out_bf16,
        BF16_ACT_MIN_ALIGN,
        "gdn_norm_sigmoid_to_bf16.out_bf16",
    )?;

    ensure_disjoint_buffers(out_bf16, "out_bf16", delta_out, "delta_out")?;
    ensure_disjoint_buffers(out_bf16, "out_bf16", z, "z")?;
    ensure_disjoint_buffers(out_bf16, "out_bf16", norm_weight, "norm_weight")?;

    let mut flags = 0u32;
    if delta_is_bf16 {
        flags |= HC_BF16_FLAG_DELTA_BF16;
    }
    if z_is_bf16 {
        flags |= HC_BF16_FLAG_Z_BF16;
    }

    let params = GdnNormSigmoidBf16Params {
        rows: rows as u32,
        zero_padded_rows: zero_padded_rows as u32,
        heads: heads as u32,
        head_dim: head_dim as u32,
        z_stride: z_stride as u32,
        z_col_offset: z_col_offset as u32,
        eps,
        flags,
    };

    let out_act = RawBf16Act::new(out_bf16.clone(), rows, zero_padded_rows, cols)?;
    encoder.bind(0, delta_out);
    encoder.bind(1, z);
    encoder.bind(2, norm_weight);
    encoder.bind(3, out_bf16);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(
        GDN_NORM_SIGMOID_TO_BF16_KERNEL,
        heads.div_ceil(4),
        zero_padded_rows,
        128,
    )?;
    Ok(out_act)
}

/// Encode fused `out_bf16[t, d] = bf16_rne(x[t, d] * sigmoid(gate[t, d]))` into a
/// typed [`RawBf16Act`] with tail rows `tokens..zero_padded_rows` zero-filled.
#[allow(clippy::too_many_arguments)]
pub fn encode_mul_sigmoid_to_bf16_into(
    encoder: &Encoder<'_>,
    tokens: usize,
    zero_padded_rows: usize,
    width: usize,
    x: &Buffer,
    gate: &Buffer,
    out_bf16: &Buffer,
) -> Result<RawBf16Act, GpuError> {
    if tokens == 0 || width == 0 || zero_padded_rows < tokens {
        return Err(GpuError::Encode(format!(
            "mul_sigmoid_to_bf16 invalid shape tokens={tokens} padded={zero_padded_rows} width={width}"
        )));
    }
    let in_bytes = tokens
        .checked_mul(width)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("mul_sigmoid_to_bf16 input overflow".into()))?;
    let out_bytes = zero_padded_rows
        .checked_mul(width)
        .and_then(|n| n.checked_mul(size_of::<u16>()))
        .ok_or_else(|| GpuError::Encode("mul_sigmoid_to_bf16 output overflow".into()))?;

    check_min_bytes(x, in_bytes, "mul_sigmoid_to_bf16.x")?;
    check_min_bytes(gate, in_bytes, "mul_sigmoid_to_bf16.gate")?;
    check_min_bytes(out_bf16, out_bytes, "mul_sigmoid_to_bf16.out_bf16")?;
    check_aligned(x, size_of::<f32>(), "mul_sigmoid_to_bf16.x")?;
    check_aligned(gate, size_of::<f32>(), "mul_sigmoid_to_bf16.gate")?;
    check_aligned(out_bf16, BF16_ACT_MIN_ALIGN, "mul_sigmoid_to_bf16.out_bf16")?;
    ensure_disjoint_buffers(out_bf16, "out_bf16", x, "x")?;
    ensure_disjoint_buffers(out_bf16, "out_bf16", gate, "gate")?;

    let vec4_ok = width.is_multiple_of(4)
        && is_aligned(x, 16)
        && is_aligned(gate, 16)
        && is_aligned(out_bf16, 8);
    let flags = if vec4_ok { HC_BF16_FLAG_VEC4_OK } else { 0u32 };

    let params = MulSigmoidBf16Params {
        tokens: tokens as u32,
        zero_padded_rows: zero_padded_rows as u32,
        width: width as u32,
        flags,
    };

    let work_cols = if vec4_ok { width / 4 } else { width };
    let out_act = RawBf16Act::new(out_bf16.clone(), tokens, zero_padded_rows, width)?;
    encoder.bind(0, x);
    encoder.bind(1, gate);
    encoder.bind(2, out_bf16);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(
        MUL_SIGMOID_TO_BF16_KERNEL,
        work_cols.div_ceil(128),
        zero_padded_rows,
        128,
    )?;
    Ok(out_act)
}
