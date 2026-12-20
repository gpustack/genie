//! Host dispatch wrappers for model-agnostic Conv2d subsampling, Conformer
//! convolution, additive-bias SwiGLU, per-head QK-RMSNorm + NeoX RoPE,
//! mask-aware / ragged bidirectional attention (`head_dim in {96, 128, 160}`),
//! dense dilated Conv1d, and utterance-wide masked GroupNorm.

#![forbid(unsafe_code)]

use std::mem::size_of;

use super::activation::ensure_disjoint_buffers;
use super::{Buffer, Encoder, GpuError};

// ---------------------------------------------------------------------------
// Kernel manifests and collectors
// ---------------------------------------------------------------------------

pub const CONV2D_KERNEL_STEM: &str = "nn_conv2d";
pub const CONV2D_SUB_K3S2P1_F32_KERNEL: &str = "conv2d_sub_k3s2p1_f32";
pub const CONV2D_DW_K3S2P1_F32_KERNEL: &str = "conv2d_dw_k3s2p1_f32";
pub const CONV2D_PW_K1S1_F32_KERNEL: &str = "conv2d_pw_k1s1_f32";
pub const CONV2D_KERNELS: &[&str] = &[
    CONV2D_SUB_K3S2P1_F32_KERNEL,
    CONV2D_DW_K3S2P1_F32_KERNEL,
    CONV2D_PW_K1S1_F32_KERNEL,
];

pub const CONFORMER_KERNEL_STEM: &str = "nn_conformer";
pub const SWIGLU_BIAS_F32_KERNEL: &str = "swiglu_bias_f32";
pub const SWIGLU_BIAS_TO_F16_KERNEL: &str = "swiglu_bias_to_f16";
pub const BIAS_ADD_SCALE_RESIDUAL_F32_KERNEL: &str = "bias_add_scale_residual_f32";
pub const CONFORMER_GLU_DWCONV1D_SILU_F32_KERNEL: &str = "conformer_glu_dwconv1d_silu_f32";
pub const QK_RMSNORM_ROPE_F32_KERNEL: &str = "qk_rmsnorm_rope_f32";
pub const QK_RMSNORM_ROPE_BF16_KERNEL: &str = "qk_rmsnorm_rope_bf16";
pub const CONV1D_DILATED_DENSE_F32_KERNEL: &str = "conv1d_dilated_dense_f32";
pub const MASKED_GROUP_NORM_F32_KERNEL: &str = "masked_group_norm_f32";
pub const MASKED_GROUP_NORM_SUM_F32_KERNEL: &str = "masked_group_norm_sum_f32";
pub const MASKED_GROUP_NORM_VAR_F32_KERNEL: &str = "masked_group_norm_var_f32";
pub const MASKED_GROUP_NORM_SCALE_F32_KERNEL: &str = "masked_group_norm_scale_f32";
pub const LOG_SOFTMAX_GATHER_COLS_F32_KERNEL: &str = "log_softmax_gather_cols_f32";
pub const SELF_KV_CACHE_WRITE_F32_KERNEL: &str = "self_kv_cache_write_f32";
pub const DECODE_CAUSAL_ATTN_ONLINE_F32_KERNEL: &str = "decode_causal_attn_online_f32";
pub const DECODE_CROSS_ATTN_BATCHED_F32_KERNEL: &str = "decode_cross_attn_batched_f32";
pub const GATHER_STRIDED_ROWS_F32_KERNEL: &str = "gather_strided_rows_f32";
pub const QKV_SPLIT_QK_RMSNORM_ROPE_F32_KERNEL: &str = "qkv_split_qk_rmsnorm_rope_f32";
pub const DECODER_SELF_QKV_PREP_F32_KERNEL: &str = "decoder_self_qkv_prep_f32";
pub const MASKED_GROUP_NORM_T_BLOCK: usize = 32;
pub const CONFORMER_KERNELS: &[&str] = &[
    SWIGLU_BIAS_F32_KERNEL,
    SWIGLU_BIAS_TO_F16_KERNEL,
    BIAS_ADD_SCALE_RESIDUAL_F32_KERNEL,
    CONFORMER_GLU_DWCONV1D_SILU_F32_KERNEL,
    QK_RMSNORM_ROPE_F32_KERNEL,
    QK_RMSNORM_ROPE_BF16_KERNEL,
    CONV1D_DILATED_DENSE_F32_KERNEL,
    MASKED_GROUP_NORM_F32_KERNEL,
    MASKED_GROUP_NORM_SUM_F32_KERNEL,
    MASKED_GROUP_NORM_VAR_F32_KERNEL,
    MASKED_GROUP_NORM_SCALE_F32_KERNEL,
    LOG_SOFTMAX_GATHER_COLS_F32_KERNEL,
    SELF_KV_CACHE_WRITE_F32_KERNEL,
    DECODE_CAUSAL_ATTN_ONLINE_F32_KERNEL,
    DECODE_CROSS_ATTN_BATCHED_F32_KERNEL,
    GATHER_STRIDED_ROWS_F32_KERNEL,
    QKV_SPLIT_QK_RMSNORM_ROPE_F32_KERNEL,
    DECODER_SELF_QKV_PREP_F32_KERNEL,
];

pub const BIDIR_ATTN_KERNEL_STEM: &str = "nn_bidir_attn";
pub const BIDIR_ATTN_F32_KERNEL: &str = "bidir_attn_f32";
pub const BIDIR_ATTN_BF16_KERNEL: &str = "bidir_attn_bf16";
pub const BIDIR_ATTN_MMA_D96_F32_KERNEL: &str = "bidir_attn_mma_d96_f32";
pub const BIDIR_ATTN_MMA_D128_F32_KERNEL: &str = "bidir_attn_mma_d128_f32";
pub const BIDIR_ATTN_MMA_D160_F32_KERNEL: &str = "bidir_attn_mma_d160_f32";
pub const BIDIR_ATTN_MMA_D96_BF16_KERNEL: &str = "bidir_attn_mma_d96_bf16";
pub const BIDIR_ATTN_MMA_D128_BF16_KERNEL: &str = "bidir_attn_mma_d128_bf16";
pub const BIDIR_ATTN_MMA_D160_BF16_KERNEL: &str = "bidir_attn_mma_d160_bf16";
pub const BIDIR_ATTN_MMA_KERNELS: &[&str] = &[
    BIDIR_ATTN_MMA_D96_F32_KERNEL,
    BIDIR_ATTN_MMA_D128_F32_KERNEL,
    BIDIR_ATTN_MMA_D160_F32_KERNEL,
    BIDIR_ATTN_MMA_D96_BF16_KERNEL,
    BIDIR_ATTN_MMA_D128_BF16_KERNEL,
    BIDIR_ATTN_MMA_D160_BF16_KERNEL,
];
pub const BIDIR_ATTN_KERNELS: &[&str] = &[
    BIDIR_ATTN_F32_KERNEL,
    BIDIR_ATTN_BF16_KERNEL,
    BIDIR_ATTN_MMA_D96_F32_KERNEL,
    BIDIR_ATTN_MMA_D128_F32_KERNEL,
    BIDIR_ATTN_MMA_D160_F32_KERNEL,
    BIDIR_ATTN_MMA_D96_BF16_KERNEL,
    BIDIR_ATTN_MMA_D128_BF16_KERNEL,
    BIDIR_ATTN_MMA_D160_BF16_KERNEL,
];

pub const BIDIR_ATTN_TENSOR_KERNEL_STEM: &str = "nn_bidir_attn_tensor";
pub const BIDIR_ATTN_TENSOR_D96_BF16_KERNEL: &str = "bidir_attn_tensor_d96_bf16";
pub const BIDIR_ATTN_TENSOR_D128_BF16_KERNEL: &str = "bidir_attn_tensor_d128_bf16";
pub const BIDIR_ATTN_TENSOR_D160_BF16_KERNEL: &str = "bidir_attn_tensor_d160_bf16";
pub const BIDIR_ATTN_TENSOR_D96_F32_KERNEL: &str = "bidir_attn_tensor_d96_f32";
pub const BIDIR_ATTN_TENSOR_D128_F32_KERNEL: &str = "bidir_attn_tensor_d128_f32";
pub const BIDIR_ATTN_TENSOR_D160_F32_KERNEL: &str = "bidir_attn_tensor_d160_f32";
pub const BIDIR_ATTN_TENSOR_KERNELS: &[&str] = &[
    BIDIR_ATTN_TENSOR_D96_BF16_KERNEL,
    BIDIR_ATTN_TENSOR_D128_BF16_KERNEL,
    BIDIR_ATTN_TENSOR_D160_BF16_KERNEL,
    BIDIR_ATTN_TENSOR_D96_F32_KERNEL,
    BIDIR_ATTN_TENSOR_D128_F32_KERNEL,
    BIDIR_ATTN_TENSOR_D160_F32_KERNEL,
];

/// Collector returning every baseline + optional Metal 4 kernel required by
/// the Conv2d / Conformer / bidirectional-attention / boundary-head family.
/// (`Device::open` automatically skips `BIDIR_ATTN_TENSOR_KERNELS` on non-Apple10 / Metal 3 hosts.)
pub fn required_conformer_kernels() -> Vec<&'static str> {
    let mut out = Vec::with_capacity(
        CONV2D_KERNELS.len()
            + CONFORMER_KERNELS.len()
            + BIDIR_ATTN_KERNELS.len()
            + BIDIR_ATTN_TENSOR_KERNELS.len(),
    );
    out.extend_from_slice(CONV2D_KERNELS);
    out.extend_from_slice(CONFORMER_KERNELS);
    out.extend_from_slice(BIDIR_ATTN_KERNELS);
    out.extend_from_slice(BIDIR_ATTN_TENSOR_KERNELS);
    out
}

// ---------------------------------------------------------------------------
// Flags matching MSL shaders
// ---------------------------------------------------------------------------

const CONV2D_FLAG_WEIGHT_F32: u32 = 1 << 0;
const CONV2D_FLAG_BIAS_F32: u32 = 1 << 1;
const CONV2D_FLAG_HAS_BIAS: u32 = 1 << 2;
const CONV2D_FLAG_ACT_SILU: u32 = 1 << 3;
const CONV2D_FLAG_HAS_VALID_LEN: u32 = 1 << 4;

const SWIGLU_BIAS_FLAG_GATE_BIAS: u32 = 1 << 0;
const SWIGLU_BIAS_FLAG_UP_BIAS: u32 = 1 << 1;
const SWIGLU_BIAS_FLAG_GATE_BIAS_F32: u32 = 1 << 2;
const SWIGLU_BIAS_FLAG_UP_BIAS_F32: u32 = 1 << 3;
const SWIGLU_BIAS_FLAG_INTERLEAVED_GATE_UP: u32 = 1 << 4;

const QKV_SPLIT_FLAG_HAS_VALID_LEN: u32 = 1 << 0;
const QKV_SPLIT_FLAG_HAS_QKV_BIAS: u32 = 1 << 1;
const QKV_SPLIT_FLAG_BIAS_F32: u32 = 1 << 2;

const BIAS_RES_FLAG_HAS_BIAS: u32 = 1 << 0;
const BIAS_RES_FLAG_BIAS_F32: u32 = 1 << 1;
const BIAS_RES_FLAG_HAS_RESIDUAL: u32 = 1 << 2;
const BIAS_RES_FLAG_HAS_VALID_LEN: u32 = 1 << 3;

const CONFORMER_CONV_MAX_KERNEL: usize = 33;
const CONFORMER_CONV_FLAG_HAS_PW_BIAS: u32 = 1 << 0;
const CONFORMER_CONV_FLAG_PW_BIAS_F32: u32 = 1 << 1;
const CONFORMER_CONV_FLAG_DW_W_F32: u32 = 1 << 2;
const CONFORMER_CONV_FLAG_DW_B_F32: u32 = 1 << 3;
const CONFORMER_CONV_FLAG_HAS_DW_BIAS: u32 = 1 << 4;
const CONFORMER_CONV_FLAG_HAS_VALID: u32 = 1 << 5;
const CONFORMER_CONV_FLAG_RAGGED: u32 = 1 << 6;

const QK_NORM_FLAG_INPUT_BF16: u32 = 1 << 0;
const QK_NORM_FLAG_WEIGHT_F32: u32 = 1 << 1;
const QK_NORM_FLAG_HAS_VALID_LEN: u32 = 1 << 2;
const QK_NORM_FLAG_RAGGED: u32 = 1 << 3;
const QK_NORM_FLAG_POS_OFFSETS: u32 = 1 << 4;

const BIDIR_ATTN_FLAG_HAS_VALID_LEN: u32 = 1 << 0;
const BIDIR_ATTN_FLAG_RAGGED: u32 = 1 << 1;

const DILATED_CONV1D_ACT_NONE: u32 = 0;
const DILATED_CONV1D_ACT_SILU: u32 = 1;
const DILATED_CONV1D_ACT_GELU_EXACT: u32 = 2;

const DILATED_CONV1D_FLAG_WEIGHT_F32: u32 = 1 << 0;
const DILATED_CONV1D_FLAG_BIAS_F32: u32 = 1 << 1;
const DILATED_CONV1D_FLAG_HAS_BIAS: u32 = 1 << 2;
const DILATED_CONV1D_FLAG_HAS_RESIDUAL: u32 = 1 << 3;
const DILATED_CONV1D_FLAG_HAS_VALID_LEN: u32 = 1 << 4;

const MASKED_GN_FLAG_WEIGHT_F32: u32 = 1 << 0;
const MASKED_GN_FLAG_BIAS_F32: u32 = 1 << 1;
const MASKED_GN_FLAG_HAS_AFFINE: u32 = 1 << 2;
const MASKED_GN_FLAG_HAS_VALID_LEN: u32 = 1 << 3;

const MAX_QK_HEAD_DIM: usize = 256;
const MAX_BIDIR_FAST_HEAD_DIM: usize = 256;
const CONV2D_PW_BM_CO: usize = 64;
const CONV2D_PW_BN_F: usize = 32;
const DILATED_CONV1D_BM_T: usize = 32;
const DILATED_CONV1D_BN_CO: usize = 64;
const BIDIR_TILE_Q: usize = 32;

// ---------------------------------------------------------------------------
// Compiler-verified `#[repr(C)]` constant-buffer parameter blocks
// ---------------------------------------------------------------------------

metal_params! {
    /// Mirrors `struct Conv2dSubParams` in `crates/metal/kernels/nn_conv2d.metal`.
    struct Conv2dSubParams {
        batch_size: u32,
        in_channels: u32,
        out_channels: u32,
        in_t: u32,
        in_f: u32,
        out_t: u32,
        out_f: u32,
        flags: u32,
    }
}
const _: () = assert!(size_of::<Conv2dSubParams>() == 32);

metal_params! {
    /// Mirrors `struct SwigluBiasParams` in `crates/metal/kernels/nn_conformer.metal`.
    struct SwigluBiasParams {
        rows: u32,
        cols: u32,
        padded_rows: u32,
        flags: u32,
    }
}
const _: () = assert!(size_of::<SwigluBiasParams>() == 16);

metal_params! {
    /// Mirrors `struct BiasResidualParams` in `crates/metal/kernels/nn_conformer.metal`.
    struct BiasResidualParams {
        batch_size: u32,
        seq_len: u32,
        cols: u32,
        flags: u32,
        scale: f32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}
const _: () = assert!(size_of::<BiasResidualParams>() == 32);

metal_params! {
    /// Mirrors `struct ConformerConvParams` in `crates/metal/kernels/nn_conformer.metal`.
    struct ConformerConvParams {
        batch_size: u32,
        seq_len: u32,
        channels: u32,
        kernel_size: u32,
        flags: u32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}
const _: () = assert!(size_of::<ConformerConvParams>() == 32);

metal_params! {
    /// Mirrors `struct QkRmsNormRopeParams` in `crates/metal/kernels/nn_conformer.metal`.
    struct QkRmsNormRopeParams {
        batch_size: u32,
        seq_len: u32,
        num_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        pos_offset: u32,
        eps: f32,
        rope_theta: f32,
        flags: u32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}
const _: () = assert!(size_of::<QkRmsNormRopeParams>() == 48);

metal_params! {
    /// Mirrors `struct BidirAttnParams` in `nn_bidir_attn*.metal`.
    struct BidirAttnParams {
        batch_size: u32,
        seq_len: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        scale: f32,
        flags: u32,
        max_seq_len: u32,
    }
}
const _: () = assert!(size_of::<BidirAttnParams>() == 32);

metal_params! {
    /// Mirrors `struct DilatedDenseConv1dParams` in `crates/metal/kernels/nn_conformer.metal`.
    struct DilatedDenseConv1dParams {
        batch_size: u32,
        seq_len: u32,
        in_channels: u32,
        out_channels: u32,
        kernel_size: u32,
        dilation: u32,
        padding: u32,
        activation: u32,
        flags: u32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}
const _: () = assert!(size_of::<DilatedDenseConv1dParams>() == 48);

metal_params! {
    /// Mirrors `struct MaskedGroupNormParams` in `crates/metal/kernels/nn_conformer.metal`.
    struct MaskedGroupNormParams {
        batch_size: u32,
        seq_len: u32,
        channels: u32,
        num_groups: u32,
        eps: f32,
        flags: u32,
        t_blocks: u32,
        pad1: u32,
    }
}
const _: () = assert!(size_of::<MaskedGroupNormParams>() == 32);

// ---------------------------------------------------------------------------
// Public enums
// ---------------------------------------------------------------------------

/// Element precision for raw weight/bias/activation buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamDtype {
    Bf16,
    F32,
}

impl ParamDtype {
    #[inline]
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::Bf16 => size_of::<u16>(),
            Self::F32 => size_of::<f32>(),
        }
    }
}

/// Fused activation for `conv1d_dilated_dense_f32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvActivation {
    None,
    Silu,
    GeluExact,
}

impl ConvActivation {
    const fn code(self) -> u32 {
        match self {
            Self::None => DILATED_CONV1D_ACT_NONE,
            Self::Silu => DILATED_CONV1D_ACT_SILU,
            Self::GeluExact => DILATED_CONV1D_ACT_GELU_EXACT,
        }
    }
}

/// Backend schedule selector for mask-aware / ragged bidirectional attention.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BidirAttnSchedule {
    #[default]
    Auto,
    ExactOnline,
    HalfMma,
    TensorOps,
}

// ---------------------------------------------------------------------------
// Shared validation helpers
// ---------------------------------------------------------------------------

fn checked_u32(op: &str, field: &str, value: usize) -> Result<u32, GpuError> {
    u32::try_from(value).map_err(|_| GpuError::Encode(format!("{op} {field} ({value}) > u32::MAX")))
}

fn require_nonzero(op: &str, field: &str, value: usize) -> Result<(), GpuError> {
    if value == 0 {
        return Err(GpuError::Encode(format!("{op} requires non-zero {field}")));
    }
    Ok(())
}

fn checked_mul_bytes(
    op: &str,
    label: &str,
    dims: &[usize],
    elem_bytes: usize,
) -> Result<usize, GpuError> {
    let mut total = elem_bytes;
    for &d in dims {
        total = total
            .checked_mul(d)
            .ok_or_else(|| GpuError::Encode(format!("{op} {label} byte length overflow")))?;
    }
    Ok(total)
}

fn check_buf_range(
    op: &str,
    label: &str,
    buf: &Buffer,
    offset_bytes: usize,
    needed_bytes: usize,
    align_bytes: usize,
) -> Result<(), GpuError> {
    let physical_offset = buf
        .span_offset()
        .checked_add(offset_bytes)
        .ok_or_else(|| GpuError::Encode(format!("{op} {label} physical offset overflow")))?;
    if !physical_offset.is_multiple_of(align_bytes) {
        return Err(GpuError::Encode(format!(
            "{op} {label} physical offset ({physical_offset}) must be {align_bytes}-byte aligned"
        )));
    }
    let end = offset_bytes
        .checked_add(needed_bytes)
        .ok_or_else(|| GpuError::Encode(format!("{op} {label} offset + length overflow")))?;
    if end > buf.len() {
        return Err(GpuError::RangeOutOfBounds {
            offset: offset_bytes,
            len: needed_bytes,
            available: buf.len(),
        });
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct BufRange<'a> {
    buf: &'a Buffer,
    offset: usize,
    len: usize,
    label: &'static str,
}

fn ensure_disjoint_ranges(lhs: BufRange<'_>, rhs: BufRange<'_>) -> Result<(), GpuError> {
    let lhs_view = lhs.buf.byte_slice(lhs.offset, lhs.len)?;
    let rhs_view = rhs.buf.byte_slice(rhs.offset, rhs.len)?;
    ensure_disjoint_buffers(&lhs_view, lhs.label, &rhs_view, rhs.label)
}

// ---------------------------------------------------------------------------
// 1. Conv2d subsampling (`nn_conv2d.metal`)
// ---------------------------------------------------------------------------

/// Spatial output dimension for `kernel_size = 3, stride = 2, padding = 1`.
pub const fn conv2d_k3s2p1_out_dim(in_dim: usize) -> usize {
    if in_dim == 0 {
        0
    } else {
        (in_dim - 1) / 2 + 1
    }
}

/// Launch descriptor for `conv2d_sub_k3s2p1_f32` and `conv2d_dw_k3s2p1_f32`.
pub struct Conv2dSubLaunch<'a> {
    pub batch_size: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub in_t: usize,
    pub in_f: usize,
    pub out_t: usize,
    pub out_f: usize,
    pub weight_dtype: ParamDtype,
    pub bias_dtype: ParamDtype,
    pub apply_silu: bool,
    pub x: &'a Buffer,
    pub weight: &'a Buffer,
    pub bias: Option<&'a Buffer>,
    pub valid_in_lens: Option<&'a Buffer>,
    pub out: &'a Buffer,
}

/// Launch descriptor for `conv2d_pw_k1s1_f32` (`[B, T, C_in, F] -> [B, T, C_out, F]`).
pub struct Conv2dPwLaunch<'a> {
    pub batch_size: usize,
    pub seq_len: usize,
    pub freq_bins: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub weight_dtype: ParamDtype,
    pub bias_dtype: ParamDtype,
    pub apply_silu: bool,
    pub x: &'a Buffer,
    pub weight: &'a Buffer,
    pub bias: Option<&'a Buffer>,
    pub valid_lens: Option<&'a Buffer>,
    pub out: &'a Buffer,
}

fn encode_conv2d_strided(
    encoder: &Encoder<'_>,
    op: &'static str,
    depthwise: bool,
    launch: &Conv2dSubLaunch<'_>,
) -> Result<(), GpuError> {
    for (name, val) in [
        ("batch_size", launch.batch_size),
        ("in_channels", launch.in_channels),
        ("out_channels", launch.out_channels),
        ("in_t", launch.in_t),
        ("in_f", launch.in_f),
        ("out_t", launch.out_t),
        ("out_f", launch.out_f),
    ] {
        require_nonzero(op, name, val)?;
    }
    if depthwise && launch.in_channels != launch.out_channels {
        return Err(GpuError::Encode(format!(
            "{op} requires in_channels == out_channels, got {} vs {}",
            launch.in_channels, launch.out_channels
        )));
    }
    let exp_t = conv2d_k3s2p1_out_dim(launch.in_t);
    let exp_f = conv2d_k3s2p1_out_dim(launch.in_f);
    if launch.out_t != exp_t || launch.out_f != exp_f {
        return Err(GpuError::Encode(format!(
            "{op} expected out_t={exp_t}, out_f={exp_f} for in_t={}, in_f={}, got {}, {}",
            launch.in_t, launch.in_f, launch.out_t, launch.out_f
        )));
    }
    ensure_disjoint_buffers(launch.x, "x", launch.out, "out")?;

    let x_bytes = checked_mul_bytes(
        op,
        "x",
        &[
            launch.batch_size,
            launch.in_t,
            launch.in_channels,
            launch.in_f,
        ],
        size_of::<f32>(),
    )?;
    let out_bytes = checked_mul_bytes(
        op,
        "out",
        &[
            launch.batch_size,
            launch.out_t,
            launch.out_channels,
            launch.out_f,
        ],
        size_of::<f32>(),
    )?;
    let w_bytes = if depthwise {
        checked_mul_bytes(
            op,
            "weight",
            &[launch.out_channels, 9],
            launch.weight_dtype.elem_bytes(),
        )?
    } else {
        checked_mul_bytes(
            op,
            "weight",
            &[launch.out_channels, launch.in_channels, 9],
            launch.weight_dtype.elem_bytes(),
        )?
    };
    check_buf_range(op, "x", launch.x, 0, x_bytes, size_of::<f32>())?;
    check_buf_range(
        op,
        "weight",
        launch.weight,
        0,
        w_bytes,
        launch.weight_dtype.elem_bytes(),
    )?;
    check_buf_range(op, "out", launch.out, 0, out_bytes, size_of::<f32>())?;

    let mut flags = 0u32;
    if launch.weight_dtype == ParamDtype::F32 {
        flags |= CONV2D_FLAG_WEIGHT_F32;
    }
    if launch.bias_dtype == ParamDtype::F32 {
        flags |= CONV2D_FLAG_BIAS_F32;
    }
    if let Some(bias) = launch.bias {
        let b_bytes = checked_mul_bytes(
            op,
            "bias",
            &[launch.out_channels],
            launch.bias_dtype.elem_bytes(),
        )?;
        check_buf_range(op, "bias", bias, 0, b_bytes, launch.bias_dtype.elem_bytes())?;
        flags |= CONV2D_FLAG_HAS_BIAS;
    }
    if launch.apply_silu {
        flags |= CONV2D_FLAG_ACT_SILU;
    }
    if let Some(valid) = launch.valid_in_lens {
        let v_bytes =
            checked_mul_bytes(op, "valid_in_lens", &[launch.batch_size], size_of::<u32>())?;
        check_buf_range(op, "valid_in_lens", valid, 0, v_bytes, size_of::<u32>())?;
        flags |= CONV2D_FLAG_HAS_VALID_LEN;
    }

    let params = Conv2dSubParams {
        batch_size: checked_u32(op, "batch_size", launch.batch_size)?,
        in_channels: checked_u32(op, "in_channels", launch.in_channels)?,
        out_channels: checked_u32(op, "out_channels", launch.out_channels)?,
        in_t: checked_u32(op, "in_t", launch.in_t)?,
        in_f: checked_u32(op, "in_f", launch.in_f)?,
        out_t: checked_u32(op, "out_t", launch.out_t)?,
        out_f: checked_u32(op, "out_f", launch.out_f)?,
        flags,
    };

    let total_cf = launch
        .out_channels
        .checked_mul(launch.out_f)
        .ok_or_else(|| GpuError::Encode(format!("{op} out_channels * out_f overflow")))?;

    encoder.bind(0, launch.x);
    encoder.bind(1, launch.weight);
    encoder.bind(2, launch.bias.unwrap_or(launch.x));
    encoder.bind(3, launch.valid_in_lens.unwrap_or(launch.x));
    encoder.bind(4, launch.out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        op,
        total_cf.div_ceil(256),
        launch.out_t,
        launch.batch_size,
        256,
    )
}

/// Dispatch standard 2D convolution (`k=3, s=2, p=1`) on `[B, T, C, F]`.
pub fn encode_conv2d_sub_k3s2p1_f32(
    encoder: &Encoder<'_>,
    launch: &Conv2dSubLaunch<'_>,
) -> Result<(), GpuError> {
    encode_conv2d_strided(encoder, CONV2D_SUB_K3S2P1_F32_KERNEL, false, launch)
}

/// Dispatch depthwise 2D convolution (`k=3, s=2, p=1, groups=C`) on `[B, T, C, F]`.
pub fn encode_conv2d_dw_k3s2p1_f32(
    encoder: &Encoder<'_>,
    launch: &Conv2dSubLaunch<'_>,
) -> Result<(), GpuError> {
    encode_conv2d_strided(encoder, CONV2D_DW_K3S2P1_F32_KERNEL, true, launch)
}

/// Dispatch matrix-accelerated 1x1 pointwise Conv2d on `[B, T, C_in, F] -> [B, T, C_out, F]`.
pub fn encode_conv2d_pw_k1s1_f32(
    encoder: &Encoder<'_>,
    launch: &Conv2dPwLaunch<'_>,
) -> Result<(), GpuError> {
    let op = CONV2D_PW_K1S1_F32_KERNEL;
    for (name, val) in [
        ("batch_size", launch.batch_size),
        ("seq_len", launch.seq_len),
        ("freq_bins", launch.freq_bins),
        ("in_channels", launch.in_channels),
        ("out_channels", launch.out_channels),
    ] {
        require_nonzero(op, name, val)?;
    }
    ensure_disjoint_buffers(launch.x, "x", launch.out, "out")?;

    let x_bytes = checked_mul_bytes(
        op,
        "x",
        &[
            launch.batch_size,
            launch.seq_len,
            launch.in_channels,
            launch.freq_bins,
        ],
        size_of::<f32>(),
    )?;
    let out_bytes = checked_mul_bytes(
        op,
        "out",
        &[
            launch.batch_size,
            launch.seq_len,
            launch.out_channels,
            launch.freq_bins,
        ],
        size_of::<f32>(),
    )?;
    let w_bytes = checked_mul_bytes(
        op,
        "weight",
        &[launch.out_channels, launch.in_channels],
        launch.weight_dtype.elem_bytes(),
    )?;
    check_buf_range(op, "x", launch.x, 0, x_bytes, size_of::<f32>())?;
    check_buf_range(
        op,
        "weight",
        launch.weight,
        0,
        w_bytes,
        launch.weight_dtype.elem_bytes(),
    )?;
    check_buf_range(op, "out", launch.out, 0, out_bytes, size_of::<f32>())?;

    let mut flags = 0u32;
    if launch.weight_dtype == ParamDtype::F32 {
        flags |= CONV2D_FLAG_WEIGHT_F32;
    }
    if launch.bias_dtype == ParamDtype::F32 {
        flags |= CONV2D_FLAG_BIAS_F32;
    }
    if let Some(bias) = launch.bias {
        let b_bytes = checked_mul_bytes(
            op,
            "bias",
            &[launch.out_channels],
            launch.bias_dtype.elem_bytes(),
        )?;
        check_buf_range(op, "bias", bias, 0, b_bytes, launch.bias_dtype.elem_bytes())?;
        flags |= CONV2D_FLAG_HAS_BIAS;
    }
    if launch.apply_silu {
        flags |= CONV2D_FLAG_ACT_SILU;
    }
    if let Some(valid) = launch.valid_lens {
        let v_bytes = checked_mul_bytes(op, "valid_lens", &[launch.batch_size], size_of::<u32>())?;
        check_buf_range(op, "valid_lens", valid, 0, v_bytes, size_of::<u32>())?;
        flags |= CONV2D_FLAG_HAS_VALID_LEN;
    }

    let params = Conv2dSubParams {
        batch_size: checked_u32(op, "batch_size", launch.batch_size)?,
        in_channels: checked_u32(op, "in_channels", launch.in_channels)?,
        out_channels: checked_u32(op, "out_channels", launch.out_channels)?,
        in_t: checked_u32(op, "seq_len", launch.seq_len)?,
        in_f: checked_u32(op, "freq_bins", launch.freq_bins)?,
        out_t: checked_u32(op, "seq_len", launch.seq_len)?,
        out_f: checked_u32(op, "freq_bins", launch.freq_bins)?,
        flags,
    };

    let co_tiles = launch.out_channels.div_ceil(CONV2D_PW_BM_CO);
    let f_tiles = launch.freq_bins.div_ceil(CONV2D_PW_BN_F);
    let groups_x = co_tiles
        .checked_mul(f_tiles)
        .ok_or_else(|| GpuError::Encode(format!("{op} grid overflow")))?;

    encoder.bind(0, launch.x);
    encoder.bind(1, launch.weight);
    encoder.bind(2, launch.bias.unwrap_or(launch.x));
    encoder.bind(3, launch.valid_lens.unwrap_or(launch.x));
    encoder.bind(4, launch.out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups_3d(op, groups_x, launch.seq_len, launch.batch_size, 128)
}

// ---------------------------------------------------------------------------
// 2. Additive-bias SwiGLU & scaled residual (`nn_conformer.metal`)
// ---------------------------------------------------------------------------

/// Launch descriptor for `swiglu_bias_f32`.
pub struct SwigluBiasLaunch<'a> {
    pub rows: usize,
    pub cols: usize,
    pub gate_bias_dtype: ParamDtype,
    pub up_bias_dtype: ParamDtype,
    pub gate: &'a Buffer,
    pub up: &'a Buffer,
    pub gate_bias: Option<&'a Buffer>,
    pub up_bias: Option<&'a Buffer>,
    pub out: &'a Buffer,
}

/// Launch descriptor for `swiglu_bias_to_f16`.
pub struct SwigluBiasToF16Launch<'a> {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub gate_bias_dtype: ParamDtype,
    pub up_bias_dtype: ParamDtype,
    pub gate: &'a Buffer,
    pub up: &'a Buffer,
    pub gate_bias: Option<&'a Buffer>,
    pub up_bias: Option<&'a Buffer>,
    pub out: &'a Buffer,
}

/// Launch descriptor for interleaved `[rows, 2 * cols]` `swiglu_bias_f32`.
pub struct SwigluBiasInterleavedLaunch<'a> {
    pub rows: usize,
    pub cols: usize,
    pub gate_bias_dtype: ParamDtype,
    pub up_bias_dtype: ParamDtype,
    pub gate_up: &'a Buffer,
    pub gate_bias: Option<&'a Buffer>,
    pub up_bias: Option<&'a Buffer>,
    pub out: &'a Buffer,
}

/// Launch descriptor for interleaved `[rows, 2 * cols]` `swiglu_bias_to_f16`.
pub struct SwigluBiasInterleavedToF16Launch<'a> {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub gate_bias_dtype: ParamDtype,
    pub up_bias_dtype: ParamDtype,
    pub gate_up: &'a Buffer,
    pub gate_bias: Option<&'a Buffer>,
    pub up_bias: Option<&'a Buffer>,
    pub out: &'a Buffer,
}

#[allow(clippy::too_many_arguments)]
fn validate_swiglu_bias_common(
    op: &str,
    rows: usize,
    cols: usize,
    padded_rows: usize,
    interleaved: bool,
    gate_bias_dtype: ParamDtype,
    up_bias_dtype: ParamDtype,
    gate: &Buffer,
    up: &Buffer,
    gate_bias: Option<&Buffer>,
    up_bias: Option<&Buffer>,
) -> Result<SwigluBiasParams, GpuError> {
    require_nonzero(op, "rows", rows)?;
    require_nonzero(op, "cols", cols)?;
    if padded_rows < rows {
        return Err(GpuError::Encode(format!(
            "{op} requires padded_rows ({padded_rows}) >= rows ({rows})"
        )));
    }
    if interleaved {
        let io_bytes = checked_mul_bytes(op, "gate_up", &[rows, cols, 2], size_of::<f32>())?;
        check_buf_range(op, "gate_up", gate, 0, io_bytes, size_of::<f32>())?;
    } else {
        let io_bytes = checked_mul_bytes(op, "gate/up", &[rows, cols], size_of::<f32>())?;
        check_buf_range(op, "gate", gate, 0, io_bytes, size_of::<f32>())?;
        check_buf_range(op, "up", up, 0, io_bytes, size_of::<f32>())?;
    }

    let mut flags = if interleaved {
        SWIGLU_BIAS_FLAG_INTERLEAVED_GATE_UP
    } else {
        0u32
    };
    if gate_bias_dtype == ParamDtype::F32 {
        flags |= SWIGLU_BIAS_FLAG_GATE_BIAS_F32;
    }
    if up_bias_dtype == ParamDtype::F32 {
        flags |= SWIGLU_BIAS_FLAG_UP_BIAS_F32;
    }
    if let Some(gb) = gate_bias {
        let bytes = checked_mul_bytes(op, "gate_bias", &[cols], gate_bias_dtype.elem_bytes())?;
        check_buf_range(op, "gate_bias", gb, 0, bytes, gate_bias_dtype.elem_bytes())?;
        flags |= SWIGLU_BIAS_FLAG_GATE_BIAS;
    }
    if let Some(ub) = up_bias {
        let bytes = checked_mul_bytes(op, "up_bias", &[cols], up_bias_dtype.elem_bytes())?;
        check_buf_range(op, "up_bias", ub, 0, bytes, up_bias_dtype.elem_bytes())?;
        flags |= SWIGLU_BIAS_FLAG_UP_BIAS;
    }

    Ok(SwigluBiasParams {
        rows: checked_u32(op, "rows", rows)?,
        cols: checked_u32(op, "cols", cols)?,
        padded_rows: checked_u32(op, "padded_rows", padded_rows)?,
        flags,
    })
}

/// Dispatch `swiglu_bias_f32` (`out` may alias `gate` or `up`).
pub fn encode_swiglu_bias_f32(
    encoder: &Encoder<'_>,
    launch: &SwigluBiasLaunch<'_>,
) -> Result<(), GpuError> {
    let op = SWIGLU_BIAS_F32_KERNEL;
    let params = validate_swiglu_bias_common(
        op,
        launch.rows,
        launch.cols,
        launch.rows,
        false,
        launch.gate_bias_dtype,
        launch.up_bias_dtype,
        launch.gate,
        launch.up,
        launch.gate_bias,
        launch.up_bias,
    )?;
    let out_bytes = checked_mul_bytes(op, "out", &[launch.rows, launch.cols], size_of::<f32>())?;
    check_buf_range(op, "out", launch.out, 0, out_bytes, size_of::<f32>())?;

    encoder.bind(0, launch.gate);
    encoder.bind(1, launch.up);
    encoder.bind(2, launch.gate_bias.unwrap_or(launch.gate));
    encoder.bind(3, launch.up_bias.unwrap_or(launch.gate));
    encoder.bind(4, launch.out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(op, launch.cols.div_ceil(256), launch.rows, 64)
}

/// Dispatch `swiglu_bias_f32` on stacked `[rows, 2 * cols]` `gate_up` (`out` must be disjoint).
pub fn encode_swiglu_bias_interleaved_f32(
    encoder: &Encoder<'_>,
    launch: &SwigluBiasInterleavedLaunch<'_>,
) -> Result<(), GpuError> {
    let op = SWIGLU_BIAS_F32_KERNEL;
    let params = validate_swiglu_bias_common(
        op,
        launch.rows,
        launch.cols,
        launch.rows,
        true,
        launch.gate_bias_dtype,
        launch.up_bias_dtype,
        launch.gate_up,
        launch.gate_up,
        launch.gate_bias,
        launch.up_bias,
    )?;
    ensure_disjoint_buffers(launch.gate_up, "gate_up", launch.out, "out")?;
    let out_bytes = checked_mul_bytes(op, "out", &[launch.rows, launch.cols], size_of::<f32>())?;
    check_buf_range(op, "out", launch.out, 0, out_bytes, size_of::<f32>())?;

    encoder.bind(0, launch.gate_up);
    encoder.bind(1, launch.gate_up);
    encoder.bind(2, launch.gate_bias.unwrap_or(launch.gate_up));
    encoder.bind(3, launch.up_bias.unwrap_or(launch.gate_up));
    encoder.bind(4, launch.out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(op, launch.cols.div_ceil(256), launch.rows, 64)
}

/// Dispatch `swiglu_bias_to_f16` (`out` must be disjoint from `gate` and `up`).
pub fn encode_swiglu_bias_to_f16(
    encoder: &Encoder<'_>,
    launch: &SwigluBiasToF16Launch<'_>,
) -> Result<(), GpuError> {
    let op = SWIGLU_BIAS_TO_F16_KERNEL;
    let params = validate_swiglu_bias_common(
        op,
        launch.rows,
        launch.cols,
        launch.padded_rows,
        false,
        launch.gate_bias_dtype,
        launch.up_bias_dtype,
        launch.gate,
        launch.up,
        launch.gate_bias,
        launch.up_bias,
    )?;
    ensure_disjoint_buffers(launch.gate, "gate", launch.out, "out")?;
    ensure_disjoint_buffers(launch.up, "up", launch.out, "out")?;
    let out_bytes = checked_mul_bytes(
        op,
        "out",
        &[launch.padded_rows, launch.cols],
        size_of::<u16>(),
    )?;
    check_buf_range(op, "out", launch.out, 0, out_bytes, size_of::<u16>())?;

    encoder.bind(0, launch.gate);
    encoder.bind(1, launch.up);
    encoder.bind(2, launch.gate_bias.unwrap_or(launch.gate));
    encoder.bind(3, launch.up_bias.unwrap_or(launch.gate));
    encoder.bind(4, launch.out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(op, launch.cols.div_ceil(256), launch.padded_rows, 64)
}

/// Dispatch `swiglu_bias_to_f16` on stacked `[rows, 2 * cols]` `gate_up` (`out` must be disjoint).
pub fn encode_swiglu_bias_interleaved_to_f16(
    encoder: &Encoder<'_>,
    launch: &SwigluBiasInterleavedToF16Launch<'_>,
) -> Result<(), GpuError> {
    let op = SWIGLU_BIAS_TO_F16_KERNEL;
    let params = validate_swiglu_bias_common(
        op,
        launch.rows,
        launch.cols,
        launch.padded_rows,
        true,
        launch.gate_bias_dtype,
        launch.up_bias_dtype,
        launch.gate_up,
        launch.gate_up,
        launch.gate_bias,
        launch.up_bias,
    )?;
    ensure_disjoint_buffers(launch.gate_up, "gate_up", launch.out, "out")?;
    let out_bytes = checked_mul_bytes(
        op,
        "out",
        &[launch.padded_rows, launch.cols],
        size_of::<u16>(),
    )?;
    check_buf_range(op, "out", launch.out, 0, out_bytes, size_of::<u16>())?;

    encoder.bind(0, launch.gate_up);
    encoder.bind(1, launch.gate_up);
    encoder.bind(2, launch.gate_bias.unwrap_or(launch.gate_up));
    encoder.bind(3, launch.up_bias.unwrap_or(launch.gate_up));
    encoder.bind(4, launch.out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(op, launch.cols.div_ceil(256), launch.padded_rows, 64)
}

/// Launch descriptor for `bias_add_scale_residual_f32`.
pub struct BiasResidualLaunch<'a> {
    pub batch_size: usize,
    pub seq_len: usize,
    pub cols: usize,
    pub bias_dtype: ParamDtype,
    pub scale: f32,
    pub x: &'a Buffer,
    pub bias: Option<&'a Buffer>,
    pub residual: Option<&'a Buffer>,
    pub valid_lens: Option<&'a Buffer>,
    pub out: &'a Buffer,
}

/// Dispatch `bias_add_scale_residual_f32` (`out` may alias `x` or `residual`).
pub fn encode_bias_add_scale_residual_f32(
    encoder: &Encoder<'_>,
    launch: &BiasResidualLaunch<'_>,
) -> Result<(), GpuError> {
    let op = BIAS_ADD_SCALE_RESIDUAL_F32_KERNEL;
    require_nonzero(op, "batch_size", launch.batch_size)?;
    require_nonzero(op, "seq_len", launch.seq_len)?;
    require_nonzero(op, "cols", launch.cols)?;
    if !launch.scale.is_finite() {
        return Err(GpuError::Encode(format!(
            "{op} scale must be finite, got {}",
            launch.scale
        )));
    }
    let total_rows = launch
        .batch_size
        .checked_mul(launch.seq_len)
        .ok_or_else(|| GpuError::Encode(format!("{op} batch_size * seq_len overflow")))?;
    let io_bytes = checked_mul_bytes(op, "x/out", &[total_rows, launch.cols], size_of::<f32>())?;
    check_buf_range(op, "x", launch.x, 0, io_bytes, size_of::<f32>())?;
    check_buf_range(op, "out", launch.out, 0, io_bytes, size_of::<f32>())?;

    let mut flags = 0u32;
    if launch.bias_dtype == ParamDtype::F32 {
        flags |= BIAS_RES_FLAG_BIAS_F32;
    }
    if let Some(bias) = launch.bias {
        let bytes = checked_mul_bytes(op, "bias", &[launch.cols], launch.bias_dtype.elem_bytes())?;
        check_buf_range(op, "bias", bias, 0, bytes, launch.bias_dtype.elem_bytes())?;
        flags |= BIAS_RES_FLAG_HAS_BIAS;
    }
    if let Some(res) = launch.residual {
        check_buf_range(op, "residual", res, 0, io_bytes, size_of::<f32>())?;
        flags |= BIAS_RES_FLAG_HAS_RESIDUAL;
    }
    if let Some(valid) = launch.valid_lens {
        let bytes = checked_mul_bytes(op, "valid_lens", &[launch.batch_size], size_of::<u32>())?;
        check_buf_range(op, "valid_lens", valid, 0, bytes, size_of::<u32>())?;
        flags |= BIAS_RES_FLAG_HAS_VALID_LEN;
    }

    let params = BiasResidualParams {
        batch_size: checked_u32(op, "batch_size", launch.batch_size)?,
        seq_len: checked_u32(op, "seq_len", launch.seq_len)?,
        cols: checked_u32(op, "cols", launch.cols)?,
        flags,
        scale: launch.scale,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };

    encoder.bind(0, launch.x);
    encoder.bind(1, launch.bias.unwrap_or(launch.x));
    encoder.bind(2, launch.residual.unwrap_or(launch.x));
    encoder.bind(3, launch.valid_lens.unwrap_or(launch.x));
    encoder.bind(4, launch.out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(op, launch.cols.div_ceil(256), total_rows, 64)
}

// ---------------------------------------------------------------------------
// 3. Fused Conformer Conv (`conformer_glu_dwconv1d_silu_f32`)
// ---------------------------------------------------------------------------

/// Launch descriptor for `conformer_glu_dwconv1d_silu_f32`.
///
/// In padded mode (`cu_seqlens == None`): `seq_len` is the per-batch stride and
/// `max_seg_len` is ignored (uses `seq_len`). In ragged mode (`cu_seqlens.is_some()`):
/// `seq_len` is `total_rows` and `max_seg_len` bounds the grid Y dimension.
pub struct ConformerConvLaunch<'a> {
    pub batch_size: usize,
    pub seq_len: usize,
    pub max_seg_len: usize,
    pub channels: usize,
    pub kernel_size: usize,
    pub pw1_bias_dtype: ParamDtype,
    pub dw_weight_dtype: ParamDtype,
    pub dw_bias_dtype: ParamDtype,
    pub pw1_out: &'a Buffer,
    pub pw1_bias: Option<&'a Buffer>,
    pub dw_weight: &'a Buffer,
    pub dw_bias: Option<&'a Buffer>,
    pub valid_lens: Option<&'a Buffer>,
    pub cu_seqlens: Option<&'a Buffer>,
    pub out: &'a Buffer,
}

/// Dispatch `conformer_glu_dwconv1d_silu_f32`.
pub fn encode_conformer_glu_dwconv1d_silu_f32(
    encoder: &Encoder<'_>,
    launch: &ConformerConvLaunch<'_>,
) -> Result<(), GpuError> {
    let op = CONFORMER_GLU_DWCONV1D_SILU_F32_KERNEL;
    require_nonzero(op, "batch_size", launch.batch_size)?;
    require_nonzero(op, "seq_len", launch.seq_len)?;
    require_nonzero(op, "channels", launch.channels)?;
    if launch.kernel_size == 0
        || launch.kernel_size > CONFORMER_CONV_MAX_KERNEL
        || launch.kernel_size.is_multiple_of(2)
    {
        return Err(GpuError::Encode(format!(
            "{op} requires odd kernel_size in 1..={CONFORMER_CONV_MAX_KERNEL}, got {}",
            launch.kernel_size
        )));
    }
    ensure_disjoint_buffers(launch.pw1_out, "pw1_out", launch.out, "out")?;

    let ragged = launch.cu_seqlens.is_some();
    let (total_rows, grid_seg_len) = if ragged {
        require_nonzero(op, "max_seg_len", launch.max_seg_len)?;
        (launch.seq_len, launch.max_seg_len)
    } else {
        let rows = launch
            .batch_size
            .checked_mul(launch.seq_len)
            .ok_or_else(|| GpuError::Encode(format!("{op} batch_size * seq_len overflow")))?;
        (rows, launch.seq_len)
    };
    let pw_cols = launch
        .channels
        .checked_mul(2)
        .ok_or_else(|| GpuError::Encode(format!("{op} channels * 2 overflow")))?;
    let pw1_bytes = checked_mul_bytes(op, "pw1_out", &[total_rows, pw_cols], size_of::<f32>())?;
    let out_bytes = checked_mul_bytes(op, "out", &[total_rows, launch.channels], size_of::<f32>())?;
    let dw_w_bytes = checked_mul_bytes(
        op,
        "dw_weight",
        &[launch.channels, launch.kernel_size],
        launch.dw_weight_dtype.elem_bytes(),
    )?;
    check_buf_range(
        op,
        "pw1_out",
        launch.pw1_out,
        0,
        pw1_bytes,
        size_of::<f32>(),
    )?;
    check_buf_range(
        op,
        "dw_weight",
        launch.dw_weight,
        0,
        dw_w_bytes,
        launch.dw_weight_dtype.elem_bytes(),
    )?;
    check_buf_range(op, "out", launch.out, 0, out_bytes, size_of::<f32>())?;

    let mut flags = 0u32;
    if launch.pw1_bias_dtype == ParamDtype::F32 {
        flags |= CONFORMER_CONV_FLAG_PW_BIAS_F32;
    }
    if launch.dw_weight_dtype == ParamDtype::F32 {
        flags |= CONFORMER_CONV_FLAG_DW_W_F32;
    }
    if launch.dw_bias_dtype == ParamDtype::F32 {
        flags |= CONFORMER_CONV_FLAG_DW_B_F32;
    }
    if let Some(pb) = launch.pw1_bias {
        let bytes = checked_mul_bytes(
            op,
            "pw1_bias",
            &[pw_cols],
            launch.pw1_bias_dtype.elem_bytes(),
        )?;
        check_buf_range(
            op,
            "pw1_bias",
            pb,
            0,
            bytes,
            launch.pw1_bias_dtype.elem_bytes(),
        )?;
        flags |= CONFORMER_CONV_FLAG_HAS_PW_BIAS;
    }
    if let Some(db) = launch.dw_bias {
        let bytes = checked_mul_bytes(
            op,
            "dw_bias",
            &[launch.channels],
            launch.dw_bias_dtype.elem_bytes(),
        )?;
        check_buf_range(
            op,
            "dw_bias",
            db,
            0,
            bytes,
            launch.dw_bias_dtype.elem_bytes(),
        )?;
        flags |= CONFORMER_CONV_FLAG_HAS_DW_BIAS;
    }
    if let Some(valid) = launch.valid_lens {
        let bytes = checked_mul_bytes(op, "valid_lens", &[launch.batch_size], size_of::<u32>())?;
        check_buf_range(op, "valid_lens", valid, 0, bytes, size_of::<u32>())?;
        flags |= CONFORMER_CONV_FLAG_HAS_VALID;
    }
    if let Some(cu) = launch.cu_seqlens {
        let seg_count = launch
            .batch_size
            .checked_add(1)
            .ok_or_else(|| GpuError::Encode(format!("{op} batch_size + 1 overflow")))?;
        let bytes = checked_mul_bytes(op, "cu_seqlens", &[seg_count], size_of::<u32>())?;
        check_buf_range(op, "cu_seqlens", cu, 0, bytes, size_of::<u32>())?;
        flags |= CONFORMER_CONV_FLAG_RAGGED;
    }

    let params = ConformerConvParams {
        batch_size: checked_u32(op, "batch_size", launch.batch_size)?,
        seq_len: checked_u32(op, "seq_len", launch.seq_len)?,
        channels: checked_u32(op, "channels", launch.channels)?,
        kernel_size: checked_u32(op, "kernel_size", launch.kernel_size)?,
        flags,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };

    encoder.bind(0, launch.pw1_out);
    encoder.bind(1, launch.pw1_bias.unwrap_or(launch.pw1_out));
    encoder.bind(2, launch.dw_weight);
    encoder.bind(3, launch.dw_bias.unwrap_or(launch.pw1_out));
    encoder.bind(4, launch.valid_lens.unwrap_or(launch.pw1_out));
    encoder.bind(5, launch.cu_seqlens.unwrap_or(launch.pw1_out));
    encoder.bind(6, launch.out);
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        op,
        launch.channels.div_ceil(32),
        grid_seg_len.div_ceil(32),
        launch.batch_size,
        256,
    )
}

// ---------------------------------------------------------------------------
// 4. Per-head QK-RMSNorm + optional NeoX RoPE (`nn_conformer.metal`)
// ---------------------------------------------------------------------------

/// Launch descriptor for `qk_rmsnorm_rope_f32` and `qk_rmsnorm_rope_bf16`.
///
/// In padded mode (`cu_seqlens == None`), `seq_len` is the per-batch sequence
/// stride (`total_rows = batch_size * seq_len`). In ragged mode, `seq_len` is
/// `total_rows`. Set `rotary_dim = 0` to apply per-head QK-RMSNorm only.
pub struct QkRmsNormRopeLaunch<'a> {
    pub batch_size: usize,
    pub seq_len: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub pos_offset: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub input_dtype: ParamDtype,
    pub weight_dtype: ParamDtype,
    pub x: &'a Buffer,
    pub weight: &'a Buffer,
    pub valid_lens: Option<&'a Buffer>,
    pub cu_seqlens: Option<&'a Buffer>,
    pub pos_offsets: Option<&'a Buffer>,
    pub out: &'a Buffer,
}

fn encode_qk_rmsnorm_rope_common(
    encoder: &Encoder<'_>,
    op: &'static str,
    out_dtype: ParamDtype,
    launch: &QkRmsNormRopeLaunch<'_>,
) -> Result<(), GpuError> {
    require_nonzero(op, "batch_size", launch.batch_size)?;
    require_nonzero(op, "seq_len", launch.seq_len)?;
    require_nonzero(op, "num_heads", launch.num_heads)?;
    require_nonzero(op, "head_dim", launch.head_dim)?;
    if launch.head_dim > MAX_QK_HEAD_DIM {
        return Err(GpuError::Encode(format!(
            "{op} head_dim ({}) exceeds max {MAX_QK_HEAD_DIM}",
            launch.head_dim
        )));
    }
    if launch.rotary_dim > launch.head_dim || !launch.rotary_dim.is_multiple_of(2) {
        return Err(GpuError::Encode(format!(
            "{op} requires even rotary_dim <= head_dim, got rotary_dim={} head_dim={}",
            launch.rotary_dim, launch.head_dim
        )));
    }
    if !launch.eps.is_finite() || launch.eps <= 0.0 {
        return Err(GpuError::Encode(format!(
            "{op} eps must be finite and positive, got {}",
            launch.eps
        )));
    }
    if launch.rotary_dim > 0 && (!launch.rope_theta.is_finite() || launch.rope_theta <= 0.0) {
        return Err(GpuError::Encode(format!(
            "{op} rope_theta must be finite and positive when rotary_dim > 0, got {}",
            launch.rope_theta
        )));
    }
    if launch.input_dtype != out_dtype {
        ensure_disjoint_buffers(launch.x, "x", launch.out, "out")?;
    }

    let ragged = launch.cu_seqlens.is_some();
    let total_rows = if ragged {
        launch.seq_len
    } else {
        launch
            .batch_size
            .checked_mul(launch.seq_len)
            .ok_or_else(|| GpuError::Encode(format!("{op} batch_size * seq_len overflow")))?
    };

    let x_bytes = checked_mul_bytes(
        op,
        "x",
        &[total_rows, launch.num_heads, launch.head_dim],
        launch.input_dtype.elem_bytes(),
    )?;
    let out_bytes = checked_mul_bytes(
        op,
        "out",
        &[total_rows, launch.num_heads, launch.head_dim],
        out_dtype.elem_bytes(),
    )?;
    let w_bytes = checked_mul_bytes(
        op,
        "weight",
        &[launch.head_dim],
        launch.weight_dtype.elem_bytes(),
    )?;
    check_buf_range(
        op,
        "x",
        launch.x,
        0,
        x_bytes,
        launch.input_dtype.elem_bytes(),
    )?;
    check_buf_range(
        op,
        "weight",
        launch.weight,
        0,
        w_bytes,
        launch.weight_dtype.elem_bytes(),
    )?;
    check_buf_range(op, "out", launch.out, 0, out_bytes, out_dtype.elem_bytes())?;

    let mut flags = 0u32;
    if launch.input_dtype == ParamDtype::Bf16 {
        flags |= QK_NORM_FLAG_INPUT_BF16;
    }
    if launch.weight_dtype == ParamDtype::F32 {
        flags |= QK_NORM_FLAG_WEIGHT_F32;
    }
    if let Some(valid) = launch.valid_lens {
        let bytes = checked_mul_bytes(op, "valid_lens", &[launch.batch_size], size_of::<u32>())?;
        check_buf_range(op, "valid_lens", valid, 0, bytes, size_of::<u32>())?;
        flags |= QK_NORM_FLAG_HAS_VALID_LEN;
    }
    if let Some(cu) = launch.cu_seqlens {
        let seg_count = launch
            .batch_size
            .checked_add(1)
            .ok_or_else(|| GpuError::Encode(format!("{op} batch_size + 1 overflow")))?;
        let bytes = checked_mul_bytes(op, "cu_seqlens", &[seg_count], size_of::<u32>())?;
        check_buf_range(op, "cu_seqlens", cu, 0, bytes, size_of::<u32>())?;
        flags |= QK_NORM_FLAG_RAGGED;
    }
    if let Some(pos) = launch.pos_offsets {
        let bytes = checked_mul_bytes(op, "pos_offsets", &[launch.batch_size], size_of::<u32>())?;
        check_buf_range(op, "pos_offsets", pos, 0, bytes, size_of::<u32>())?;
        flags |= QK_NORM_FLAG_POS_OFFSETS;
    }

    let params = QkRmsNormRopeParams {
        batch_size: checked_u32(op, "batch_size", launch.batch_size)?,
        seq_len: checked_u32(op, "seq_len", launch.seq_len)?,
        num_heads: checked_u32(op, "num_heads", launch.num_heads)?,
        head_dim: checked_u32(op, "head_dim", launch.head_dim)?,
        rotary_dim: checked_u32(op, "rotary_dim", launch.rotary_dim)?,
        pos_offset: checked_u32(op, "pos_offset", launch.pos_offset)?,
        eps: launch.eps,
        rope_theta: launch.rope_theta,
        flags,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };

    let total_items = total_rows
        .checked_mul(launch.num_heads)
        .ok_or_else(|| GpuError::Encode(format!("{op} total_rows * num_heads overflow")))?;

    encoder.bind(0, launch.x);
    encoder.bind(1, launch.weight);
    encoder.bind(2, launch.valid_lens.unwrap_or(launch.x));
    encoder.bind(3, launch.cu_seqlens.unwrap_or(launch.x));
    encoder.bind(4, launch.pos_offsets.unwrap_or(launch.x));
    encoder.bind(5, launch.out);
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups(op, total_items.div_ceil(4), 1, 128)
}

/// Dispatch `qk_rmsnorm_rope_f32` (outputs FP32).
pub fn encode_qk_rmsnorm_rope_f32(
    encoder: &Encoder<'_>,
    launch: &QkRmsNormRopeLaunch<'_>,
) -> Result<(), GpuError> {
    encode_qk_rmsnorm_rope_common(encoder, QK_RMSNORM_ROPE_F32_KERNEL, ParamDtype::F32, launch)
}

/// Dispatch `qk_rmsnorm_rope_bf16` (outputs BF16).
pub fn encode_qk_rmsnorm_rope_bf16(
    encoder: &Encoder<'_>,
    launch: &QkRmsNormRopeLaunch<'_>,
) -> Result<(), GpuError> {
    encode_qk_rmsnorm_rope_common(
        encoder,
        QK_RMSNORM_ROPE_BF16_KERNEL,
        ParamDtype::Bf16,
        launch,
    )
}

// ---------------------------------------------------------------------------
// 5. Mask-aware / ragged bidirectional attention (`nn_bidir_attn*.metal`)
// ---------------------------------------------------------------------------

/// Launch descriptor for `encode_bidir_attn_f32` and `encode_bidir_attn_bf16`.
///
/// In padded mode (`cu_seqlens == None`), `seq_len` is the per-batch sequence
/// stride and `max_seq_len` must equal `seq_len`. In ragged mode
/// (`cu_seqlens.is_some()`), `seq_len` is `total_rows` and `max_seq_len` is
/// the maximum segment capacity across `b in 0..batch_size`.
pub struct BidirAttnLaunch<'a> {
    pub batch_size: usize,
    pub seq_len: usize,
    pub max_seq_len: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
    pub schedule: BidirAttnSchedule,
    pub q: &'a Buffer,
    pub k: &'a Buffer,
    pub v: &'a Buffer,
    pub valid_lens: Option<&'a Buffer>,
    pub cu_seqlens: Option<&'a Buffer>,
    pub out: &'a Buffer,
    pub q_offset_bytes: usize,
    pub k_offset_bytes: usize,
    pub v_offset_bytes: usize,
    pub out_offset_bytes: usize,
}

fn select_bidir_attn_kernel(
    encoder: &Encoder<'_>,
    dtype: ParamDtype,
    head_dim: usize,
    max_seq_len: usize,
    schedule: BidirAttnSchedule,
) -> Result<(&'static str, usize, usize), GpuError> {
    let resolved = match schedule {
        BidirAttnSchedule::Auto => {
            if encoder.supports_bidir_attn_tensor() && matches!(head_dim, 96 | 128 | 160) {
                BidirAttnSchedule::TensorOps
            } else if max_seq_len >= 32 && matches!(head_dim, 96 | 128 | 160) {
                BidirAttnSchedule::HalfMma
            } else {
                BidirAttnSchedule::ExactOnline
            }
        }
        other => other,
    };

    match (resolved, dtype, head_dim) {
        (BidirAttnSchedule::TensorOps, ParamDtype::Bf16, 96) => {
            if !encoder.supports_bidir_attn_tensor() {
                return Err(GpuError::MissingKernel(
                    BIDIR_ATTN_TENSOR_D96_BF16_KERNEL.to_owned(),
                ));
            }
            Ok((
                BIDIR_ATTN_TENSOR_D96_BF16_KERNEL,
                max_seq_len.div_ceil(BIDIR_TILE_Q),
                128,
            ))
        }
        (BidirAttnSchedule::TensorOps, ParamDtype::Bf16, 128) => {
            if !encoder.supports_bidir_attn_tensor() {
                return Err(GpuError::MissingKernel(
                    BIDIR_ATTN_TENSOR_D128_BF16_KERNEL.to_owned(),
                ));
            }
            Ok((
                BIDIR_ATTN_TENSOR_D128_BF16_KERNEL,
                max_seq_len.div_ceil(BIDIR_TILE_Q),
                128,
            ))
        }
        (BidirAttnSchedule::TensorOps, ParamDtype::Bf16, 160) => {
            if !encoder.supports_bidir_attn_tensor() {
                return Err(GpuError::MissingKernel(
                    BIDIR_ATTN_TENSOR_D160_BF16_KERNEL.to_owned(),
                ));
            }
            Ok((
                BIDIR_ATTN_TENSOR_D160_BF16_KERNEL,
                max_seq_len.div_ceil(BIDIR_TILE_Q),
                128,
            ))
        }
        (BidirAttnSchedule::TensorOps, ParamDtype::F32, 96) => {
            if !encoder.supports_bidir_attn_tensor() {
                return Err(GpuError::MissingKernel(
                    BIDIR_ATTN_TENSOR_D96_F32_KERNEL.to_owned(),
                ));
            }
            Ok((
                BIDIR_ATTN_TENSOR_D96_F32_KERNEL,
                max_seq_len.div_ceil(BIDIR_TILE_Q),
                128,
            ))
        }
        (BidirAttnSchedule::TensorOps, ParamDtype::F32, 128) => {
            if !encoder.supports_bidir_attn_tensor() {
                return Err(GpuError::MissingKernel(
                    BIDIR_ATTN_TENSOR_D128_F32_KERNEL.to_owned(),
                ));
            }
            Ok((
                BIDIR_ATTN_TENSOR_D128_F32_KERNEL,
                max_seq_len.div_ceil(BIDIR_TILE_Q),
                128,
            ))
        }
        (BidirAttnSchedule::TensorOps, ParamDtype::F32, 160) => {
            if !encoder.supports_bidir_attn_tensor() {
                return Err(GpuError::MissingKernel(
                    BIDIR_ATTN_TENSOR_D160_F32_KERNEL.to_owned(),
                ));
            }
            Ok((
                BIDIR_ATTN_TENSOR_D160_F32_KERNEL,
                max_seq_len.div_ceil(BIDIR_TILE_Q),
                128,
            ))
        }
        (BidirAttnSchedule::HalfMma, ParamDtype::F32, 96) => Ok((
            BIDIR_ATTN_MMA_D96_F32_KERNEL,
            max_seq_len.div_ceil(BIDIR_TILE_Q),
            128,
        )),
        (BidirAttnSchedule::HalfMma, ParamDtype::F32, 128) => Ok((
            BIDIR_ATTN_MMA_D128_F32_KERNEL,
            max_seq_len.div_ceil(BIDIR_TILE_Q),
            128,
        )),
        (BidirAttnSchedule::HalfMma, ParamDtype::F32, 160) => Ok((
            BIDIR_ATTN_MMA_D160_F32_KERNEL,
            max_seq_len.div_ceil(BIDIR_TILE_Q),
            128,
        )),
        (BidirAttnSchedule::HalfMma, ParamDtype::Bf16, 96) => Ok((
            BIDIR_ATTN_MMA_D96_BF16_KERNEL,
            max_seq_len.div_ceil(BIDIR_TILE_Q),
            128,
        )),
        (BidirAttnSchedule::HalfMma, ParamDtype::Bf16, 128) => Ok((
            BIDIR_ATTN_MMA_D128_BF16_KERNEL,
            max_seq_len.div_ceil(BIDIR_TILE_Q),
            128,
        )),
        (BidirAttnSchedule::HalfMma, ParamDtype::Bf16, 160) => Ok((
            BIDIR_ATTN_MMA_D160_BF16_KERNEL,
            max_seq_len.div_ceil(BIDIR_TILE_Q),
            128,
        )),
        (BidirAttnSchedule::ExactOnline, ParamDtype::F32, _) => {
            Ok((BIDIR_ATTN_F32_KERNEL, max_seq_len, 256))
        }
        (BidirAttnSchedule::ExactOnline, ParamDtype::Bf16, _) => {
            Ok((BIDIR_ATTN_BF16_KERNEL, max_seq_len, 256))
        }
        (other, _, d) => Err(GpuError::Encode(format!(
            "bidir_attn schedule {other:?} requires head_dim in {{96, 128, 160}}, got {d}"
        ))),
    }
}

fn encode_bidir_attn_common(
    encoder: &Encoder<'_>,
    dtype: ParamDtype,
    launch: &BidirAttnLaunch<'_>,
) -> Result<(), GpuError> {
    let op = "bidir_attn";
    require_nonzero(op, "batch_size", launch.batch_size)?;
    require_nonzero(op, "seq_len", launch.seq_len)?;
    require_nonzero(op, "max_seq_len", launch.max_seq_len)?;
    require_nonzero(op, "num_q_heads", launch.num_q_heads)?;
    require_nonzero(op, "num_kv_heads", launch.num_kv_heads)?;
    require_nonzero(op, "head_dim", launch.head_dim)?;
    if launch.head_dim > MAX_BIDIR_FAST_HEAD_DIM {
        return Err(GpuError::Encode(format!(
            "{op} head_dim ({}) exceeds max {MAX_BIDIR_FAST_HEAD_DIM}",
            launch.head_dim
        )));
    }
    if !launch.num_q_heads.is_multiple_of(launch.num_kv_heads) {
        return Err(GpuError::Encode(format!(
            "{op} num_q_heads ({}) must be a multiple of num_kv_heads ({})",
            launch.num_q_heads, launch.num_kv_heads
        )));
    }
    if !launch.scale.is_finite() {
        return Err(GpuError::Encode(format!(
            "{op} scale must be finite, got {}",
            launch.scale
        )));
    }

    let (kernel, groups_y, threads) = select_bidir_attn_kernel(
        encoder,
        dtype,
        launch.head_dim,
        launch.max_seq_len,
        launch.schedule,
    )?;

    let ragged = launch.cu_seqlens.is_some();
    if !ragged && launch.max_seq_len != launch.seq_len {
        return Err(GpuError::Encode(format!(
            "{op} padded mode requires max_seq_len ({}) == seq_len ({})",
            launch.max_seq_len, launch.seq_len
        )));
    }
    let is_tensor = BIDIR_ATTN_TENSOR_KERNELS.contains(&kernel);
    let align_bytes = if is_tensor {
        size_of::<[u16; 8]>()
    } else {
        dtype.elem_bytes()
    };

    let total_rows = if ragged {
        launch.seq_len
    } else {
        launch
            .batch_size
            .checked_mul(launch.seq_len)
            .ok_or_else(|| GpuError::Encode(format!("{op} batch_size * seq_len overflow")))?
    };

    let q_bytes = checked_mul_bytes(
        op,
        "q/out",
        &[total_rows, launch.num_q_heads, launch.head_dim],
        dtype.elem_bytes(),
    )?;
    let kv_bytes = checked_mul_bytes(
        op,
        "k/v",
        &[total_rows, launch.num_kv_heads, launch.head_dim],
        dtype.elem_bytes(),
    )?;
    check_buf_range(
        op,
        "q",
        launch.q,
        launch.q_offset_bytes,
        q_bytes,
        align_bytes,
    )?;
    check_buf_range(
        op,
        "k",
        launch.k,
        launch.k_offset_bytes,
        kv_bytes,
        align_bytes,
    )?;
    check_buf_range(
        op,
        "v",
        launch.v,
        launch.v_offset_bytes,
        kv_bytes,
        align_bytes,
    )?;
    check_buf_range(
        op,
        "out",
        launch.out,
        launch.out_offset_bytes,
        q_bytes,
        align_bytes,
    )?;
    let out_range = BufRange {
        buf: launch.out,
        offset: launch.out_offset_bytes,
        len: q_bytes,
        label: "out",
    };
    ensure_disjoint_ranges(
        BufRange {
            buf: launch.q,
            offset: launch.q_offset_bytes,
            len: q_bytes,
            label: "q",
        },
        out_range,
    )?;
    ensure_disjoint_ranges(
        BufRange {
            buf: launch.k,
            offset: launch.k_offset_bytes,
            len: kv_bytes,
            label: "k",
        },
        out_range,
    )?;
    ensure_disjoint_ranges(
        BufRange {
            buf: launch.v,
            offset: launch.v_offset_bytes,
            len: kv_bytes,
            label: "v",
        },
        out_range,
    )?;

    let mut flags = 0u32;
    if let Some(valid) = launch.valid_lens {
        let bytes = checked_mul_bytes(op, "valid_lens", &[launch.batch_size], size_of::<u32>())?;
        check_buf_range(op, "valid_lens", valid, 0, bytes, size_of::<u32>())?;
        flags |= BIDIR_ATTN_FLAG_HAS_VALID_LEN;
    }
    if let Some(cu) = launch.cu_seqlens {
        let seg_count = launch
            .batch_size
            .checked_add(1)
            .ok_or_else(|| GpuError::Encode(format!("{op} batch_size + 1 overflow")))?;
        let bytes = checked_mul_bytes(op, "cu_seqlens", &[seg_count], size_of::<u32>())?;
        check_buf_range(op, "cu_seqlens", cu, 0, bytes, size_of::<u32>())?;
        flags |= BIDIR_ATTN_FLAG_RAGGED;
    }

    let params = BidirAttnParams {
        batch_size: checked_u32(op, "batch_size", launch.batch_size)?,
        seq_len: checked_u32(op, "seq_len", launch.seq_len)?,
        num_q_heads: checked_u32(op, "num_q_heads", launch.num_q_heads)?,
        num_kv_heads: checked_u32(op, "num_kv_heads", launch.num_kv_heads)?,
        head_dim: checked_u32(op, "head_dim", launch.head_dim)?,
        scale: launch.scale,
        flags,
        max_seq_len: checked_u32(op, "max_seq_len", launch.max_seq_len)?,
    };

    encoder.bind_at(0, launch.q, launch.q_offset_bytes);
    encoder.bind_at(1, launch.k, launch.k_offset_bytes);
    encoder.bind_at(2, launch.v, launch.v_offset_bytes);
    encoder.bind(3, launch.valid_lens.unwrap_or(launch.q));
    encoder.bind(4, launch.cu_seqlens.unwrap_or(launch.q));
    encoder.bind_at(5, launch.out, launch.out_offset_bytes);
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        kernel,
        launch.num_q_heads,
        groups_y,
        launch.batch_size,
        threads,
    )
}

/// Dispatch mask-aware / ragged bidirectional attention on FP32 tensors.
pub fn encode_bidir_attn_f32(
    encoder: &Encoder<'_>,
    launch: &BidirAttnLaunch<'_>,
) -> Result<(), GpuError> {
    encode_bidir_attn_common(encoder, ParamDtype::F32, launch)
}

/// Dispatch mask-aware / ragged bidirectional attention on BF16 tensors.
pub fn encode_bidir_attn_bf16(
    encoder: &Encoder<'_>,
    launch: &BidirAttnLaunch<'_>,
) -> Result<(), GpuError> {
    encode_bidir_attn_common(encoder, ParamDtype::Bf16, launch)
}

// ---------------------------------------------------------------------------
// 6. Dense dilated Conv1d & masked GroupNorm (`nn_conformer.metal`)
// ---------------------------------------------------------------------------

/// Launch descriptor for `conv1d_dilated_dense_f32` (`[B, T, C_in] -> [B, T, C_out]`).
pub struct DilatedDenseConv1dLaunch<'a> {
    pub batch_size: usize,
    pub seq_len: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub kernel_size: usize,
    pub dilation: usize,
    pub padding: usize,
    pub activation: ConvActivation,
    pub weight_dtype: ParamDtype,
    pub bias_dtype: ParamDtype,
    pub x: &'a Buffer,
    pub weight: &'a Buffer,
    pub bias: Option<&'a Buffer>,
    pub residual: Option<&'a Buffer>,
    pub valid_lens: Option<&'a Buffer>,
    pub out: &'a Buffer,
}

/// Dispatch `conv1d_dilated_dense_f32` (`out` must be disjoint from `x`, may alias `residual`).
pub fn encode_conv1d_dilated_dense_f32(
    encoder: &Encoder<'_>,
    launch: &DilatedDenseConv1dLaunch<'_>,
) -> Result<(), GpuError> {
    let op = CONV1D_DILATED_DENSE_F32_KERNEL;
    for (name, val) in [
        ("batch_size", launch.batch_size),
        ("seq_len", launch.seq_len),
        ("in_channels", launch.in_channels),
        ("out_channels", launch.out_channels),
        ("kernel_size", launch.kernel_size),
        ("dilation", launch.dilation),
    ] {
        require_nonzero(op, name, val)?;
    }
    ensure_disjoint_buffers(launch.x, "x", launch.out, "out")?;

    let x_bytes = checked_mul_bytes(
        op,
        "x",
        &[launch.batch_size, launch.seq_len, launch.in_channels],
        size_of::<f32>(),
    )?;
    let out_bytes = checked_mul_bytes(
        op,
        "out",
        &[launch.batch_size, launch.seq_len, launch.out_channels],
        size_of::<f32>(),
    )?;
    let w_bytes = checked_mul_bytes(
        op,
        "weight",
        &[launch.out_channels, launch.in_channels, launch.kernel_size],
        launch.weight_dtype.elem_bytes(),
    )?;
    check_buf_range(op, "x", launch.x, 0, x_bytes, size_of::<f32>())?;
    check_buf_range(
        op,
        "weight",
        launch.weight,
        0,
        w_bytes,
        launch.weight_dtype.elem_bytes(),
    )?;
    check_buf_range(op, "out", launch.out, 0, out_bytes, size_of::<f32>())?;

    let mut flags = 0u32;
    if launch.weight_dtype == ParamDtype::F32 {
        flags |= DILATED_CONV1D_FLAG_WEIGHT_F32;
    }
    if launch.bias_dtype == ParamDtype::F32 {
        flags |= DILATED_CONV1D_FLAG_BIAS_F32;
    }
    if let Some(bias) = launch.bias {
        let bytes = checked_mul_bytes(
            op,
            "bias",
            &[launch.out_channels],
            launch.bias_dtype.elem_bytes(),
        )?;
        check_buf_range(op, "bias", bias, 0, bytes, launch.bias_dtype.elem_bytes())?;
        flags |= DILATED_CONV1D_FLAG_HAS_BIAS;
    }
    if let Some(res) = launch.residual {
        check_buf_range(op, "residual", res, 0, out_bytes, size_of::<f32>())?;
        flags |= DILATED_CONV1D_FLAG_HAS_RESIDUAL;
    }
    if let Some(valid) = launch.valid_lens {
        let bytes = checked_mul_bytes(op, "valid_lens", &[launch.batch_size], size_of::<u32>())?;
        check_buf_range(op, "valid_lens", valid, 0, bytes, size_of::<u32>())?;
        flags |= DILATED_CONV1D_FLAG_HAS_VALID_LEN;
    }

    let params = DilatedDenseConv1dParams {
        batch_size: checked_u32(op, "batch_size", launch.batch_size)?,
        seq_len: checked_u32(op, "seq_len", launch.seq_len)?,
        in_channels: checked_u32(op, "in_channels", launch.in_channels)?,
        out_channels: checked_u32(op, "out_channels", launch.out_channels)?,
        kernel_size: checked_u32(op, "kernel_size", launch.kernel_size)?,
        dilation: checked_u32(op, "dilation", launch.dilation)?,
        padding: checked_u32(op, "padding", launch.padding)?,
        activation: launch.activation.code(),
        flags,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };

    encoder.bind(0, launch.x);
    encoder.bind(1, launch.weight);
    encoder.bind(2, launch.bias.unwrap_or(launch.x));
    encoder.bind(3, launch.residual.unwrap_or(launch.x));
    encoder.bind(4, launch.valid_lens.unwrap_or(launch.x));
    encoder.bind(5, launch.out);
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        op,
        launch.out_channels.div_ceil(DILATED_CONV1D_BN_CO),
        launch.seq_len.div_ceil(DILATED_CONV1D_BM_T),
        launch.batch_size,
        128,
    )
}

/// Launch descriptor for `masked_group_norm_f32` (`[B, T, C]`).
///
/// When `scratch` is `Some` (at least [`masked_group_norm_scratch_bytes`] bytes),
/// dispatches the multi-TG 3-stage parallel two-pass path (`sum` -> `var` -> `scale`)
/// that saturates all GPU cores even when `num_groups == 1, batch_size == 1`.
pub struct MaskedGroupNormLaunch<'a> {
    pub batch_size: usize,
    pub seq_len: usize,
    pub channels: usize,
    pub num_groups: usize,
    pub eps: f32,
    pub weight_dtype: ParamDtype,
    pub bias_dtype: ParamDtype,
    pub x: &'a Buffer,
    pub weight: Option<&'a Buffer>,
    pub bias: Option<&'a Buffer>,
    pub valid_lens: Option<&'a Buffer>,
    pub scratch: Option<&'a Buffer>,
    pub out: &'a Buffer,
}

/// Minimum scratch buffer byte size required by multi-TG parallel
/// [`encode_masked_group_norm_f32`].
pub fn masked_group_norm_scratch_bytes(
    batch_size: usize,
    seq_len: usize,
    num_groups: usize,
) -> Result<usize, GpuError> {
    let t_blocks = seq_len.div_ceil(MASKED_GROUP_NORM_T_BLOCK).max(1);
    checked_mul_bytes(
        MASKED_GROUP_NORM_SUM_F32_KERNEL,
        "scratch",
        &[2, batch_size, num_groups, t_blocks],
        size_of::<f32>(),
    )
}

/// Dispatch `masked_group_norm_f32` (`out` may alias `x`).
pub fn encode_masked_group_norm_f32(
    encoder: &Encoder<'_>,
    launch: &MaskedGroupNormLaunch<'_>,
) -> Result<(), GpuError> {
    let op = MASKED_GROUP_NORM_F32_KERNEL;
    for (name, val) in [
        ("batch_size", launch.batch_size),
        ("seq_len", launch.seq_len),
        ("channels", launch.channels),
        ("num_groups", launch.num_groups),
    ] {
        require_nonzero(op, name, val)?;
    }
    if !launch.channels.is_multiple_of(launch.num_groups) {
        return Err(GpuError::Encode(format!(
            "{op} channels ({}) must be divisible by num_groups ({})",
            launch.channels, launch.num_groups
        )));
    }
    if !launch.eps.is_finite() || launch.eps <= 0.0 {
        return Err(GpuError::Encode(format!(
            "{op} eps must be finite and positive, got {}",
            launch.eps
        )));
    }
    if launch.weight.is_some() != launch.bias.is_some() {
        return Err(GpuError::Encode(format!(
            "{op} requires both weight and bias when affine is enabled"
        )));
    }

    let io_bytes = checked_mul_bytes(
        op,
        "x/out",
        &[launch.batch_size, launch.seq_len, launch.channels],
        size_of::<f32>(),
    )?;
    check_buf_range(op, "x", launch.x, 0, io_bytes, size_of::<f32>())?;
    check_buf_range(op, "out", launch.out, 0, io_bytes, size_of::<f32>())?;

    let mut flags = 0u32;
    if launch.weight_dtype == ParamDtype::F32 {
        flags |= MASKED_GN_FLAG_WEIGHT_F32;
    }
    if launch.bias_dtype == ParamDtype::F32 {
        flags |= MASKED_GN_FLAG_BIAS_F32;
    }
    if let (Some(w), Some(b)) = (launch.weight, launch.bias) {
        let w_bytes = checked_mul_bytes(
            op,
            "weight",
            &[launch.channels],
            launch.weight_dtype.elem_bytes(),
        )?;
        let b_bytes = checked_mul_bytes(
            op,
            "bias",
            &[launch.channels],
            launch.bias_dtype.elem_bytes(),
        )?;
        check_buf_range(
            op,
            "weight",
            w,
            0,
            w_bytes,
            launch.weight_dtype.elem_bytes(),
        )?;
        check_buf_range(op, "bias", b, 0, b_bytes, launch.bias_dtype.elem_bytes())?;
        flags |= MASKED_GN_FLAG_HAS_AFFINE;
    }
    if let Some(valid) = launch.valid_lens {
        let bytes = checked_mul_bytes(op, "valid_lens", &[launch.batch_size], size_of::<u32>())?;
        check_buf_range(op, "valid_lens", valid, 0, bytes, size_of::<u32>())?;
        flags |= MASKED_GN_FLAG_HAS_VALID_LEN;
    }

    let t_blocks = launch.seq_len.div_ceil(MASKED_GROUP_NORM_T_BLOCK).max(1);
    let params = MaskedGroupNormParams {
        batch_size: checked_u32(op, "batch_size", launch.batch_size)?,
        seq_len: checked_u32(op, "seq_len", launch.seq_len)?,
        channels: checked_u32(op, "channels", launch.channels)?,
        num_groups: checked_u32(op, "num_groups", launch.num_groups)?,
        eps: launch.eps,
        flags,
        t_blocks: checked_u32(op, "t_blocks", t_blocks)?,
        pad1: 0,
    };

    if let Some(scratch) = launch.scratch {
        let scratch_bytes =
            masked_group_norm_scratch_bytes(launch.batch_size, launch.seq_len, launch.num_groups)?;
        check_buf_range(op, "scratch", scratch, 0, scratch_bytes, size_of::<f32>())?;
        ensure_disjoint_buffers(scratch, "scratch", launch.x, "x")?;
        ensure_disjoint_buffers(scratch, "scratch", launch.out, "out")?;
        let valid_buf = launch.valid_lens.unwrap_or(launch.x);

        encoder.bind(0, launch.x);
        encoder.bind(1, valid_buf);
        encoder.bind(2, scratch);
        encoder.set_bytes(3, params.as_bytes());
        encoder.dispatch_threadgroups_3d(
            MASKED_GROUP_NORM_SUM_F32_KERNEL,
            t_blocks,
            launch.num_groups,
            launch.batch_size,
            256,
        )?;

        encoder.bind(0, launch.x);
        encoder.bind(1, valid_buf);
        encoder.bind(2, scratch);
        encoder.set_bytes(3, params.as_bytes());
        encoder.dispatch_threadgroups_3d(
            MASKED_GROUP_NORM_VAR_F32_KERNEL,
            t_blocks,
            launch.num_groups,
            launch.batch_size,
            256,
        )?;

        encoder.bind(0, launch.x);
        encoder.bind(1, launch.weight.unwrap_or(launch.x));
        encoder.bind(2, launch.bias.unwrap_or(launch.x));
        encoder.bind(3, valid_buf);
        encoder.bind(4, scratch);
        encoder.bind(5, launch.out);
        encoder.set_bytes(6, params.as_bytes());
        return encoder.dispatch_threadgroups_3d(
            MASKED_GROUP_NORM_SCALE_F32_KERNEL,
            t_blocks,
            launch.num_groups,
            launch.batch_size,
            256,
        );
    }

    encoder.bind(0, launch.x);
    encoder.bind(1, launch.weight.unwrap_or(launch.x));
    encoder.bind(2, launch.bias.unwrap_or(launch.x));
    encoder.bind(3, launch.valid_lens.unwrap_or(launch.x));
    encoder.bind(4, launch.out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(op, launch.num_groups, launch.batch_size, 256)
}

metal_params! {
    /// Mirrors `struct LogSoftmaxGatherParams` in `crates/metal/kernels/nn_conformer.metal`.
    struct LogSoftmaxGatherParams {
        rows: u32,
        vocab_size: u32,
        num_cols: u32,
        pad0: u32,
    }
}
const _: () = assert!(size_of::<LogSoftmaxGatherParams>() == 16);

/// Launch descriptor for `log_softmax_gather_cols_f32`.
pub struct LogSoftmaxGatherLaunch<'a> {
    pub rows: usize,
    pub vocab_size: usize,
    pub num_cols: usize,
    pub logits: &'a Buffer,
    pub logits_offset_bytes: usize,
    pub col_ids: &'a Buffer,
    pub out: &'a Buffer,
    pub out_offset_bytes: usize,
}

/// Dispatch `log_softmax_gather_cols_f32`: full-vocabulary row-wise `log_softmax`
/// writing only the `num_cols` target columns listed in `col_ids`.
pub fn encode_log_softmax_gather_cols_f32(
    encoder: &Encoder<'_>,
    launch: &LogSoftmaxGatherLaunch<'_>,
) -> Result<(), GpuError> {
    let op = LOG_SOFTMAX_GATHER_COLS_F32_KERNEL;
    require_nonzero(op, "rows", launch.rows)?;
    require_nonzero(op, "vocab_size", launch.vocab_size)?;
    require_nonzero(op, "num_cols", launch.num_cols)?;

    let logits_bytes = checked_mul_bytes(
        op,
        "logits",
        &[launch.rows, launch.vocab_size],
        size_of::<f32>(),
    )?;
    let col_ids_bytes = checked_mul_bytes(op, "col_ids", &[launch.num_cols], size_of::<u32>())?;
    let out_bytes =
        checked_mul_bytes(op, "out", &[launch.rows, launch.num_cols], size_of::<f32>())?;

    check_buf_range(
        op,
        "logits",
        launch.logits,
        launch.logits_offset_bytes,
        logits_bytes,
        size_of::<f32>(),
    )?;
    check_buf_range(
        op,
        "col_ids",
        launch.col_ids,
        0,
        col_ids_bytes,
        size_of::<u32>(),
    )?;
    check_buf_range(
        op,
        "out",
        launch.out,
        launch.out_offset_bytes,
        out_bytes,
        size_of::<f32>(),
    )?;
    let out_range = BufRange {
        buf: launch.out,
        offset: launch.out_offset_bytes,
        len: out_bytes,
        label: "out",
    };
    ensure_disjoint_ranges(
        BufRange {
            buf: launch.logits,
            offset: launch.logits_offset_bytes,
            len: logits_bytes,
            label: "logits",
        },
        out_range,
    )?;
    ensure_disjoint_ranges(
        BufRange {
            buf: launch.col_ids,
            offset: 0,
            len: col_ids_bytes,
            label: "col_ids",
        },
        out_range,
    )?;

    let params = LogSoftmaxGatherParams {
        rows: checked_u32(op, "rows", launch.rows)?,
        vocab_size: checked_u32(op, "vocab_size", launch.vocab_size)?,
        num_cols: checked_u32(op, "num_cols", launch.num_cols)?,
        pad0: 0,
    };

    encoder.bind_at(0, launch.logits, launch.logits_offset_bytes);
    encoder.bind(1, launch.col_ids);
    encoder.bind_at(2, launch.out, launch.out_offset_bytes);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(op, launch.rows, 1, 256)
}

metal_params! {
    /// Mirrors `struct SelfKvCacheWriteParams` in `crates/metal/kernels/nn_conformer.metal`.
    struct SelfKvCacheWriteParams {
        batch_size: u32,
        q_len: u32,
        num_kv_heads: u32,
        head_dim: u32,
        pos: u32,
        max_seq: u32,
        eps: f32,
        rope_theta: f32,
    }
}
const _: () = assert!(size_of::<SelfKvCacheWriteParams>() == 32);

/// Launch descriptor for `self_kv_cache_write_f32`.
pub struct SelfKvCacheWriteLaunch<'a> {
    pub batch_size: usize,
    pub q_len: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub pos: usize,
    pub max_seq: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub k_in: &'a Buffer,
    pub v_in: &'a Buffer,
    pub k_norm_weight: &'a Buffer,
    pub k_cache: &'a Buffer,
    pub v_cache: &'a Buffer,
}

/// Dispatch `self_kv_cache_write_f32`: fused per-head RMSNorm + NeoX RoPE on K
/// and batched scatter of K and V into `[B, max_seq, num_kv_heads, head_dim]`.
pub fn encode_self_kv_cache_write_f32(
    encoder: &Encoder<'_>,
    launch: &SelfKvCacheWriteLaunch<'_>,
) -> Result<(), GpuError> {
    let op = SELF_KV_CACHE_WRITE_F32_KERNEL;
    for (name, val) in [
        ("batch_size", launch.batch_size),
        ("q_len", launch.q_len),
        ("num_kv_heads", launch.num_kv_heads),
        ("head_dim", launch.head_dim),
        ("max_seq", launch.max_seq),
    ] {
        require_nonzero(op, name, val)?;
    }
    if !launch.head_dim.is_multiple_of(2) {
        return Err(GpuError::Encode(format!(
            "{op} head_dim ({}) must be even",
            launch.head_dim
        )));
    }
    if launch.pos.saturating_add(launch.q_len) > launch.max_seq {
        return Err(GpuError::Encode(format!(
            "{op} pos ({}) + q_len ({}) exceeds max_seq ({})",
            launch.pos, launch.q_len, launch.max_seq
        )));
    }
    if !launch.eps.is_finite() || launch.eps <= 0.0 {
        return Err(GpuError::Encode(format!(
            "{op} eps must be finite and > 0, got {}",
            launch.eps
        )));
    }
    if !launch.rope_theta.is_finite() || launch.rope_theta <= 0.0 {
        return Err(GpuError::Encode(format!(
            "{op} rope_theta must be finite and > 0, got {}",
            launch.rope_theta
        )));
    }
    let in_bytes = checked_mul_bytes(
        op,
        "k_in/v_in",
        &[
            launch.batch_size,
            launch.q_len,
            launch.num_kv_heads,
            launch.head_dim,
        ],
        size_of::<f32>(),
    )?;
    let w_bytes = checked_mul_bytes(op, "k_norm_weight", &[launch.head_dim], size_of::<f32>())?;
    let cache_bytes = checked_mul_bytes(
        op,
        "k_cache/v_cache",
        &[
            launch.batch_size,
            launch.max_seq,
            launch.num_kv_heads,
            launch.head_dim,
        ],
        size_of::<f32>(),
    )?;
    check_buf_range(op, "k_in", launch.k_in, 0, in_bytes, size_of::<f32>())?;
    check_buf_range(op, "v_in", launch.v_in, 0, in_bytes, size_of::<f32>())?;
    check_buf_range(
        op,
        "k_norm_weight",
        launch.k_norm_weight,
        0,
        w_bytes,
        size_of::<f32>(),
    )?;
    check_buf_range(
        op,
        "k_cache",
        launch.k_cache,
        0,
        cache_bytes,
        size_of::<f32>(),
    )?;
    check_buf_range(
        op,
        "v_cache",
        launch.v_cache,
        0,
        cache_bytes,
        size_of::<f32>(),
    )?;
    ensure_disjoint_buffers(launch.k_in, "k_in", launch.k_cache, "k_cache")?;
    ensure_disjoint_buffers(launch.k_in, "k_in", launch.v_cache, "v_cache")?;
    ensure_disjoint_buffers(launch.v_in, "v_in", launch.k_cache, "k_cache")?;
    ensure_disjoint_buffers(launch.v_in, "v_in", launch.v_cache, "v_cache")?;
    ensure_disjoint_buffers(launch.k_cache, "k_cache", launch.v_cache, "v_cache")?;

    let params = SelfKvCacheWriteParams {
        batch_size: checked_u32(op, "batch_size", launch.batch_size)?,
        q_len: checked_u32(op, "q_len", launch.q_len)?,
        num_kv_heads: checked_u32(op, "num_kv_heads", launch.num_kv_heads)?,
        head_dim: checked_u32(op, "head_dim", launch.head_dim)?,
        pos: checked_u32(op, "pos", launch.pos)?,
        max_seq: checked_u32(op, "max_seq", launch.max_seq)?,
        eps: launch.eps,
        rope_theta: launch.rope_theta,
    };

    encoder.bind(0, launch.k_in);
    encoder.bind(1, launch.v_in);
    encoder.bind(2, launch.k_norm_weight);
    encoder.bind(3, launch.k_cache);
    encoder.bind(4, launch.v_cache);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups_3d(op, launch.num_kv_heads, launch.q_len, launch.batch_size, 32)
}

metal_params! {
    /// Mirrors `struct DecodeCausalAttnParams` in `crates/metal/kernels/nn_conformer.metal`.
    struct DecodeCausalAttnParams {
        batch_size: u32,
        q_len: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        pos: u32,
        max_seq: u32,
        scale: f32,
    }
}
const _: () = assert!(size_of::<DecodeCausalAttnParams>() == 32);

/// Launch descriptor for `decode_causal_attn_online_f32`.
pub struct DecodeCausalAttnLaunch<'a> {
    pub batch_size: usize,
    pub q_len: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub pos: usize,
    pub max_seq: usize,
    pub scale: f32,
    pub q: &'a Buffer,
    pub k_cache: &'a Buffer,
    pub v_cache: &'a Buffer,
    pub out: &'a Buffer,
}

/// Dispatch `decode_causal_attn_online_f32`: 1-pass 4-SG register-resident GQA causal attention.
pub fn encode_decode_causal_attn_online_f32(
    encoder: &Encoder<'_>,
    launch: &DecodeCausalAttnLaunch<'_>,
) -> Result<(), GpuError> {
    let op = DECODE_CAUSAL_ATTN_ONLINE_F32_KERNEL;
    for (name, val) in [
        ("batch_size", launch.batch_size),
        ("q_len", launch.q_len),
        ("num_q_heads", launch.num_q_heads),
        ("num_kv_heads", launch.num_kv_heads),
        ("head_dim", launch.head_dim),
        ("max_seq", launch.max_seq),
    ] {
        require_nonzero(op, name, val)?;
    }
    if !launch.num_q_heads.is_multiple_of(launch.num_kv_heads) {
        return Err(GpuError::Encode(format!(
            "{op} num_q_heads ({}) must be divisible by num_kv_heads ({})",
            launch.num_q_heads, launch.num_kv_heads
        )));
    }
    if launch.head_dim > 256 {
        return Err(GpuError::Encode(format!(
            "{op} head_dim ({}) exceeds 256",
            launch.head_dim
        )));
    }
    if launch.pos.saturating_add(launch.q_len) > launch.max_seq {
        return Err(GpuError::Encode(format!(
            "{op} pos ({}) + q_len ({}) exceeds max_seq ({})",
            launch.pos, launch.q_len, launch.max_seq
        )));
    }
    if !launch.scale.is_finite() {
        return Err(GpuError::Encode(format!(
            "{op} scale must be finite, got {}",
            launch.scale
        )));
    }

    let q_bytes = checked_mul_bytes(
        op,
        "q/out",
        &[
            launch.batch_size,
            launch.q_len,
            launch.num_q_heads,
            launch.head_dim,
        ],
        size_of::<f32>(),
    )?;
    let kv_bytes = checked_mul_bytes(
        op,
        "k_cache/v_cache",
        &[
            launch.batch_size,
            launch.max_seq,
            launch.num_kv_heads,
            launch.head_dim,
        ],
        size_of::<f32>(),
    )?;
    check_buf_range(op, "q", launch.q, 0, q_bytes, size_of::<f32>())?;
    check_buf_range(op, "k_cache", launch.k_cache, 0, kv_bytes, size_of::<f32>())?;
    check_buf_range(op, "v_cache", launch.v_cache, 0, kv_bytes, size_of::<f32>())?;
    check_buf_range(op, "out", launch.out, 0, q_bytes, size_of::<f32>())?;
    ensure_disjoint_buffers(launch.q, "q", launch.out, "out")?;
    ensure_disjoint_buffers(launch.k_cache, "k_cache", launch.out, "out")?;
    ensure_disjoint_buffers(launch.v_cache, "v_cache", launch.out, "out")?;

    let params = DecodeCausalAttnParams {
        batch_size: checked_u32(op, "batch_size", launch.batch_size)?,
        q_len: checked_u32(op, "q_len", launch.q_len)?,
        num_q_heads: checked_u32(op, "num_q_heads", launch.num_q_heads)?,
        num_kv_heads: checked_u32(op, "num_kv_heads", launch.num_kv_heads)?,
        head_dim: checked_u32(op, "head_dim", launch.head_dim)?,
        pos: checked_u32(op, "pos", launch.pos)?,
        max_seq: checked_u32(op, "max_seq", launch.max_seq)?,
        scale: launch.scale,
    };

    encoder.bind(0, launch.q);
    encoder.bind(1, launch.k_cache);
    encoder.bind(2, launch.v_cache);
    encoder.bind(3, launch.out);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups_3d(op, launch.num_q_heads, launch.q_len, launch.batch_size, 128)
}

metal_params! {
    /// Mirrors `struct DecodeCrossAttnParams` in `crates/metal/kernels/nn_conformer.metal`.
    struct DecodeCrossAttnParams {
        batch_size: u32,
        q_len: u32,
        enc_seq_len: u32,
        num_heads: u32,
        head_dim: u32,
        scale: f32,
        pad0: u32,
        pad1: u32,
    }
}
const _: () = assert!(size_of::<DecodeCrossAttnParams>() == 32);

/// Launch descriptor for `decode_cross_attn_batched_f32`.
pub struct DecodeCrossAttnLaunch<'a> {
    pub batch_size: usize,
    pub q_len: usize,
    pub enc_seq_len: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub scale: f32,
    pub q: &'a Buffer,
    pub k_cache: &'a Buffer,
    pub v_cache: &'a Buffer,
    pub valid_kv_lens: &'a Buffer,
    pub out: &'a Buffer,
}

/// Dispatch `decode_cross_attn_batched_f32`: batched 1-pass 4-SG online-softmax cross-attention.
pub fn encode_decode_cross_attn_batched_f32(
    encoder: &Encoder<'_>,
    launch: &DecodeCrossAttnLaunch<'_>,
) -> Result<(), GpuError> {
    let op = DECODE_CROSS_ATTN_BATCHED_F32_KERNEL;
    for (name, val) in [
        ("batch_size", launch.batch_size),
        ("q_len", launch.q_len),
        ("enc_seq_len", launch.enc_seq_len),
        ("num_heads", launch.num_heads),
        ("head_dim", launch.head_dim),
    ] {
        require_nonzero(op, name, val)?;
    }
    if launch.head_dim > 256 {
        return Err(GpuError::Encode(format!(
            "{op} head_dim ({}) exceeds 256",
            launch.head_dim
        )));
    }
    if !launch.scale.is_finite() {
        return Err(GpuError::Encode(format!(
            "{op} scale must be finite, got {}",
            launch.scale
        )));
    }
    let q_bytes = checked_mul_bytes(
        op,
        "q/out",
        &[
            launch.batch_size,
            launch.q_len,
            launch.num_heads,
            launch.head_dim,
        ],
        size_of::<f32>(),
    )?;
    let kv_bytes = checked_mul_bytes(
        op,
        "k_cache/v_cache",
        &[
            launch.batch_size,
            launch.enc_seq_len,
            launch.num_heads,
            launch.head_dim,
        ],
        size_of::<f32>(),
    )?;
    let vl_bytes = checked_mul_bytes(op, "valid_kv_lens", &[launch.batch_size], size_of::<u32>())?;
    check_buf_range(op, "q", launch.q, 0, q_bytes, size_of::<f32>())?;
    check_buf_range(op, "k_cache", launch.k_cache, 0, kv_bytes, size_of::<f32>())?;
    check_buf_range(op, "v_cache", launch.v_cache, 0, kv_bytes, size_of::<f32>())?;
    check_buf_range(
        op,
        "valid_kv_lens",
        launch.valid_kv_lens,
        0,
        vl_bytes,
        size_of::<u32>(),
    )?;
    check_buf_range(op, "out", launch.out, 0, q_bytes, size_of::<f32>())?;
    ensure_disjoint_buffers(launch.q, "q", launch.out, "out")?;
    ensure_disjoint_buffers(launch.k_cache, "k_cache", launch.out, "out")?;
    ensure_disjoint_buffers(launch.v_cache, "v_cache", launch.out, "out")?;

    let params = DecodeCrossAttnParams {
        batch_size: checked_u32(op, "batch_size", launch.batch_size)?,
        q_len: checked_u32(op, "q_len", launch.q_len)?,
        enc_seq_len: checked_u32(op, "enc_seq_len", launch.enc_seq_len)?,
        num_heads: checked_u32(op, "num_heads", launch.num_heads)?,
        head_dim: checked_u32(op, "head_dim", launch.head_dim)?,
        scale: launch.scale,
        pad0: 0,
        pad1: 0,
    };

    encoder.bind(0, launch.q);
    encoder.bind(1, launch.k_cache);
    encoder.bind(2, launch.v_cache);
    encoder.bind(3, launch.valid_kv_lens);
    encoder.bind(4, launch.out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups_3d(op, launch.num_heads, launch.q_len, launch.batch_size, 128)
}

metal_params! {
    /// Mirrors `struct GatherStridedRowsParams` in `crates/metal/kernels/nn_conformer.metal`.
    struct GatherStridedRowsParams {
        batch_size: u32,
        stride_rows: u32,
        row_offset: u32,
        cols: u32,
    }
}
const _: () = assert!(size_of::<GatherStridedRowsParams>() == 16);

/// Dispatch `gather_strided_rows_f32`: copy row `b * stride_rows + row_offset` for each
/// `b in 0..batch_size` from `src` into contiguous `[batch_size, cols]` in `dst`.
pub fn encode_gather_strided_rows_f32(
    encoder: &Encoder<'_>,
    batch_size: usize,
    stride_rows: usize,
    row_offset: usize,
    cols: usize,
    src: &Buffer,
    dst: &Buffer,
) -> Result<(), GpuError> {
    let op = GATHER_STRIDED_ROWS_F32_KERNEL;
    require_nonzero(op, "batch_size", batch_size)?;
    require_nonzero(op, "stride_rows", stride_rows)?;
    require_nonzero(op, "cols", cols)?;
    if row_offset >= stride_rows {
        return Err(GpuError::Encode(format!(
            "{op} row_offset ({row_offset}) >= stride_rows ({stride_rows})"
        )));
    }
    let src_bytes = checked_mul_bytes(
        op,
        "src",
        &[batch_size, stride_rows, cols],
        size_of::<f32>(),
    )?;
    let dst_bytes = checked_mul_bytes(op, "dst", &[batch_size, cols], size_of::<f32>())?;
    check_buf_range(op, "src", src, 0, src_bytes, size_of::<f32>())?;
    check_buf_range(op, "dst", dst, 0, dst_bytes, size_of::<f32>())?;
    ensure_disjoint_buffers(src, "src", dst, "dst")?;

    let params = GatherStridedRowsParams {
        batch_size: checked_u32(op, "batch_size", batch_size)?,
        stride_rows: checked_u32(op, "stride_rows", stride_rows)?,
        row_offset: checked_u32(op, "row_offset", row_offset)?,
        cols: checked_u32(op, "cols", cols)?,
    };

    encoder.bind(0, src);
    encoder.bind(1, dst);
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch_threadgroups(op, batch_size, 1, 256)
}

// ---------------------------------------------------------------------------
// 9. Fused Stacked QKV / Cross-KV Split & Decoder Self-QKV Prep (`nn_conformer.metal`)
// ---------------------------------------------------------------------------

metal_params! {
    /// Mirrors `struct QkvSplitQkRmsNormRopeParams` in `crates/metal/kernels/nn_conformer.metal`.
    struct QkvSplitQkRmsNormRopeParams {
        batch_size: u32,
        seq_len: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        pos_offset: u32,
        eps: f32,
        rope_theta: f32,
        flags: u32,
        pad0: u32,
        pad1: u32,
    }
}
const _: () = assert!(size_of::<QkvSplitQkRmsNormRopeParams>() == 48);

metal_params! {
    /// Mirrors `struct DecoderSelfQkvPrepParams` in `crates/metal/kernels/nn_conformer.metal`.
    struct DecoderSelfQkvPrepParams {
        batch_size: u32,
        q_len: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        pos: u32,
        max_seq: u32,
        eps: f32,
        rope_theta: f32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}
const _: () = assert!(size_of::<DecoderSelfQkvPrepParams>() == 48);

/// Launch descriptor for `qkv_split_qk_rmsnorm_rope_f32`.
///
/// Setting `num_q_heads = 0`, `rotary_dim = 0`, `q_norm_weight = None`, `q_out = None`
/// handles stacked cross-attention `[K, V]` split + per-head K-RMSNorm in one dispatch.
pub struct QkvSplitQkRmsNormRopeLaunch<'a> {
    pub batch_size: usize,
    pub seq_len: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub pos_offset: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub bias_dtype: ParamDtype,
    pub qkv: &'a Buffer,
    pub qkv_bias: Option<&'a Buffer>,
    pub q_norm_weight: Option<&'a Buffer>,
    pub k_norm_weight: &'a Buffer,
    pub valid_lens: Option<&'a Buffer>,
    pub q_out: Option<&'a Buffer>,
    pub k_out: &'a Buffer,
    pub v_out: &'a Buffer,
}

/// Dispatch `qkv_split_qk_rmsnorm_rope_f32`.
pub fn encode_qkv_split_qk_rmsnorm_rope_f32(
    encoder: &Encoder<'_>,
    launch: &QkvSplitQkRmsNormRopeLaunch<'_>,
) -> Result<(), GpuError> {
    let op = QKV_SPLIT_QK_RMSNORM_ROPE_F32_KERNEL;
    require_nonzero(op, "batch_size", launch.batch_size)?;
    require_nonzero(op, "seq_len", launch.seq_len)?;
    require_nonzero(op, "num_kv_heads", launch.num_kv_heads)?;
    require_nonzero(op, "head_dim", launch.head_dim)?;
    if launch.head_dim > MAX_QK_HEAD_DIM {
        return Err(GpuError::Encode(format!(
            "{op} head_dim {} exceeds max {MAX_QK_HEAD_DIM}",
            launch.head_dim
        )));
    }
    if launch.rotary_dim > launch.head_dim || !launch.rotary_dim.is_multiple_of(2) {
        return Err(GpuError::Encode(format!(
            "{op} rotary_dim ({}) must be even and <= head_dim ({})",
            launch.rotary_dim, launch.head_dim
        )));
    }
    if !launch.eps.is_finite() || launch.eps <= 0.0 {
        return Err(GpuError::Encode(format!(
            "{op} eps must be finite and > 0, got {}",
            launch.eps
        )));
    }
    if launch.rotary_dim > 0 && (!launch.rope_theta.is_finite() || launch.rope_theta <= 0.0) {
        return Err(GpuError::Encode(format!(
            "{op} rope_theta must be finite and > 0, got {}",
            launch.rope_theta
        )));
    }

    let total_heads = launch
        .num_q_heads
        .checked_add(launch.num_kv_heads.saturating_mul(2))
        .ok_or_else(|| GpuError::Encode(format!("{op} head count overflow")))?;
    let total_rows = launch
        .batch_size
        .checked_mul(launch.seq_len)
        .ok_or_else(|| GpuError::Encode(format!("{op} row count overflow")))?;
    let qkv_cols = total_heads
        .checked_mul(launch.head_dim)
        .ok_or_else(|| GpuError::Encode(format!("{op} qkv_cols overflow")))?;
    let qkv_bytes = checked_mul_bytes(op, "qkv", &[total_rows, qkv_cols], size_of::<f32>())?;
    check_buf_range(op, "qkv", launch.qkv, 0, qkv_bytes, size_of::<f32>())?;

    let w_bytes = checked_mul_bytes(op, "norm_weight", &[launch.head_dim], size_of::<f32>())?;
    check_buf_range(
        op,
        "k_norm_weight",
        launch.k_norm_weight,
        0,
        w_bytes,
        size_of::<f32>(),
    )?;

    let kv_bytes = checked_mul_bytes(
        op,
        "k_out/v_out",
        &[total_rows, launch.num_kv_heads, launch.head_dim],
        size_of::<f32>(),
    )?;
    check_buf_range(op, "k_out", launch.k_out, 0, kv_bytes, size_of::<f32>())?;
    check_buf_range(op, "v_out", launch.v_out, 0, kv_bytes, size_of::<f32>())?;
    ensure_disjoint_buffers(launch.qkv, "qkv", launch.k_out, "k_out")?;
    ensure_disjoint_buffers(launch.qkv, "qkv", launch.v_out, "v_out")?;
    ensure_disjoint_buffers(launch.k_out, "k_out", launch.v_out, "v_out")?;

    let (q_norm_buf, q_out_buf) = if launch.num_q_heads > 0 {
        let qnw = launch.q_norm_weight.ok_or_else(|| {
            GpuError::Encode(format!("{op} requires q_norm_weight when num_q_heads > 0"))
        })?;
        let qo = launch
            .q_out
            .ok_or_else(|| GpuError::Encode(format!("{op} requires q_out when num_q_heads > 0")))?;
        check_buf_range(op, "q_norm_weight", qnw, 0, w_bytes, size_of::<f32>())?;
        let q_bytes = checked_mul_bytes(
            op,
            "q_out",
            &[total_rows, launch.num_q_heads, launch.head_dim],
            size_of::<f32>(),
        )?;
        check_buf_range(op, "q_out", qo, 0, q_bytes, size_of::<f32>())?;
        ensure_disjoint_buffers(launch.qkv, "qkv", qo, "q_out")?;
        ensure_disjoint_buffers(qo, "q_out", launch.k_out, "k_out")?;
        ensure_disjoint_buffers(qo, "q_out", launch.v_out, "v_out")?;
        (qnw, qo)
    } else {
        (launch.k_norm_weight, launch.k_out)
    };

    let mut flags = 0u32;
    if let Some(valid) = launch.valid_lens {
        let vl_bytes = checked_mul_bytes(op, "valid_lens", &[launch.batch_size], size_of::<u32>())?;
        check_buf_range(op, "valid_lens", valid, 0, vl_bytes, size_of::<u32>())?;
        flags |= QKV_SPLIT_FLAG_HAS_VALID_LEN;
    }
    if let Some(bias) = launch.qkv_bias {
        let b_bytes =
            checked_mul_bytes(op, "qkv_bias", &[qkv_cols], launch.bias_dtype.elem_bytes())?;
        check_buf_range(
            op,
            "qkv_bias",
            bias,
            0,
            b_bytes,
            launch.bias_dtype.elem_bytes(),
        )?;
        flags |= QKV_SPLIT_FLAG_HAS_QKV_BIAS;
        if launch.bias_dtype == ParamDtype::F32 {
            flags |= QKV_SPLIT_FLAG_BIAS_F32;
        }
    }

    let params = QkvSplitQkRmsNormRopeParams {
        batch_size: checked_u32(op, "batch_size", launch.batch_size)?,
        seq_len: checked_u32(op, "seq_len", launch.seq_len)?,
        num_q_heads: checked_u32(op, "num_q_heads", launch.num_q_heads)?,
        num_kv_heads: checked_u32(op, "num_kv_heads", launch.num_kv_heads)?,
        head_dim: checked_u32(op, "head_dim", launch.head_dim)?,
        rotary_dim: checked_u32(op, "rotary_dim", launch.rotary_dim)?,
        pos_offset: checked_u32(op, "pos_offset", launch.pos_offset)?,
        eps: launch.eps,
        rope_theta: launch.rope_theta,
        flags,
        pad0: 0,
        pad1: 0,
    };

    encoder.bind(0, launch.qkv);
    encoder.bind(1, launch.qkv_bias.unwrap_or(launch.qkv));
    encoder.bind(2, q_norm_buf);
    encoder.bind(3, launch.k_norm_weight);
    encoder.bind(4, launch.valid_lens.unwrap_or(launch.qkv));
    encoder.bind(5, q_out_buf);
    encoder.bind(6, launch.k_out);
    encoder.bind(7, launch.v_out);
    encoder.set_bytes(8, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        op,
        total_heads.div_ceil(8),
        launch.seq_len,
        launch.batch_size,
        256,
    )
}

/// Launch descriptor for `decoder_self_qkv_prep_f32`.
pub struct DecoderSelfQkvPrepLaunch<'a> {
    pub batch_size: usize,
    pub q_len: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub pos: usize,
    pub max_seq: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub qkv: &'a Buffer,
    pub q_norm_weight: &'a Buffer,
    pub k_norm_weight: &'a Buffer,
    pub q_out: &'a Buffer,
    pub k_cache: &'a Buffer,
    pub v_cache: &'a Buffer,
}

/// Dispatch `decoder_self_qkv_prep_f32`.
pub fn encode_decoder_self_qkv_prep_f32(
    encoder: &Encoder<'_>,
    launch: &DecoderSelfQkvPrepLaunch<'_>,
) -> Result<(), GpuError> {
    let op = DECODER_SELF_QKV_PREP_F32_KERNEL;
    require_nonzero(op, "batch_size", launch.batch_size)?;
    require_nonzero(op, "q_len", launch.q_len)?;
    require_nonzero(op, "num_q_heads", launch.num_q_heads)?;
    require_nonzero(op, "num_kv_heads", launch.num_kv_heads)?;
    require_nonzero(op, "head_dim", launch.head_dim)?;
    require_nonzero(op, "max_seq", launch.max_seq)?;
    if launch.head_dim > MAX_QK_HEAD_DIM || !launch.head_dim.is_multiple_of(2) {
        return Err(GpuError::Encode(format!(
            "{op} head_dim ({}) must be even and <= {MAX_QK_HEAD_DIM}",
            launch.head_dim
        )));
    }
    if launch.pos.saturating_add(launch.q_len) > launch.max_seq {
        return Err(GpuError::Encode(format!(
            "{op} pos ({}) + q_len ({}) exceeds max_seq ({})",
            launch.pos, launch.q_len, launch.max_seq
        )));
    }
    if !launch.eps.is_finite() || launch.eps <= 0.0 {
        return Err(GpuError::Encode(format!(
            "{op} eps must be finite and > 0, got {}",
            launch.eps
        )));
    }
    if !launch.rope_theta.is_finite() || launch.rope_theta <= 0.0 {
        return Err(GpuError::Encode(format!(
            "{op} rope_theta must be finite and > 0, got {}",
            launch.rope_theta
        )));
    }

    let total_heads = launch
        .num_q_heads
        .checked_add(launch.num_kv_heads.saturating_mul(2))
        .ok_or_else(|| GpuError::Encode(format!("{op} head count overflow")))?;
    let total_rows = launch
        .batch_size
        .checked_mul(launch.q_len)
        .ok_or_else(|| GpuError::Encode(format!("{op} row count overflow")))?;
    let qkv_bytes = checked_mul_bytes(
        op,
        "qkv",
        &[total_rows, total_heads, launch.head_dim],
        size_of::<f32>(),
    )?;
    let w_bytes = checked_mul_bytes(op, "norm_weight", &[launch.head_dim], size_of::<f32>())?;
    let q_bytes = checked_mul_bytes(
        op,
        "q_out",
        &[total_rows, launch.num_q_heads, launch.head_dim],
        size_of::<f32>(),
    )?;
    let cache_bytes = checked_mul_bytes(
        op,
        "kv_cache",
        &[
            launch.batch_size,
            launch.max_seq,
            launch.num_kv_heads,
            launch.head_dim,
        ],
        size_of::<f32>(),
    )?;

    check_buf_range(op, "qkv", launch.qkv, 0, qkv_bytes, size_of::<f32>())?;
    check_buf_range(
        op,
        "q_norm_weight",
        launch.q_norm_weight,
        0,
        w_bytes,
        size_of::<f32>(),
    )?;
    check_buf_range(
        op,
        "k_norm_weight",
        launch.k_norm_weight,
        0,
        w_bytes,
        size_of::<f32>(),
    )?;
    check_buf_range(op, "q_out", launch.q_out, 0, q_bytes, size_of::<f32>())?;
    check_buf_range(
        op,
        "k_cache",
        launch.k_cache,
        0,
        cache_bytes,
        size_of::<f32>(),
    )?;
    check_buf_range(
        op,
        "v_cache",
        launch.v_cache,
        0,
        cache_bytes,
        size_of::<f32>(),
    )?;
    ensure_disjoint_buffers(launch.qkv, "qkv", launch.q_out, "q_out")?;
    ensure_disjoint_buffers(launch.qkv, "qkv", launch.k_cache, "k_cache")?;
    ensure_disjoint_buffers(launch.qkv, "qkv", launch.v_cache, "v_cache")?;
    ensure_disjoint_buffers(launch.q_out, "q_out", launch.k_cache, "k_cache")?;
    ensure_disjoint_buffers(launch.q_out, "q_out", launch.v_cache, "v_cache")?;
    ensure_disjoint_buffers(launch.k_cache, "k_cache", launch.v_cache, "v_cache")?;

    let params = DecoderSelfQkvPrepParams {
        batch_size: checked_u32(op, "batch_size", launch.batch_size)?,
        q_len: checked_u32(op, "q_len", launch.q_len)?,
        num_q_heads: checked_u32(op, "num_q_heads", launch.num_q_heads)?,
        num_kv_heads: checked_u32(op, "num_kv_heads", launch.num_kv_heads)?,
        head_dim: checked_u32(op, "head_dim", launch.head_dim)?,
        pos: checked_u32(op, "pos", launch.pos)?,
        max_seq: checked_u32(op, "max_seq", launch.max_seq)?,
        eps: launch.eps,
        rope_theta: launch.rope_theta,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };

    encoder.bind(0, launch.qkv);
    encoder.bind(1, launch.q_norm_weight);
    encoder.bind(2, launch.k_norm_weight);
    encoder.bind(3, launch.q_out);
    encoder.bind(4, launch.k_cache);
    encoder.bind(5, launch.v_cache);
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        op,
        total_heads.div_ceil(8),
        launch.q_len,
        launch.batch_size,
        256,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::Device;

    #[test]
    fn conformer_param_sizes_match_metal_structs() {
        assert_eq!(size_of::<Conv2dSubParams>(), 32);
        assert_eq!(size_of::<SwigluBiasParams>(), 16);
        assert_eq!(size_of::<BiasResidualParams>(), 32);
        assert_eq!(size_of::<ConformerConvParams>(), 32);
        assert_eq!(size_of::<QkRmsNormRopeParams>(), 48);
        assert_eq!(size_of::<BidirAttnParams>(), 32);
        assert_eq!(size_of::<DilatedDenseConv1dParams>(), 48);
        assert_eq!(size_of::<MaskedGroupNormParams>(), 32);
        assert_eq!(size_of::<LogSoftmaxGatherParams>(), 16);
        assert_eq!(size_of::<SelfKvCacheWriteParams>(), 32);
        assert_eq!(size_of::<DecodeCausalAttnParams>(), 32);
        assert_eq!(size_of::<DecodeCrossAttnParams>(), 32);
        assert_eq!(size_of::<GatherStridedRowsParams>(), 16);
        assert_eq!(size_of::<QkvSplitQkRmsNormRopeParams>(), 48);
        assert_eq!(size_of::<DecoderSelfQkvPrepParams>(), 48);
    }

    #[test]
    fn conformer_conv2d_k3s2p1_dimensions_match_subsampling() {
        assert_eq!(conv2d_k3s2p1_out_dim(0), 0);
        assert_eq!(conv2d_k3s2p1_out_dim(128), 64);
        assert_eq!(conv2d_k3s2p1_out_dim(64), 32);
        assert_eq!(conv2d_k3s2p1_out_dim(32), 16);
        assert_eq!(conv2d_k3s2p1_out_dim(3500), 1750);
        assert_eq!(conv2d_k3s2p1_out_dim(1750), 875);
        assert_eq!(conv2d_k3s2p1_out_dim(875), 438);
    }

    #[test]
    fn conformer_dispatch_smoke_and_validation_errors_under_metal_debug_layer() {
        let kernels = required_conformer_kernels();
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        let buf_f32 = device.buffer(4 * 128 * 160 * size_of::<f32>()).unwrap();
        let out_f32 = device.buffer(4 * 128 * 160 * size_of::<f32>()).unwrap();
        let buf_u32 = device.buffer(16 * size_of::<u32>()).unwrap();
        let enc = device.encode().unwrap();

        // Reject odd/even kernel violations, non-positive eps, and unaligned TensorOps offset.
        assert!(encode_conformer_glu_dwconv1d_silu_f32(
            &enc,
            &ConformerConvLaunch {
                batch_size: 1,
                seq_len: 8,
                max_seg_len: 8,
                channels: 32,
                kernel_size: 8,
                pw1_bias_dtype: ParamDtype::F32,
                dw_weight_dtype: ParamDtype::F32,
                dw_bias_dtype: ParamDtype::F32,
                pw1_out: &buf_f32,
                pw1_bias: None,
                dw_weight: &buf_f32,
                dw_bias: None,
                valid_lens: None,
                cu_seqlens: None,
                out: &out_f32,
            },
        )
        .is_err());

        assert!(encode_qk_rmsnorm_rope_f32(
            &enc,
            &QkRmsNormRopeLaunch {
                batch_size: 1,
                seq_len: 4,
                num_heads: 4,
                head_dim: 96,
                rotary_dim: 95,
                pos_offset: 0,
                eps: 1e-5,
                rope_theta: 10000.0,
                input_dtype: ParamDtype::F32,
                weight_dtype: ParamDtype::F32,
                x: &buf_f32,
                weight: &buf_f32,
                valid_lens: None,
                cu_seqlens: None,
                pos_offsets: None,
                out: &out_f32,
            },
        )
        .is_err());

        assert!(encode_masked_group_norm_f32(
            &enc,
            &MaskedGroupNormLaunch {
                batch_size: 1,
                seq_len: 4,
                channels: 30,
                num_groups: 4,
                eps: 1e-5,
                weight_dtype: ParamDtype::F32,
                bias_dtype: ParamDtype::F32,
                x: &buf_f32,
                weight: None,
                bias: None,
                valid_lens: None,
                scratch: None,
                out: &out_f32,
            },
        )
        .is_err());

        // Reject padded bidirectional attention when max_seq_len != seq_len.
        assert!(encode_bidir_attn_f32(
            &enc,
            &BidirAttnLaunch {
                batch_size: 1,
                seq_len: 8,
                max_seq_len: 4,
                num_q_heads: 2,
                num_kv_heads: 2,
                head_dim: 96,
                scale: 0.1,
                schedule: BidirAttnSchedule::ExactOnline,
                q: &buf_f32,
                k: &buf_f32,
                v: &buf_f32,
                valid_lens: None,
                cu_seqlens: None,
                out: &out_f32,
                q_offset_bytes: 0,
                k_offset_bytes: 0,
                v_offset_bytes: 0,
                out_offset_bytes: 0,
            },
        )
        .is_err());
        assert!(encode_bidir_attn_f32(
            &enc,
            &BidirAttnLaunch {
                batch_size: 1,
                seq_len: 4,
                max_seq_len: 8,
                num_q_heads: 2,
                num_kv_heads: 2,
                head_dim: 96,
                scale: 0.1,
                schedule: BidirAttnSchedule::ExactOnline,
                q: &buf_f32,
                k: &buf_f32,
                v: &buf_f32,
                valid_lens: None,
                cu_seqlens: None,
                out: &out_f32,
                q_offset_bytes: 0,
                k_offset_bytes: 0,
                v_offset_bytes: 0,
                out_offset_bytes: 0,
            },
        )
        .is_err());

        if enc.supports_bidir_attn_tensor() {
            assert!(encode_bidir_attn_f32(
                &enc,
                &BidirAttnLaunch {
                    batch_size: 1,
                    seq_len: 4,
                    max_seq_len: 4,
                    num_q_heads: 2,
                    num_kv_heads: 2,
                    head_dim: 96,
                    scale: 0.1,
                    schedule: BidirAttnSchedule::TensorOps,
                    q: &buf_f32,
                    k: &buf_f32,
                    v: &buf_f32,
                    valid_lens: None,
                    cu_seqlens: None,
                    out: &out_f32,
                    q_offset_bytes: 4,
                    k_offset_bytes: 0,
                    v_offset_bytes: 0,
                    out_offset_bytes: 0,
                },
            )
            .is_err());

            // Physical byte_slice(4, ...) offset must also fail 16B alignment check even with
            // q_offset_bytes == 0.
            let unaligned_q = buf_f32.byte_slice(4, 16 * 1024).unwrap();
            assert!(encode_bidir_attn_f32(
                &enc,
                &BidirAttnLaunch {
                    batch_size: 1,
                    seq_len: 16,
                    max_seq_len: 16,
                    num_q_heads: 1,
                    num_kv_heads: 1,
                    head_dim: 96,
                    scale: 0.1,
                    schedule: BidirAttnSchedule::TensorOps,
                    q: &unaligned_q,
                    k: &buf_f32,
                    v: &buf_f32,
                    valid_lens: None,
                    cu_seqlens: None,
                    out: &out_f32,
                    q_offset_bytes: 0,
                    k_offset_bytes: 0,
                    v_offset_bytes: 0,
                    out_offset_bytes: 0,
                },
            )
            .is_err());
        }

        // Non-overlapping sub-ranges inside a single backing buffer must pass disjointness.
        assert!(ensure_disjoint_ranges(
            BufRange {
                buf: &buf_f32,
                offset: 0,
                len: 256,
                label: "a",
            },
            BufRange {
                buf: &buf_f32,
                offset: 256,
                len: 256,
                label: "b",
            },
        )
        .is_ok());
        assert!(ensure_disjoint_ranges(
            BufRange {
                buf: &buf_f32,
                offset: 0,
                len: 256,
                label: "a",
            },
            BufRange {
                buf: &buf_f32,
                offset: 128,
                len: 256,
                label: "b",
            },
        )
        .is_err());

        // Valid smoke dispatches covering constant-buffer size matching under MTL_DEBUG_LAYER=1.
        encode_qk_rmsnorm_rope_f32(
            &enc,
            &QkRmsNormRopeLaunch {
                batch_size: 1,
                seq_len: 4,
                num_heads: 2,
                head_dim: 96,
                rotary_dim: 96,
                pos_offset: 0,
                eps: 2.44140625e-10_f64 as f32,
                rope_theta: 10000.0,
                input_dtype: ParamDtype::F32,
                weight_dtype: ParamDtype::F32,
                x: &buf_f32,
                weight: &buf_f32,
                valid_lens: None,
                cu_seqlens: None,
                pos_offsets: None,
                out: &out_f32,
            },
        )
        .unwrap();
        encode_masked_group_norm_f32(
            &enc,
            &MaskedGroupNormLaunch {
                batch_size: 1,
                seq_len: 4,
                channels: 64,
                num_groups: 1,
                eps: 1e-5,
                weight_dtype: ParamDtype::F32,
                bias_dtype: ParamDtype::F32,
                x: &buf_f32,
                weight: None,
                bias: None,
                valid_lens: Some(&buf_u32),
                scratch: None,
                out: &out_f32,
            },
        )
        .unwrap();
        enc.finish().unwrap();
    }
}
