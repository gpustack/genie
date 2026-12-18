//! Host dispatch wrappers for model-agnostic bidirectional block-diffusion
//! Gated DeltaNet (`BD-GDN`) preview kernels (`nn_gdn.metal`).

#![forbid(unsafe_code)]

use std::mem::size_of;

use super::{ensure_disjoint_buffers, Buffer, Encoder, GpuError};

/// Kernel file stem for the portable GDN / BD-GDN library (`genie.metallib`).
pub const BD_GDN_KERNEL_STEM: &str = "nn_gdn";

/// Bidirectional depthwise Conv1d + SiLU kernel (`[num_lanes * block_len, channels]`,
/// single contiguous `[num_lanes, 3, channels]` read-only `conv_state`).
pub const BD_GDN_CONV1D_SILU_F32_KERNEL: &str = "bd_gdn_conv1d_silu_f32";

/// Bidirectional depthwise Conv1d + SiLU kernel for `1..=8` concurrent lanes with
/// separate per-lane `[3, channels]` read-only `conv_state` buffers.
pub const BD_GDN_CONV1D_SILU_BATCHED8_F32_KERNEL: &str = "bd_gdn_conv1d_silu_batched8_f32";

/// Bidirectional GDN block-local softmax preview kernel (`[num_lanes, vh, dv, dk]`
/// read-only FP32 recurrent state `S_b`).
pub const BD_GDN_LOCAL_MEMORY_F32_KERNEL: &str = "bd_gdn_local_memory_f32";

/// Bidirectional GDN block-local softmax preview kernel for `1..=8` concurrent lanes
/// with separate per-lane `[vh, dv, dk]` read-only FP32 `S_b` buffers.
pub const BD_GDN_LOCAL_MEMORY_BATCHED8_F32_KERNEL: &str = "bd_gdn_local_memory_batched8_f32";

/// All BD-GDN preview entry points compiled from `nn_gdn.metal`.
pub const BD_GDN_KERNELS: &[&str] = &[
    BD_GDN_CONV1D_SILU_F32_KERNEL,
    BD_GDN_CONV1D_SILU_BATCHED8_F32_KERNEL,
    BD_GDN_LOCAL_MEMORY_F32_KERNEL,
    BD_GDN_LOCAL_MEMORY_BATCHED8_F32_KERNEL,
];

/// Maximum concurrent lanes supported by BD-GDN batched preview dispatches.
pub const MAX_BD_GDN_LANES: usize = 8;

/// Maximum block width (`block_len`) supported by BD-GDN preview dispatches.
pub const MAX_BD_GDN_BLOCK_TOKENS: usize = 32;

/// Maximum per-head key width (`key_dim`) supported by `bd_gdn_local_memory*`.
pub const MAX_BD_GDN_KEY_DIM: usize = 128;

/// Bit 0 in `BdGdnConv1dParams::weight_dtype_flags`: left causal weights are `f32` (else `bf16`).
pub const BD_GDN_CONV_FLAG_LEFT_F32: u32 = 1 << 0;

/// Bit 1 in `BdGdnConv1dParams::weight_dtype_flags`: right lookahead weights are `f32` (else `bf16`).
pub const BD_GDN_CONV_FLAG_RIGHT_F32: u32 = 1 << 1;

const BD_GDN_CONV_THREADS: usize = 256;
const BD_GDN_LOCAL_MEM_THREADS: usize = 128;
const BD_GDN_LOCAL_MEM_DV_TILE: usize = 16;

/// Kernel-list collector for callers registering BD-GDN preview pipelines at `Device::open`.
pub fn required_bd_gdn_kernels() -> Vec<&'static str> {
    BD_GDN_KERNELS.to_vec()
}

/// Element precision of a BD-GDN depthwise convolution weight buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BdGdnWeightDtype {
    /// Packed `bfloat16` (`u16`) weights.
    Bf16,
    /// `float32` weights.
    F32,
}

impl BdGdnWeightDtype {
    const fn elem_bytes(self) -> usize {
        match self {
            Self::Bf16 => size_of::<u16>(),
            Self::F32 => size_of::<f32>(),
        }
    }
}

metal_params! {
    /// Mirrors `struct BdGdnConv1dParams` in `crates/metal/kernels/nn_gdn.metal`.
    pub(crate) struct BdGdnConv1dParams {
        pub channels: u32,
        pub block_len: u32,
        pub num_lanes: u32,
        pub weight_dtype_flags: u32,
        pub lane_valid_masks: [u32; MAX_BD_GDN_LANES],
    }
}
const _: () = assert!(size_of::<BdGdnConv1dParams>() == 48);

metal_params! {
    /// Mirrors `struct BdGdnLocalMemoryParams` in `crates/metal/kernels/nn_gdn.metal`.
    pub(crate) struct BdGdnLocalMemoryParams {
        pub key_heads: u32,
        pub value_heads: u32,
        pub key_dim: u32,
        pub value_dim: u32,
        pub qkv_stride: u32,
        pub block_len: u32,
        pub num_lanes: u32,
        pub rms_eps: f32,
        pub reference_block_size: f32,
        pub pad0: u32,
        pub pad1: u32,
        pub pad2: u32,
        pub lane_valid_masks: [u32; MAX_BD_GDN_LANES],
    }
}
const _: () = assert!(size_of::<BdGdnLocalMemoryParams>() == 80);

/// Launch configuration and buffers for [`encode_bd_gdn_conv1d_silu`] and
/// [`encode_bd_gdn_conv1d_silu_batched`].
#[derive(Clone, Copy)]
pub struct BdGdnConv1dLaunch<'a> {
    /// Channel count (`2 * key_total + value_total`).
    pub channels: usize,
    /// Uniform padded block width per lane (`1..=MAX_BD_GDN_BLOCK_TOKENS`).
    pub block_len: usize,
    /// Per-lane validity bitmasks (`1..=MAX_BD_GDN_LANES`; bit `t` marks slot `t` valid).
    pub lane_valid_masks: &'a [u32],
    /// Precision of `conv_weight` (`[channels, 4]`).
    pub left_weight_dtype: BdGdnWeightDtype,
    /// Precision of `conv_right_weight` (`[channels, 3]`).
    pub right_weight_dtype: BdGdnWeightDtype,
    /// Input `[num_lanes * block_len, channels]` `f32`.
    pub x: &'a Buffer,
    /// Contiguous `[num_lanes, 3, channels]` `f32` read-only history (`Some` required for
    /// [`encode_bd_gdn_conv1d_silu`], ignored by [`encode_bd_gdn_conv1d_silu_batched`]).
    pub conv_state: Option<&'a Buffer>,
    /// Causal left depthwise weights `[channels, 4]` (`bf16` or `f32`).
    pub conv_weight: &'a Buffer,
    /// Bidirectional right lookahead weights `[channels, 3]` (`bf16` or `f32`).
    pub conv_right_weight: &'a Buffer,
    /// Output `[num_lanes * block_len, channels]` `f32` (must be disjoint from `x`).
    pub out: &'a Buffer,
}

/// Geometry and scalar hyperparameters for [`encode_bd_gdn_local_memory`] and
/// [`encode_bd_gdn_local_memory_batched`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BdGdnLocalMemoryShape {
    /// Number of key/query heads (`>= 1`).
    pub key_heads: usize,
    /// Number of value heads (must be a positive multiple of `key_heads`).
    pub value_heads: usize,
    /// Key/query head dimension (`1..=MAX_BD_GDN_KEY_DIM`).
    pub key_dim: usize,
    /// Value head dimension (`>= 1`).
    pub value_dim: usize,
    /// Inner stride of `qkv` in floats (`>= 2 * key_heads * key_dim + value_heads * value_dim`).
    pub qkv_stride: usize,
    /// Uniform padded block width per lane (`1..=MAX_BD_GDN_BLOCK_TOKENS`).
    pub block_len: usize,
    /// Unit-L2 normalization epsilon over sum of squares (e.g. `1e-6`).
    pub rms_eps: f32,
    /// Reference block size `B_ref` for length-corrected history logits (e.g. `32.0`).
    pub reference_block_size: f32,
}

/// Launch configuration and buffers for [`encode_bd_gdn_local_memory`] and
/// [`encode_bd_gdn_local_memory_batched`].
#[derive(Clone, Copy)]
pub struct BdGdnLocalMemoryLaunch<'a> {
    /// Head geometry and scalar constants.
    pub shape: BdGdnLocalMemoryShape,
    /// Per-lane validity bitmasks (`1..=MAX_BD_GDN_LANES`).
    pub lane_valid_masks: &'a [u32],
    /// Post-conv raw `qkv` `[num_lanes * block_len, qkv_stride]` `f32` (without `1/sqrt(key_dim)`).
    pub qkv: &'a Buffer,
    /// Contiguous `[num_lanes, value_heads, value_dim, key_dim]` `f32` read-only `S_b` state
    /// (`Some` required for [`encode_bd_gdn_local_memory`], ignored by batched variant).
    pub state: Option<&'a Buffer>,
    /// Per-head intra-block logit scale `[value_heads]` `f32`.
    pub logit_scale: &'a Buffer,
    /// Per-head history bucket bias `[value_heads]` `f32`.
    pub history_bias: &'a Buffer,
    /// Per-head history length slope `[value_heads]` `f32`.
    pub history_c: &'a Buffer,
    /// Output `[num_lanes * block_len, value_heads * value_dim]` `f32` (disjoint from `qkv`).
    pub out: &'a Buffer,
}

fn check_buf_bytes_aligned(
    label: &'static str,
    buf: &Buffer,
    needed_bytes: usize,
    align_bytes: usize,
) -> Result<(), GpuError> {
    if !buf.span_offset().is_multiple_of(align_bytes) {
        return Err(GpuError::Encode(format!(
            "{label} offset ({}) must be {align_bytes}-byte aligned",
            buf.span_offset()
        )));
    }
    if buf.len() < needed_bytes {
        return Err(GpuError::RangeOutOfBounds {
            offset: 0,
            len: needed_bytes,
            available: buf.len(),
        });
    }
    Ok(())
}

fn checked_mul_bytes(dims: &[usize], elem_bytes: usize, label: &str) -> Result<usize, GpuError> {
    let mut acc = elem_bytes;
    for &d in dims {
        acc = acc
            .checked_mul(d)
            .ok_or_else(|| GpuError::Encode(format!("{label} byte length overflow")))?;
    }
    Ok(acc)
}

fn pack_lane_masks(masks: &[u32], what: &str) -> Result<[u32; MAX_BD_GDN_LANES], GpuError> {
    if masks.is_empty() || masks.len() > MAX_BD_GDN_LANES {
        return Err(GpuError::Encode(format!(
            "{what} lane_valid_masks length {} must be in 1..={MAX_BD_GDN_LANES}",
            masks.len()
        )));
    }
    let mut out = [0u32; MAX_BD_GDN_LANES];
    out[..masks.len()].copy_from_slice(masks);
    Ok(out)
}

fn validate_conv_common(launch: &BdGdnConv1dLaunch<'_>) -> Result<BdGdnConv1dParams, GpuError> {
    if launch.channels == 0 || u32::try_from(launch.channels).is_err() {
        return Err(GpuError::Encode(format!(
            "bd_gdn_conv1d_silu invalid channels={}",
            launch.channels
        )));
    }
    if launch.block_len == 0 || launch.block_len > MAX_BD_GDN_BLOCK_TOKENS {
        return Err(GpuError::Encode(format!(
            "bd_gdn_conv1d_silu block_len {} must be in 1..={MAX_BD_GDN_BLOCK_TOKENS}",
            launch.block_len
        )));
    }
    let masks = pack_lane_masks(launch.lane_valid_masks, "bd_gdn_conv1d_silu")?;
    let num_lanes = launch.lane_valid_masks.len();

    ensure_disjoint_buffers(launch.x, "bd_gdn_conv1d.x", launch.out, "bd_gdn_conv1d.out")?;

    let io_bytes = checked_mul_bytes(
        &[num_lanes, launch.block_len, launch.channels],
        size_of::<f32>(),
        "bd_gdn_conv1d io",
    )?;
    check_buf_bytes_aligned("bd_gdn_conv1d.x", launch.x, io_bytes, size_of::<f32>())?;
    check_buf_bytes_aligned("bd_gdn_conv1d.out", launch.out, io_bytes, size_of::<f32>())?;

    let left_bytes = checked_mul_bytes(
        &[launch.channels, 4],
        launch.left_weight_dtype.elem_bytes(),
        "bd_gdn_conv1d conv_weight",
    )?;
    check_buf_bytes_aligned(
        "bd_gdn_conv1d.conv_weight",
        launch.conv_weight,
        left_bytes,
        launch.left_weight_dtype.elem_bytes(),
    )?;

    let right_bytes = checked_mul_bytes(
        &[launch.channels, 3],
        launch.right_weight_dtype.elem_bytes(),
        "bd_gdn_conv1d conv_right_weight",
    )?;
    check_buf_bytes_aligned(
        "bd_gdn_conv1d.conv_right_weight",
        launch.conv_right_weight,
        right_bytes,
        launch.right_weight_dtype.elem_bytes(),
    )?;

    let mut weight_dtype_flags = 0u32;
    if launch.left_weight_dtype == BdGdnWeightDtype::F32 {
        weight_dtype_flags |= BD_GDN_CONV_FLAG_LEFT_F32;
    }
    if launch.right_weight_dtype == BdGdnWeightDtype::F32 {
        weight_dtype_flags |= BD_GDN_CONV_FLAG_RIGHT_F32;
    }

    Ok(BdGdnConv1dParams {
        channels: launch.channels as u32,
        block_len: launch.block_len as u32,
        num_lanes: num_lanes as u32,
        weight_dtype_flags,
        lane_valid_masks: masks,
    })
}

/// Encode single-arena bidirectional depthwise Conv1d + SiLU (`bd_gdn_conv1d_silu_f32`).
///
/// Reads `conv_state` (`[num_lanes, 3, channels]` `f32`) strictly read-only.
pub fn encode_bd_gdn_conv1d_silu(
    encoder: &Encoder<'_>,
    launch: &BdGdnConv1dLaunch<'_>,
) -> Result<(), GpuError> {
    let params = validate_conv_common(launch)?;
    let conv_state = launch.conv_state.ok_or_else(|| {
        GpuError::Encode("bd_gdn_conv1d_silu requires launch.conv_state = Some(...)".to_owned())
    })?;
    let state_bytes = checked_mul_bytes(
        &[launch.lane_valid_masks.len(), 3, launch.channels],
        size_of::<f32>(),
        "bd_gdn_conv1d conv_state",
    )?;
    check_buf_bytes_aligned(
        "bd_gdn_conv1d.conv_state",
        conv_state,
        state_bytes,
        size_of::<f32>(),
    )?;

    encoder.bind(0, launch.x);
    encoder.bind(1, conv_state);
    encoder.bind(2, launch.conv_weight);
    encoder.bind(3, launch.conv_right_weight);
    encoder.bind(4, launch.out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        BD_GDN_CONV1D_SILU_F32_KERNEL,
        launch.channels.div_ceil(BD_GDN_CONV_THREADS),
        launch.block_len,
        launch.lane_valid_masks.len(),
        BD_GDN_CONV_THREADS,
    )
}

/// Encode `1..=8`-lane bidirectional depthwise Conv1d + SiLU with independent per-lane
/// read-only `[3, channels]` `conv_state` buffers (`bd_gdn_conv1d_silu_batched8_f32`).
pub fn encode_bd_gdn_conv1d_silu_batched(
    encoder: &Encoder<'_>,
    conv_states: &[&Buffer],
    launch: &BdGdnConv1dLaunch<'_>,
) -> Result<(), GpuError> {
    let params = validate_conv_common(launch)?;
    let num_lanes = launch.lane_valid_masks.len();
    if conv_states.len() != num_lanes {
        return Err(GpuError::Encode(format!(
            "bd_gdn_conv1d_silu_batched conv_states len {} != lane_valid_masks len {num_lanes}",
            conv_states.len()
        )));
    }
    let per_lane_bytes = checked_mul_bytes(
        &[3, launch.channels],
        size_of::<f32>(),
        "bd_gdn_conv1d_batched conv_state",
    )?;
    for (idx, &st) in conv_states.iter().enumerate() {
        check_buf_bytes_aligned(
            "bd_gdn_conv1d_batched.conv_state",
            st,
            per_lane_bytes,
            size_of::<f32>(),
        )
        .map_err(|e| GpuError::Encode(format!("lane {idx} conv_state invalid: {e}")))?;
    }

    encoder.bind(0, launch.x);
    for slot in 0..MAX_BD_GDN_LANES {
        let buf = conv_states.get(slot).copied().unwrap_or(conv_states[0]);
        encoder.bind(1 + slot, buf);
    }
    encoder.bind(9, launch.conv_weight);
    encoder.bind(10, launch.conv_right_weight);
    encoder.bind(11, launch.out);
    encoder.set_bytes(12, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        BD_GDN_CONV1D_SILU_BATCHED8_F32_KERNEL,
        launch.channels.div_ceil(BD_GDN_CONV_THREADS),
        launch.block_len,
        num_lanes,
        BD_GDN_CONV_THREADS,
    )
}

fn validate_local_memory_common(
    launch: &BdGdnLocalMemoryLaunch<'_>,
) -> Result<BdGdnLocalMemoryParams, GpuError> {
    let s = launch.shape;
    if s.key_heads == 0 || s.value_heads == 0 || !s.value_heads.is_multiple_of(s.key_heads) {
        return Err(GpuError::Encode(format!(
            "bd_gdn_local_memory invalid head counts key_heads={} value_heads={}",
            s.key_heads, s.value_heads
        )));
    }
    if s.key_dim == 0 || s.key_dim > MAX_BD_GDN_KEY_DIM {
        return Err(GpuError::Encode(format!(
            "bd_gdn_local_memory key_dim {} must be in 1..={MAX_BD_GDN_KEY_DIM}",
            s.key_dim
        )));
    }
    if s.value_dim == 0 || u32::try_from(s.value_dim).is_err() {
        return Err(GpuError::Encode(format!(
            "bd_gdn_local_memory invalid value_dim={}",
            s.value_dim
        )));
    }
    let key_total = s
        .key_heads
        .checked_mul(s.key_dim)
        .ok_or_else(|| GpuError::Encode("bd_gdn_local_memory key_total overflow".to_owned()))?;
    let value_total = s
        .value_heads
        .checked_mul(s.value_dim)
        .ok_or_else(|| GpuError::Encode("bd_gdn_local_memory value_total overflow".to_owned()))?;
    let min_qkv_stride = key_total
        .checked_mul(2)
        .and_then(|v| v.checked_add(value_total))
        .ok_or_else(|| GpuError::Encode("bd_gdn_local_memory qkv_stride overflow".to_owned()))?;
    if s.qkv_stride < min_qkv_stride || u32::try_from(s.qkv_stride).is_err() {
        return Err(GpuError::Encode(format!(
            "bd_gdn_local_memory qkv_stride {} must be >= {min_qkv_stride} and fit u32",
            s.qkv_stride
        )));
    }
    if s.block_len == 0 || s.block_len > MAX_BD_GDN_BLOCK_TOKENS {
        return Err(GpuError::Encode(format!(
            "bd_gdn_local_memory block_len {} must be in 1..={MAX_BD_GDN_BLOCK_TOKENS}",
            s.block_len
        )));
    }
    if !s.rms_eps.is_finite() || s.rms_eps <= 0.0 {
        return Err(GpuError::Encode(format!(
            "bd_gdn_local_memory rms_eps must be finite and > 0, got {}",
            s.rms_eps
        )));
    }
    if !s.reference_block_size.is_finite() || s.reference_block_size <= 0.0 {
        return Err(GpuError::Encode(format!(
            "bd_gdn_local_memory reference_block_size must be finite and > 0, got {}",
            s.reference_block_size
        )));
    }

    let masks = pack_lane_masks(launch.lane_valid_masks, "bd_gdn_local_memory")?;
    let num_lanes = launch.lane_valid_masks.len();
    ensure_disjoint_buffers(
        launch.qkv,
        "bd_gdn_local_memory.qkv",
        launch.out,
        "bd_gdn_local_memory.out",
    )?;

    let qkv_bytes = checked_mul_bytes(
        &[num_lanes, s.block_len, s.qkv_stride],
        size_of::<f32>(),
        "bd_gdn_local_memory qkv",
    )?;
    let out_bytes = checked_mul_bytes(
        &[num_lanes, s.block_len, value_total],
        size_of::<f32>(),
        "bd_gdn_local_memory out",
    )?;
    let head_bytes = checked_mul_bytes(
        &[s.value_heads],
        size_of::<f32>(),
        "bd_gdn_local_memory head",
    )?;

    check_buf_bytes_aligned(
        "bd_gdn_local_memory.qkv",
        launch.qkv,
        qkv_bytes,
        size_of::<f32>(),
    )?;
    check_buf_bytes_aligned(
        "bd_gdn_local_memory.out",
        launch.out,
        out_bytes,
        size_of::<f32>(),
    )?;
    check_buf_bytes_aligned(
        "bd_gdn_local_memory.logit_scale",
        launch.logit_scale,
        head_bytes,
        size_of::<f32>(),
    )?;
    check_buf_bytes_aligned(
        "bd_gdn_local_memory.history_bias",
        launch.history_bias,
        head_bytes,
        size_of::<f32>(),
    )?;
    check_buf_bytes_aligned(
        "bd_gdn_local_memory.history_c",
        launch.history_c,
        head_bytes,
        size_of::<f32>(),
    )?;

    Ok(BdGdnLocalMemoryParams {
        key_heads: s.key_heads as u32,
        value_heads: s.value_heads as u32,
        key_dim: s.key_dim as u32,
        value_dim: s.value_dim as u32,
        qkv_stride: s.qkv_stride as u32,
        block_len: s.block_len as u32,
        num_lanes: num_lanes as u32,
        rms_eps: s.rms_eps,
        reference_block_size: s.reference_block_size,
        pad0: 0,
        pad1: 0,
        pad2: 0,
        lane_valid_masks: masks,
    })
}

/// Encode single-arena bidirectional GDN block-local softmax preview (`bd_gdn_local_memory_f32`).
///
/// Consumes raw post-conv `qkv` (never pre-scaled by `1/sqrt(key_dim)`) and reads `state`
/// (`[num_lanes, value_heads, value_dim, key_dim]` `f32`) strictly read-only.
pub fn encode_bd_gdn_local_memory(
    encoder: &Encoder<'_>,
    launch: &BdGdnLocalMemoryLaunch<'_>,
) -> Result<(), GpuError> {
    let params = validate_local_memory_common(launch)?;
    let state = launch.state.ok_or_else(|| {
        GpuError::Encode("bd_gdn_local_memory requires launch.state = Some(...)".to_owned())
    })?;
    let s = launch.shape;
    let state_bytes = checked_mul_bytes(
        &[
            launch.lane_valid_masks.len(),
            s.value_heads,
            s.value_dim,
            s.key_dim,
        ],
        size_of::<f32>(),
        "bd_gdn_local_memory state",
    )?;
    check_buf_bytes_aligned(
        "bd_gdn_local_memory.state",
        state,
        state_bytes,
        size_of::<f32>(),
    )?;

    encoder.bind(0, launch.qkv);
    encoder.bind(1, state);
    encoder.bind(2, launch.logit_scale);
    encoder.bind(3, launch.history_bias);
    encoder.bind(4, launch.history_c);
    encoder.bind(5, launch.out);
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        BD_GDN_LOCAL_MEMORY_F32_KERNEL,
        s.value_heads,
        s.value_dim.div_ceil(BD_GDN_LOCAL_MEM_DV_TILE),
        launch.lane_valid_masks.len(),
        BD_GDN_LOCAL_MEM_THREADS,
    )
}

/// Encode `1..=8`-lane bidirectional GDN block-local softmax preview with independent per-lane
/// read-only `[value_heads, value_dim, key_dim]` `f32` recurrent states (`bd_gdn_local_memory_batched8_f32`).
pub fn encode_bd_gdn_local_memory_batched(
    encoder: &Encoder<'_>,
    ssm_states: &[&Buffer],
    launch: &BdGdnLocalMemoryLaunch<'_>,
) -> Result<(), GpuError> {
    let params = validate_local_memory_common(launch)?;
    let num_lanes = launch.lane_valid_masks.len();
    if ssm_states.len() != num_lanes {
        return Err(GpuError::Encode(format!(
            "bd_gdn_local_memory_batched ssm_states len {} != lane_valid_masks len {num_lanes}",
            ssm_states.len()
        )));
    }
    let s = launch.shape;
    let per_lane_bytes = checked_mul_bytes(
        &[s.value_heads, s.value_dim, s.key_dim],
        size_of::<f32>(),
        "bd_gdn_local_memory_batched state",
    )?;
    for (idx, &st) in ssm_states.iter().enumerate() {
        check_buf_bytes_aligned(
            "bd_gdn_local_memory_batched.state",
            st,
            per_lane_bytes,
            size_of::<f32>(),
        )
        .map_err(|e| GpuError::Encode(format!("lane {idx} ssm_state invalid: {e}")))?;
    }

    encoder.bind(0, launch.qkv);
    for slot in 0..MAX_BD_GDN_LANES {
        let buf = ssm_states.get(slot).copied().unwrap_or(ssm_states[0]);
        encoder.bind(1 + slot, buf);
    }
    encoder.bind(9, launch.logit_scale);
    encoder.bind(10, launch.history_bias);
    encoder.bind(11, launch.history_c);
    encoder.bind(12, launch.out);
    encoder.set_bytes(13, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        BD_GDN_LOCAL_MEMORY_BATCHED8_F32_KERNEL,
        s.value_heads,
        s.value_dim.div_ceil(BD_GDN_LOCAL_MEM_DV_TILE),
        num_lanes,
        BD_GDN_LOCAL_MEM_THREADS,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::Device;

    #[test]
    fn bd_gdn_params_match_expected_byte_sizes() {
        assert_eq!(size_of::<BdGdnConv1dParams>(), 48);
        assert_eq!(size_of::<BdGdnLocalMemoryParams>(), 80);
        let conv_p = BdGdnConv1dParams {
            channels: 16,
            block_len: 16,
            num_lanes: 1,
            weight_dtype_flags: 0,
            lane_valid_masks: [0xFFFF; MAX_BD_GDN_LANES],
        };
        assert_eq!(conv_p.as_bytes().len(), 48);
        let mem_p = BdGdnLocalMemoryParams {
            key_heads: 16,
            value_heads: 32,
            key_dim: 128,
            value_dim: 128,
            qkv_stride: 8192,
            block_len: 16,
            num_lanes: 1,
            rms_eps: 1e-6,
            reference_block_size: 32.0,
            pad0: 0,
            pad1: 0,
            pad2: 0,
            lane_valid_masks: [0xFFFF; MAX_BD_GDN_LANES],
        };
        assert_eq!(mem_p.as_bytes().len(), 80);
    }

    #[test]
    fn bd_gdn_wrappers_reject_invalid_shapes_aliasing_and_undersized_buffers() {
        let Ok(dev) = Device::open(&required_bd_gdn_kernels()) else {
            return;
        };
        let channels = 64usize;
        let block_len = 16usize;
        let x = dev.buffer(block_len * channels * size_of::<f32>()).unwrap();
        let out = dev.buffer(block_len * channels * size_of::<f32>()).unwrap();
        let conv_state = dev.buffer(3 * channels * size_of::<f32>()).unwrap();
        let conv_w = dev.buffer(channels * 4 * size_of::<u16>()).unwrap();
        let conv_rw = dev.buffer(channels * 3 * size_of::<f32>()).unwrap();
        let tiny = dev.buffer(8).unwrap();
        let masks_ok = [0xFFFFu32];
        let enc = dev.encode().unwrap();

        let base_conv = BdGdnConv1dLaunch {
            channels,
            block_len,
            lane_valid_masks: &masks_ok,
            left_weight_dtype: BdGdnWeightDtype::Bf16,
            right_weight_dtype: BdGdnWeightDtype::F32,
            x: &x,
            conv_state: Some(&conv_state),
            conv_weight: &conv_w,
            conv_right_weight: &conv_rw,
            out: &out,
        };

        // Invalid block_len (0, 33) and num_lanes (0, 9).
        assert!(encode_bd_gdn_conv1d_silu(
            &enc,
            &BdGdnConv1dLaunch {
                block_len: 0,
                ..base_conv
            }
        )
        .is_err());
        assert!(encode_bd_gdn_conv1d_silu(
            &enc,
            &BdGdnConv1dLaunch {
                block_len: 33,
                ..base_conv
            }
        )
        .is_err());
        assert!(encode_bd_gdn_conv1d_silu(
            &enc,
            &BdGdnConv1dLaunch {
                lane_valid_masks: &[],
                ..base_conv
            }
        )
        .is_err());
        assert!(encode_bd_gdn_conv1d_silu(
            &enc,
            &BdGdnConv1dLaunch {
                lane_valid_masks: &[0xFF; 9],
                ..base_conv
            }
        )
        .is_err());

        // Aliased x == out rejected.
        assert!(encode_bd_gdn_conv1d_silu(
            &enc,
            &BdGdnConv1dLaunch {
                out: &x,
                ..base_conv
            }
        )
        .is_err());

        // Undersized state rejected.
        assert!(matches!(
            encode_bd_gdn_conv1d_silu(
                &enc,
                &BdGdnConv1dLaunch {
                    conv_state: Some(&tiny),
                    ..base_conv
                }
            ),
            Err(GpuError::RangeOutOfBounds { .. })
        ));

        // Batched lane count mismatch rejected.
        assert!(
            encode_bd_gdn_conv1d_silu_batched(&enc, &[&conv_state, &conv_state], &base_conv)
                .is_err()
        );

        // Local memory invalid shapes & undersized buffers rejected.
        let kh = 2usize;
        let vh = 4usize;
        let dk = 32usize;
        let dv = 32usize;
        let qkv_stride = 2 * kh * dk + vh * dv;
        let qkv = dev
            .buffer(block_len * qkv_stride * size_of::<f32>())
            .unwrap();
        let state = dev.buffer(vh * dv * dk * size_of::<f32>()).unwrap();
        let head_buf = dev.buffer(vh * size_of::<f32>()).unwrap();
        let lm_out = dev.buffer(block_len * vh * dv * size_of::<f32>()).unwrap();
        let base_shape = BdGdnLocalMemoryShape {
            key_heads: kh,
            value_heads: vh,
            key_dim: dk,
            value_dim: dv,
            qkv_stride,
            block_len,
            rms_eps: 1e-6,
            reference_block_size: 32.0,
        };
        let base_lm = BdGdnLocalMemoryLaunch {
            shape: base_shape,
            lane_valid_masks: &masks_ok,
            qkv: &qkv,
            state: Some(&state),
            logit_scale: &head_buf,
            history_bias: &head_buf,
            history_c: &head_buf,
            out: &lm_out,
        };
        assert!(encode_bd_gdn_local_memory(
            &enc,
            &BdGdnLocalMemoryLaunch {
                shape: BdGdnLocalMemoryShape {
                    key_dim: 129,
                    ..base_shape
                },
                ..base_lm
            }
        )
        .is_err());
        assert!(encode_bd_gdn_local_memory(
            &enc,
            &BdGdnLocalMemoryLaunch {
                shape: BdGdnLocalMemoryShape {
                    block_len: 0,
                    ..base_shape
                },
                ..base_lm
            }
        )
        .is_err());
        assert!(encode_bd_gdn_local_memory(
            &enc,
            &BdGdnLocalMemoryLaunch {
                shape: BdGdnLocalMemoryShape {
                    qkv_stride: qkv_stride - 1,
                    ..base_shape
                },
                ..base_lm
            }
        )
        .is_err());
        assert!(matches!(
            encode_bd_gdn_local_memory(
                &enc,
                &BdGdnLocalMemoryLaunch {
                    state: Some(&tiny),
                    ..base_lm
                }
            ),
            Err(GpuError::RangeOutOfBounds { .. })
        ));
        assert!(encode_bd_gdn_local_memory_batched(&enc, &[&state, &state], &base_lm).is_err());
        drop(enc);

        // Verify PSOs compile and support required TG thread counts.
        for &kernel in &[
            BD_GDN_LOCAL_MEMORY_F32_KERNEL,
            BD_GDN_LOCAL_MEMORY_BATCHED8_F32_KERNEL,
        ] {
            let max_tg = dev
                .max_threads_per_threadgroup(kernel)
                .unwrap_or_else(|| panic!("missing PSO for {kernel}"));
            assert!(max_tg >= BD_GDN_LOCAL_MEM_THREADS);
        }
        for &kernel in &[
            BD_GDN_CONV1D_SILU_F32_KERNEL,
            BD_GDN_CONV1D_SILU_BATCHED8_F32_KERNEL,
        ] {
            let max_tg = dev
                .max_threads_per_threadgroup(kernel)
                .unwrap_or_else(|| panic!("missing PSO for {kernel}"));
            assert!(max_tg >= BD_GDN_CONV_THREADS);
        }
    }
}
