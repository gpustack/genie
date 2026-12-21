//! Host dispatch wrappers for model-agnostic sliding-window ring-KV cache
//! prep, hazard-free speculative tree compaction, Split-K online-softmax
//! decode/tree attention, Metal 3 `simdgroup_half8x8` FlashAttention-2 prefill
//! (`nn_swa_attn.metal`), and Apple10+ Metal 4 GQA-packed TensorOps SWA ring
//! attention (`nn_swa_attn_tensor.metal`).

#![forbid(unsafe_code)]

use std::mem::size_of;

use super::quant_tensor::ATTENTION_TENSOR_SPLIT_COMBINE_KERNEL;
use super::{Buffer, Encoder, GpuError};

// ---------------------------------------------------------------------------
// Kernel manifests
// ---------------------------------------------------------------------------

pub const SWA_ATTN_KERNEL_STEM: &str = "nn_swa_attn";
pub const KV_RMSNORM_UNIT_SCALE_ROPE_RING_F32_KERNEL: &str = "kv_rmsnorm_unit_scale_rope_ring_f32";
pub const KV_RMSNORM_UNIT_SCALE_ROPE_RING_BF16_KERNEL: &str =
    "kv_rmsnorm_unit_scale_rope_ring_bf16";
pub const KV_COMPACT_TREE_RING_F32_KERNEL: &str = "kv_compact_tree_ring_f32";
pub const KV_COMPACT_TREE_RING_BF16_KERNEL: &str = "kv_compact_tree_ring_bf16";
pub const SWA_RING_ATTN_F32_KERNEL: &str = "swa_ring_attn_f32";
pub const SWA_RING_ATTN_BF16_KERNEL: &str = "swa_ring_attn_bf16";
pub const SWA_RING_ATTN_TREE_F32_KERNEL: &str = "swa_ring_attn_tree_f32";
pub const SWA_RING_ATTN_TREE_BF16_KERNEL: &str = "swa_ring_attn_tree_bf16";
pub const SWA_RING_ATTN_PREFILL_MMA_HD128_F32_KERNEL: &str = "swa_ring_attn_prefill_mma_hd128_f32";
pub const SWA_RING_ATTN_PREFILL_MMA_HD128_BF16_KERNEL: &str =
    "swa_ring_attn_prefill_mma_hd128_bf16";

pub const SWA_ATTN_KERNELS: &[&str] = &[
    KV_RMSNORM_UNIT_SCALE_ROPE_RING_F32_KERNEL,
    KV_RMSNORM_UNIT_SCALE_ROPE_RING_BF16_KERNEL,
    KV_COMPACT_TREE_RING_F32_KERNEL,
    KV_COMPACT_TREE_RING_BF16_KERNEL,
    SWA_RING_ATTN_F32_KERNEL,
    SWA_RING_ATTN_BF16_KERNEL,
    SWA_RING_ATTN_TREE_F32_KERNEL,
    SWA_RING_ATTN_TREE_BF16_KERNEL,
    SWA_RING_ATTN_PREFILL_MMA_HD128_F32_KERNEL,
    SWA_RING_ATTN_PREFILL_MMA_HD128_BF16_KERNEL,
];

pub const SWA_ATTN_TENSOR_KERNEL_STEM: &str = "nn_swa_attn_tensor";
pub const SWA_RING_ATTN_TENSOR_HD128_BF16_KERNEL: &str = "swa_ring_attn_tensor_hd128_bf16";
pub const SWA_RING_ATTN_SPLIT_TENSOR_BQ16_HD128_BF16_KERNEL: &str =
    "swa_ring_attn_split_tensor_bq16_hd128_bf16";
pub const SWA_RING_ATTN_SPLIT_TENSOR_HD128_BF16_KERNEL: &str =
    "swa_ring_attn_split_tensor_hd128_bf16";
pub const SWA_RING_ATTN_TREE_TENSOR_HD128_BF16_KERNEL: &str =
    "swa_ring_attn_tree_tensor_hd128_bf16";
pub const SWA_RING_ATTN_TREE_SPLIT_TENSOR_HD128_BF16_KERNEL: &str =
    "swa_ring_attn_tree_split_tensor_hd128_bf16";
pub const SWA_RING_ATTN_SPLIT_COMBINE_F32_KERNEL: &str = "swa_ring_attn_split_combine_f32";
pub const SWA_RING_ATTN_SPLIT_COMBINE_TO_F16_KERNEL: &str = "swa_ring_attn_split_combine_to_f16";

pub const SWA_ATTN_TENSOR_KERNELS: &[&str] = &[
    SWA_RING_ATTN_TENSOR_HD128_BF16_KERNEL,
    SWA_RING_ATTN_SPLIT_TENSOR_BQ16_HD128_BF16_KERNEL,
    SWA_RING_ATTN_SPLIT_TENSOR_HD128_BF16_KERNEL,
    SWA_RING_ATTN_TREE_TENSOR_HD128_BF16_KERNEL,
    SWA_RING_ATTN_TREE_SPLIT_TENSOR_HD128_BF16_KERNEL,
    SWA_RING_ATTN_SPLIT_COMBINE_F32_KERNEL,
    SWA_RING_ATTN_SPLIT_COMBINE_TO_F16_KERNEL,
];

/// Maximum Split-KV partitions supported by the warp fast path in
/// `swa_ring_attn_split_combine_{f32,to_f16}` (`sh_w[128]`).
pub const SWA_RING_MAX_SPLITS: usize = 128;

/// Hardware wave capacity (threadgroups) for `BQ = 64`, `HD = 128`, `Bf16`
/// SWA TensorOps kernels (`3` TGs/core at `10.52 KiB` static SRAM × `40` cores
/// on Apple10).
pub const SWA_RING_TENSOR_WAVE_TGS: usize = 120;

/// Compute the wave-geometry-derived Split-KV count for
/// [`SWA_RING_ATTN_TREE_SPLIT_TENSOR_HD128_BF16_KERNEL`].
///
/// Returns `None` when `base_tgs * tiles < SWA_RING_TENSOR_WAVE_TGS` (single-pass
/// `swa_ring_attn_tree_bf16` wins on L2-resident short windows) or when
/// `base_tgs >= SWA_RING_TENSOR_WAVE_TGS` / `tiles < 2` / `max_splits < 2`.
pub fn swa_ring_tensor_tree_split_plan(
    num_q_heads: usize,
    num_kv_heads: usize,
    tokens: usize,
    start_pos: usize,
    window_size: usize,
    max_splits: usize,
) -> Option<usize> {
    if num_kv_heads == 0
        || num_q_heads == 0
        || !num_q_heads.is_multiple_of(num_kv_heads)
        || tokens == 0
        || window_size == 0
        || max_splits < 2
    {
        return None;
    }
    let retained_kv = start_pos.min(window_size);
    let tiles = retained_kv.div_ceil(32);
    if tiles < 2 {
        return None;
    }
    let gqa = num_q_heads / num_kv_heads;
    let base_tgs = (tokens * gqa).div_ceil(64) * num_kv_heads;
    if base_tgs == 0
        || base_tgs >= SWA_RING_TENSOR_WAVE_TGS
        || base_tgs.saturating_mul(tiles) < SWA_RING_TENSOR_WAVE_TGS
    {
        return None;
    }
    let max_eff = max_splits.min(SWA_RING_MAX_SPLITS).min(tiles);
    let target_splits = (SWA_RING_TENSOR_WAVE_TGS / base_tgs).clamp(2, max_eff);
    let split_kv_tiles = tiles.div_ceil(target_splits).max(1);
    let eff_splits = tiles.div_ceil(split_kv_tiles);
    (eff_splits >= 2).then_some(eff_splits)
}

/// Compute the wave-geometry-derived Split-KV count for causal
/// [`SWA_RING_ATTN_SPLIT_TENSOR_HD128_BF16_KERNEL`].
pub fn swa_ring_tensor_causal_split_plan(
    num_q_heads: usize,
    num_kv_heads: usize,
    tokens: usize,
    start_pos: usize,
    window_size: usize,
    max_splits: usize,
) -> Option<usize> {
    let retained_kv = (start_pos + tokens).min(window_size);
    let tiles = retained_kv.div_ceil(32);
    if num_kv_heads == 0
        || num_q_heads == 0
        || !num_q_heads.is_multiple_of(num_kv_heads)
        || tokens == 0
        || window_size == 0
        || tiles < 2
        || max_splits < 2
    {
        return None;
    }
    let gqa = num_q_heads / num_kv_heads;
    let base_tgs = (tokens * gqa).div_ceil(64) * num_kv_heads;
    if base_tgs == 0
        || base_tgs >= SWA_RING_TENSOR_WAVE_TGS
        || base_tgs.saturating_mul(tiles) < SWA_RING_TENSOR_WAVE_TGS
    {
        return None;
    }
    let max_eff = max_splits.min(SWA_RING_MAX_SPLITS).min(tiles);
    let target_splits = (SWA_RING_TENSOR_WAVE_TGS / base_tgs).clamp(2, max_eff);
    let split_kv_tiles = tiles.div_ceil(target_splits).max(1);
    let eff_splits = tiles.div_ceil(split_kv_tiles);
    (eff_splits >= 2).then_some(eff_splits)
}

/// Return all portable Metal 3 + optional Apple10+ Metal 4 SWA ring kernels.
///
/// (`Device::open` skips `SWA_ATTN_TENSOR_KERNELS` automatically on non-Apple10 / Metal 3 hosts.)
pub fn required_swa_attn_kernels() -> Vec<&'static str> {
    let mut out = Vec::with_capacity(SWA_ATTN_KERNELS.len() + SWA_ATTN_TENSOR_KERNELS.len() + 1);
    out.extend_from_slice(SWA_ATTN_KERNELS);
    out.extend_from_slice(SWA_ATTN_TENSOR_KERNELS);
    out.push(ATTENTION_TENSOR_SPLIT_COMBINE_KERNEL);
    out
}

/// Element format of an SWA ring KV buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwaRingDtype {
    F32,
    Bf16,
}

impl SwaRingDtype {
    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => size_of::<f32>(),
            Self::Bf16 => size_of::<u16>(),
        }
    }
}

/// Flags shared with `nn_swa_attn.metal`.
pub const SWA_RING_FLAG_ROUND_BF16: u32 = 1 << 0;
pub const SWA_RING_FLAG_USE_DEPTHS: u32 = 1 << 1;

// ---------------------------------------------------------------------------
// 1:1 #[repr(C)] constant-buffer structs
// ---------------------------------------------------------------------------

metal_params! {
    /// Mirrors `struct SwaRingKvPrepParams` in `crates/metal/kernels/nn_swa_attn.metal`.
    pub struct SwaRingKvPrepParams {
        pub num_kv_heads: u32,
        pub head_dim: u32,
        pub rotary_dim: u32,
        pub tokens: u32,
        pub k_src_row_stride: u32,
        pub v_src_row_stride: u32,
        pub start_pos: u32,
        pub ring_capacity: u32,
        pub eps: f32,
        pub k_scale: f32,
        pub rope_theta: f32,
        pub flags: u32,
    }
}
const _: () = assert!(size_of::<SwaRingKvPrepParams>() == 12 * size_of::<u32>());

metal_params! {
    /// Mirrors `struct SwaRingCompactTreeParams` in `crates/metal/kernels/nn_swa_attn.metal`.
    pub struct SwaRingCompactTreeParams {
        pub num_kv_heads: u32,
        pub head_dim: u32,
        pub base_len: u32,
        pub ring_capacity: u32,
        pub kept_count: u32,
        pub reserved0: u32,
        pub reserved1: u32,
        pub reserved2: u32,
        pub kept_indices: [u32; 16],
    }
}
const _: () = assert!(size_of::<SwaRingCompactTreeParams>() == 24 * size_of::<u32>());

metal_params! {
    /// Mirrors `struct SwaRingAttnParams` in `nn_swa_attn*.metal`.
    pub struct SwaRingAttnParams {
        pub num_q_heads: u32,
        pub num_kv_heads: u32,
        pub head_dim: u32,
        pub tokens: u32,
        pub start_pos: u32,
        pub window_size: u32,
        pub ring_capacity: u32,
        pub q_row_stride: u32,
        pub gate_row_stride: u32,
        pub out_row_stride: u32,
        pub scale: f32,
        pub has_gate: u32,
        pub split_kv_tiles: u32,
        pub split_count: u32,
        pub reserved0: u32,
        pub reserved1: u32,
    }
}
const _: () = assert!(size_of::<SwaRingAttnParams>() == 16 * size_of::<u32>());

metal_params! {
    /// Mirrors `struct SwaRingTreeAttnParams` in `nn_swa_attn*.metal`.
    pub struct SwaRingTreeAttnParams {
        pub num_q_heads: u32,
        pub num_kv_heads: u32,
        pub head_dim: u32,
        pub tokens: u32,
        pub start_pos: u32,
        pub window_size: u32,
        pub ring_capacity: u32,
        pub q_row_stride: u32,
        pub gate_row_stride: u32,
        pub out_row_stride: u32,
        pub scale: f32,
        pub has_gate: u32,
    }
}
const _: () = assert!(size_of::<SwaRingTreeAttnParams>() == 12 * size_of::<u32>());

metal_params! {
    /// Mirrors `struct SwaRingTreeMasksParams` in `nn_swa_attn*.metal`
    /// (`128` bytes, matching `Encoder::set_bytes`'s `WIDE_SLOT` ceiling).
    pub struct SwaRingTreeMasksParams {
        pub depths: [u32; 16],
        pub anc_masks: [u32; 16],
    }
}
const _: () = assert!(size_of::<SwaRingTreeMasksParams>() == 32 * size_of::<u32>());

metal_params! {
    /// Mirrors `struct SwaRingSplitCombineParams` in `crates/metal/kernels/nn_swa_attn_tensor.metal`.
    pub struct SwaRingSplitCombineParams {
        pub tokens: u32,
        pub num_q_heads: u32,
        pub head_dim: u32,
        pub splits: u32,
        pub gate_row_stride: u32,
        pub out_row_stride: u32,
        pub has_gate: u32,
        pub reserved0: u32,
    }
}
const _: () = assert!(size_of::<SwaRingSplitCombineParams>() == size_of::<[u32; 8]>());

metal_params! {
    /// Mirrors `struct TensorPrefillPagedAttnParams` in `nn_quant_tensor.metal` for
    /// reusing `attention_tensor_split_combine` directly on SWA `bq16` split partials.
    struct SwaSplitCombineParams {
        slot_bytes: u64,
        k_offset: u32,
        k_scale_offset: u32,
        v_offset: u32,
        v_scale_offset: u32,
        page_size: u32,
        tokens: u32,
        qheads: u32,
        kheads: u32,
        head_dim: u32,
        offset: u32,
        splits: u32,
        chunk: u32,
        scale: f32,
        pad: u32,
    }
}
const _: () = assert!(size_of::<SwaSplitCombineParams>() == 16 * size_of::<u32>());

// ---------------------------------------------------------------------------
// Launch descriptors & validation helpers
// ---------------------------------------------------------------------------

/// Arguments for [`encode_kv_rmsnorm_unit_scale_rope_ring`].
#[derive(Clone, Copy, Debug)]
pub struct SwaRingKvPrepArgs {
    pub dtype: SwaRingDtype,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub tokens: usize,
    pub k_src_row_stride: usize,
    pub v_src_row_stride: usize,
    pub start_pos: usize,
    pub ring_capacity: usize,
    pub eps: f32,
    pub k_scale: f32,
    pub rope_theta: f32,
    pub round_bf16: bool,
}

/// Arguments for [`encode_swa_ring_attn`], [`encode_swa_ring_attn_prefill_mma_hd128`],
/// [`encode_swa_ring_attn_tensor_hd128_bf16`], and [`encode_swa_ring_attn_split_tensor_bq16_hd128_bf16`].
#[derive(Clone, Copy, Debug)]
pub struct SwaRingAttnArgs {
    pub dtype: SwaRingDtype,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub tokens: usize,
    pub start_pos: usize,
    pub window_size: usize,
    pub ring_capacity: usize,
    pub q_row_stride: usize,
    pub gate_row_stride: usize,
    pub out_row_stride: usize,
    pub scale: f32,
}

/// Arguments for [`encode_swa_ring_attn_tree`] and [`encode_swa_ring_attn_tree_tensor_hd128_bf16`].
#[derive(Clone, Copy, Debug)]
pub struct SwaRingTreeAttnArgs<'a> {
    pub dtype: SwaRingDtype,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub tokens: usize,
    pub start_pos: usize,
    pub window_size: usize,
    pub ring_capacity: usize,
    pub q_row_stride: usize,
    pub gate_row_stride: usize,
    pub out_row_stride: usize,
    pub scale: f32,
    pub depths: &'a [u32],
    pub anc_masks: &'a [u32],
}

fn check_bytes(buf: &Buffer, need: usize, name: &str) -> Result<(), GpuError> {
    if buf.len() < need {
        return Err(GpuError::Encode(format!(
            "{name} buffer too small ({} < {need} bytes)",
            buf.len()
        )));
    }
    Ok(())
}

/// Enforce non-clobbering ring capacity for a multi-token prefill chunk written
/// into the ring in one shot before attention runs.
fn validate_ring_chunk(args: &SwaRingAttnArgs) -> Result<(), GpuError> {
    if args.window_size == 0 || args.ring_capacity < args.window_size {
        return Err(GpuError::Encode(format!(
            "invalid SWA ring geometry: ring_capacity={} < window_size={}",
            args.ring_capacity, args.window_size
        )));
    }
    if args.num_kv_heads == 0
        || args.num_q_heads == 0
        || !args.num_q_heads.is_multiple_of(args.num_kv_heads)
    {
        return Err(GpuError::Encode(format!(
            "invalid GQA geometry: num_q_heads={}, num_kv_heads={}",
            args.num_q_heads, args.num_kv_heads
        )));
    }
    if args.head_dim == 0 || args.head_dim > 256 {
        return Err(GpuError::Encode(format!(
            "invalid head_dim={} (expected 1..=256)",
            args.head_dim
        )));
    }
    let max_non_clobber = if args.start_pos == 0 {
        args.ring_capacity
    } else {
        args.ring_capacity
            .saturating_sub(args.window_size.saturating_sub(1))
            .max(1)
    };
    if args.tokens > max_non_clobber {
        return Err(GpuError::Encode(format!(
            "SWA chunk tokens={} exceeds non-clobbering ring capacity bound {max_non_clobber} (start_pos={}, window={}, ring_capacity={})",
            args.tokens, args.start_pos, args.window_size, args.ring_capacity
        )));
    }
    Ok(())
}

fn validate_attn_buffers(
    args: &SwaRingAttnArgs,
    q: &Buffer,
    k_ring: &Buffer,
    v_ring: &Buffer,
    gate: Option<&Buffer>,
    out: &Buffer,
) -> Result<(), GpuError> {
    let q_min_stride = args.num_q_heads * args.head_dim;
    if args.q_row_stride < q_min_stride || args.out_row_stride < q_min_stride {
        return Err(GpuError::Encode(format!(
            "q/out row stride must be >= num_q_heads * head_dim ({q_min_stride})"
        )));
    }
    if args.head_dim == 128
        && (!args.q_row_stride.is_multiple_of(4) || !args.out_row_stride.is_multiple_of(4))
    {
        return Err(GpuError::Encode(format!(
            "head_dim == 128 requires 4-float aligned q_row_stride ({}) and out_row_stride ({})",
            args.q_row_stride, args.out_row_stride
        )));
    }
    check_bytes(q, args.tokens * args.q_row_stride * size_of::<f32>(), "q")?;
    let ring_bytes =
        args.ring_capacity * args.num_kv_heads * args.head_dim * args.dtype.elem_bytes();
    check_bytes(k_ring, ring_bytes, "k_ring")?;
    check_bytes(v_ring, ring_bytes, "v_ring")?;
    if let Some(g) = gate {
        if args.gate_row_stride < q_min_stride {
            return Err(GpuError::Encode(format!(
                "gate_row_stride {} < {q_min_stride}",
                args.gate_row_stride
            )));
        }
        if args.head_dim == 128 && !args.gate_row_stride.is_multiple_of(4) {
            return Err(GpuError::Encode(format!(
                "head_dim == 128 requires 4-float aligned gate_row_stride (got {})",
                args.gate_row_stride
            )));
        }
        check_bytes(
            g,
            args.tokens * args.gate_row_stride * size_of::<f32>(),
            "gate",
        )?;
    }
    check_bytes(
        out,
        args.tokens * args.out_row_stride * size_of::<f32>(),
        "out",
    )?;
    Ok(())
}

fn make_attn_params(
    args: &SwaRingAttnArgs,
    has_gate: bool,
    split_kv_tiles: u32,
    split_count: u32,
) -> SwaRingAttnParams {
    SwaRingAttnParams {
        num_q_heads: args.num_q_heads as u32,
        num_kv_heads: args.num_kv_heads as u32,
        head_dim: args.head_dim as u32,
        tokens: args.tokens as u32,
        start_pos: args.start_pos as u32,
        window_size: args.window_size as u32,
        ring_capacity: args.ring_capacity as u32,
        q_row_stride: args.q_row_stride as u32,
        gate_row_stride: args.gate_row_stride as u32,
        out_row_stride: args.out_row_stride as u32,
        scale: args.scale,
        has_gate: u32::from(has_gate),
        split_kv_tiles,
        split_count,
        reserved0: 0,
        reserved1: 0,
    }
}

// ---------------------------------------------------------------------------
// Encoder wrappers
// ---------------------------------------------------------------------------

/// Dispatch fused weightless per-head FP32 K RMSNorm + `k_scale` + optional BF16
/// rounding + NeoX RoPE/NoPE and V ring buffer write (`slot = (start_pos + t) % ring_capacity`).
pub fn encode_kv_rmsnorm_unit_scale_rope_ring(
    encoder: &Encoder<'_>,
    k_src: &Buffer,
    v_src: &Buffer,
    k_ring: &Buffer,
    v_ring: &Buffer,
    depths: Option<&Buffer>,
    args: SwaRingKvPrepArgs,
) -> Result<(), GpuError> {
    if args.tokens == 0 || args.num_kv_heads == 0 {
        return Ok(());
    }
    if args.head_dim == 0 || args.head_dim > 256 || !args.head_dim.is_multiple_of(32) {
        return Err(GpuError::Encode(format!(
            "kv_rmsnorm_unit_scale_rope_ring requires head_dim multiple of 32 in 32..=256 (got {})",
            args.head_dim
        )));
    }
    if args.rotary_dim > args.head_dim || !args.rotary_dim.is_multiple_of(2) {
        return Err(GpuError::Encode(format!(
            "kv_rmsnorm_unit_scale_rope_ring requires even rotary_dim <= head_dim (got {}/{})",
            args.rotary_dim, args.head_dim
        )));
    }
    if args.ring_capacity == 0 {
        return Err(GpuError::Encode("ring_capacity must be > 0".into()));
    }
    let min_stride = args.num_kv_heads * args.head_dim;
    if args.k_src_row_stride < min_stride || args.v_src_row_stride < min_stride {
        return Err(GpuError::Encode(format!(
            "k/v source stride must be >= num_kv_heads * head_dim ({min_stride})"
        )));
    }
    check_bytes(
        k_src,
        args.tokens * args.k_src_row_stride * size_of::<f32>(),
        "k_src",
    )?;
    check_bytes(
        v_src,
        args.tokens * args.v_src_row_stride * size_of::<f32>(),
        "v_src",
    )?;
    let ring_bytes =
        args.ring_capacity * args.num_kv_heads * args.head_dim * args.dtype.elem_bytes();
    check_bytes(k_ring, ring_bytes, "k_ring")?;
    check_bytes(v_ring, ring_bytes, "v_ring")?;
    let mut flags = 0u32;
    if args.round_bf16 {
        flags |= SWA_RING_FLAG_ROUND_BF16;
    }
    if let Some(d) = depths {
        check_bytes(d, args.tokens * size_of::<u32>(), "depths")?;
        flags |= SWA_RING_FLAG_USE_DEPTHS;
    }
    let params = SwaRingKvPrepParams {
        num_kv_heads: args.num_kv_heads as u32,
        head_dim: args.head_dim as u32,
        rotary_dim: args.rotary_dim as u32,
        tokens: args.tokens as u32,
        k_src_row_stride: args.k_src_row_stride as u32,
        v_src_row_stride: args.v_src_row_stride as u32,
        start_pos: args.start_pos as u32,
        ring_capacity: args.ring_capacity as u32,
        eps: args.eps,
        k_scale: args.k_scale,
        rope_theta: args.rope_theta,
        flags,
    };
    let kernel = match args.dtype {
        SwaRingDtype::F32 => KV_RMSNORM_UNIT_SCALE_ROPE_RING_F32_KERNEL,
        SwaRingDtype::Bf16 => KV_RMSNORM_UNIT_SCALE_ROPE_RING_BF16_KERNEL,
    };
    encoder.bind(0, k_src);
    encoder.bind(1, v_src);
    encoder.bind(2, k_ring);
    encoder.bind(3, v_ring);
    encoder.bind(4, depths.unwrap_or(k_src));
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(
        kernel,
        args.num_kv_heads,
        args.tokens,
        super::SIMDGROUP_WIDTH,
    )
}

/// Dispatch hazard-free in-place speculative tree compaction across ring wraparound.
#[allow(clippy::too_many_arguments)]
pub fn encode_kv_compact_tree_ring(
    encoder: &Encoder<'_>,
    dtype: SwaRingDtype,
    k_ring: &Buffer,
    v_ring: &Buffer,
    num_kv_heads: usize,
    head_dim: usize,
    base_len: usize,
    ring_capacity: usize,
    kept_indices: &[u32],
) -> Result<(), GpuError> {
    if kept_indices.is_empty() || num_kv_heads == 0 {
        return Ok(());
    }
    if kept_indices.len() > 16 {
        return Err(GpuError::Encode(format!(
            "kv_compact_tree_ring supports at most 16 kept indices (got {})",
            kept_indices.len()
        )));
    }
    if head_dim == 0 || head_dim > 256 || ring_capacity == 0 {
        return Err(GpuError::Encode(
            "kv_compact_tree_ring requires head_dim in 1..=256 and ring_capacity > 0".into(),
        ));
    }
    let ring_bytes = ring_capacity * num_kv_heads * head_dim * dtype.elem_bytes();
    check_bytes(k_ring, ring_bytes, "k_ring")?;
    check_bytes(v_ring, ring_bytes, "v_ring")?;
    let mut indices = [0u32; 16];
    indices[..kept_indices.len()].copy_from_slice(kept_indices);
    let params = SwaRingCompactTreeParams {
        num_kv_heads: num_kv_heads as u32,
        head_dim: head_dim as u32,
        base_len: base_len as u32,
        ring_capacity: ring_capacity as u32,
        kept_count: kept_indices.len() as u32,
        reserved0: 0,
        reserved1: 0,
        reserved2: 0,
        kept_indices: indices,
    };
    let kernel = match dtype {
        SwaRingDtype::F32 => KV_COMPACT_TREE_RING_F32_KERNEL,
        SwaRingDtype::Bf16 => KV_COMPACT_TREE_RING_BF16_KERNEL,
    };
    let mut threads = 32usize;
    while threads < head_dim && threads < 256 {
        threads *= 2;
    }
    encoder.bind(0, k_ring);
    encoder.bind(1, v_ring);
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch_threadgroups(kernel, num_kv_heads, 1, threads.min(256))
}

/// Dispatch the portable 8-simdgroup Split-K online-softmax causal SWA ring attention kernel.
pub fn encode_swa_ring_attn(
    encoder: &Encoder<'_>,
    q: &Buffer,
    k_ring: &Buffer,
    v_ring: &Buffer,
    gate: Option<&Buffer>,
    out: &Buffer,
    args: SwaRingAttnArgs,
) -> Result<(), GpuError> {
    if args.tokens == 0 || args.num_q_heads == 0 {
        return Ok(());
    }
    validate_ring_chunk(&args)?;
    validate_attn_buffers(&args, q, k_ring, v_ring, gate, out)?;
    let params = make_attn_params(&args, gate.is_some(), 0, 1);
    let kernel = match args.dtype {
        SwaRingDtype::F32 => SWA_RING_ATTN_F32_KERNEL,
        SwaRingDtype::Bf16 => SWA_RING_ATTN_BF16_KERNEL,
    };
    encoder.bind(0, q);
    encoder.bind(1, k_ring);
    encoder.bind(2, v_ring);
    encoder.bind(3, gate.unwrap_or(out));
    encoder.bind(4, out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(
        kernel,
        args.num_q_heads,
        args.tokens,
        8 * super::SIMDGROUP_WIDTH,
    )
}

/// Dispatch the Metal 3 `simdgroup_half8x8` `O(window_size)` FlashAttention-2 prefill kernel (`head_dim == 128`).
pub fn encode_swa_ring_attn_prefill_mma_hd128(
    encoder: &Encoder<'_>,
    q: &Buffer,
    k_ring: &Buffer,
    v_ring: &Buffer,
    gate: Option<&Buffer>,
    out: &Buffer,
    args: SwaRingAttnArgs,
) -> Result<(), GpuError> {
    if args.tokens == 0 || args.num_q_heads == 0 {
        return Ok(());
    }
    if args.head_dim != 128 {
        return Err(GpuError::Encode(format!(
            "swa_ring_attn_prefill_mma_hd128 requires head_dim == 128 (got {})",
            args.head_dim
        )));
    }
    validate_ring_chunk(&args)?;
    validate_attn_buffers(&args, q, k_ring, v_ring, gate, out)?;
    let params = make_attn_params(&args, gate.is_some(), 0, 1);
    let kernel = match args.dtype {
        SwaRingDtype::F32 => SWA_RING_ATTN_PREFILL_MMA_HD128_F32_KERNEL,
        SwaRingDtype::Bf16 => SWA_RING_ATTN_PREFILL_MMA_HD128_BF16_KERNEL,
    };
    let q_blocks = args.tokens.div_ceil(32);
    encoder.bind(0, q);
    encoder.bind(1, k_ring);
    encoder.bind(2, v_ring);
    encoder.bind(3, gate.unwrap_or(out));
    encoder.bind(4, out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(
        kernel,
        q_blocks,
        args.num_q_heads,
        4 * super::SIMDGROUP_WIDTH,
    )
}

/// Dispatch the portable 8-simdgroup Split-K speculative tree-masked SWA ring attention kernel.
pub fn encode_swa_ring_attn_tree(
    encoder: &Encoder<'_>,
    q: &Buffer,
    k_ring: &Buffer,
    v_ring: &Buffer,
    gate: Option<&Buffer>,
    out: &Buffer,
    args: SwaRingTreeAttnArgs<'_>,
) -> Result<(), GpuError> {
    if args.tokens == 0 || args.num_q_heads == 0 {
        return Ok(());
    }
    if args.tokens > 16 || args.depths.len() < args.tokens || args.anc_masks.len() < args.tokens {
        return Err(GpuError::Encode(
            "swa_ring_attn_tree requires 1..=16 tokens with matching depths and anc_masks".into(),
        ));
    }
    let base_args = SwaRingAttnArgs {
        dtype: args.dtype,
        num_q_heads: args.num_q_heads,
        num_kv_heads: args.num_kv_heads,
        head_dim: args.head_dim,
        tokens: args.tokens,
        start_pos: args.start_pos,
        window_size: args.window_size,
        ring_capacity: args.ring_capacity,
        q_row_stride: args.q_row_stride,
        gate_row_stride: args.gate_row_stride,
        out_row_stride: args.out_row_stride,
        scale: args.scale,
    };
    validate_ring_chunk(&base_args)?;
    validate_attn_buffers(&base_args, q, k_ring, v_ring, gate, out)?;
    let mut depths = [0u32; 16];
    let mut anc_masks = [0u32; 16];
    depths[..args.tokens].copy_from_slice(&args.depths[..args.tokens]);
    anc_masks[..args.tokens].copy_from_slice(&args.anc_masks[..args.tokens]);
    let params = SwaRingTreeAttnParams {
        num_q_heads: args.num_q_heads as u32,
        num_kv_heads: args.num_kv_heads as u32,
        head_dim: args.head_dim as u32,
        tokens: args.tokens as u32,
        start_pos: args.start_pos as u32,
        window_size: args.window_size as u32,
        ring_capacity: args.ring_capacity as u32,
        q_row_stride: args.q_row_stride as u32,
        gate_row_stride: args.gate_row_stride as u32,
        out_row_stride: args.out_row_stride as u32,
        scale: args.scale,
        has_gate: u32::from(gate.is_some()),
    };
    let masks = SwaRingTreeMasksParams { depths, anc_masks };
    let kernel = match args.dtype {
        SwaRingDtype::F32 => SWA_RING_ATTN_TREE_F32_KERNEL,
        SwaRingDtype::Bf16 => SWA_RING_ATTN_TREE_BF16_KERNEL,
    };
    encoder.bind(0, q);
    encoder.bind(1, k_ring);
    encoder.bind(2, v_ring);
    encoder.bind(3, gate.unwrap_or(out));
    encoder.bind(4, out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.set_bytes(6, masks.as_bytes());
    encoder.dispatch_threadgroups(
        kernel,
        args.num_q_heads,
        args.tokens,
        8 * super::SIMDGROUP_WIDTH,
    )
}

/// Dispatch the Apple10+ Metal 4 GQA-packed SWA ring TensorOps kernel (`head_dim == 128`, `Bf16`).
pub fn encode_swa_ring_attn_tensor_hd128_bf16(
    encoder: &Encoder<'_>,
    q: &Buffer,
    k_ring: &Buffer,
    v_ring: &Buffer,
    gate: Option<&Buffer>,
    out: &Buffer,
    args: SwaRingAttnArgs,
) -> Result<(), GpuError> {
    if args.tokens == 0 || args.num_q_heads == 0 {
        return Ok(());
    }
    if !encoder.supports_swa_attn_tensor() {
        return Err(GpuError::Encode(
            "swa_ring_attn_tensor_hd128_bf16 requires Apple10+ Metal 4 tensor support".into(),
        ));
    }
    if args.dtype != SwaRingDtype::Bf16 || args.head_dim != 128 {
        return Err(GpuError::Encode(
            "swa_ring_attn_tensor_hd128_bf16 requires Bf16 ring buffers and head_dim == 128".into(),
        ));
    }
    validate_ring_chunk(&args)?;
    validate_attn_buffers(&args, q, k_ring, v_ring, gate, out)?;
    let heads_per_kv = args.num_q_heads / args.num_kv_heads;
    let q_blocks = (args.tokens * heads_per_kv).div_ceil(64);
    let params = make_attn_params(&args, gate.is_some(), 0, 1);
    encoder.bind(0, q);
    encoder.bind(1, k_ring);
    encoder.bind(2, v_ring);
    encoder.bind(3, gate.unwrap_or(out));
    encoder.bind(4, out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        SWA_RING_ATTN_TENSOR_HD128_BF16_KERNEL,
        q_blocks,
        args.num_kv_heads,
        1,
        4 * super::SIMDGROUP_WIDTH,
    )
}

/// Dispatch Apple10+ Metal 4 `BQ = 16` **ungated, packed-output** Split-KV SWA
/// ring decode (`head_dim == 128`, `Bf16`) followed by `attention_tensor_split_combine`.
///
/// This wrapper does **not** fuse `sigmoid(gate)` and requires packed output
/// rows (`args.out_row_stride == args.num_q_heads * args.head_dim`). Callers
/// needing fused output gating or padded/strided output rows must use
/// [`encode_swa_ring_attn_split_tensor_hd128_bf16`] (or apply gating separately).
#[allow(clippy::too_many_arguments)]
pub fn encode_swa_ring_attn_split_tensor_bq16_hd128_bf16(
    encoder: &Encoder<'_>,
    q: &Buffer,
    k_ring: &Buffer,
    v_ring: &Buffer,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
    args: SwaRingAttnArgs,
    split_count: usize,
) -> Result<(), GpuError> {
    if args.tokens == 0 || args.num_q_heads == 0 {
        return Ok(());
    }
    if !encoder.supports_swa_attn_tensor() {
        return Err(GpuError::Encode(
            "swa_ring_attn_split_tensor_bq16_hd128_bf16 requires Apple10+ Metal 4 tensor support"
                .into(),
        ));
    }
    if args.dtype != SwaRingDtype::Bf16 || args.head_dim != 128 {
        return Err(GpuError::Encode(
            "swa_ring_attn_split_tensor_bq16_hd128_bf16 requires Bf16 ring buffers and head_dim == 128"
                .into(),
        ));
    }
    if split_count == 0 || split_count > 128 {
        return Err(GpuError::Encode(format!(
            "split_count must be in 1..=128 (got {split_count})"
        )));
    }
    let packed_out_stride = args.num_q_heads * args.head_dim;
    if args.out_row_stride != packed_out_stride {
        return Err(GpuError::Encode(format!(
            "swa_ring_attn_split_tensor_bq16_hd128_bf16 requires packed out_row_stride == {packed_out_stride} (got {})",
            args.out_row_stride
        )));
    }
    validate_ring_chunk(&args)?;
    validate_attn_buffers(&args, q, k_ring, v_ring, None, out)?;
    let total_qh = args.tokens * args.num_q_heads;
    check_bytes(
        partial,
        split_count * total_qh * args.head_dim * size_of::<f32>(),
        "partial",
    )?;
    check_bytes(meta, split_count * total_qh * 2 * size_of::<f32>(), "meta")?;
    let heads_per_kv = args.num_q_heads / args.num_kv_heads;
    let q_blocks = (args.tokens * heads_per_kv).div_ceil(16);
    let q_pos_first = args.start_pos;
    let q_pos_last = args.start_pos + args.tokens - 1;
    let block_k_lo = (q_pos_first + 1).saturating_sub(args.window_size);
    let block_k_hi = q_pos_last + 1;
    let total_tiles = (block_k_hi - block_k_lo).div_ceil(32).max(1);
    let split_kv_tiles = total_tiles.div_ceil(split_count).max(1);

    let params = make_attn_params(&args, false, split_kv_tiles as u32, split_count as u32);
    encoder.bind(0, q);
    encoder.bind(1, k_ring);
    encoder.bind(2, v_ring);
    encoder.bind(3, partial);
    encoder.bind(4, meta);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        SWA_RING_ATTN_SPLIT_TENSOR_BQ16_HD128_BF16_KERNEL,
        q_blocks,
        args.num_kv_heads,
        split_count,
        super::SIMDGROUP_WIDTH,
    )?;

    let combine_params = SwaSplitCombineParams {
        slot_bytes: 0,
        k_offset: 0,
        k_scale_offset: 0,
        v_offset: 0,
        v_scale_offset: 0,
        page_size: 32,
        tokens: args.tokens as u32,
        qheads: args.num_q_heads as u32,
        kheads: args.num_kv_heads as u32,
        head_dim: args.head_dim as u32,
        offset: args.start_pos as u32,
        splits: split_count as u32,
        chunk: (split_kv_tiles * 32) as u32,
        scale: args.scale,
        pad: 0,
    };
    encoder.bind(0, partial);
    encoder.bind(1, meta);
    encoder.bind(2, out);
    encoder.set_bytes(3, combine_params.as_bytes());
    encoder.dispatch_threadgroups(
        ATTENTION_TENSOR_SPLIT_COMBINE_KERNEL,
        total_qh,
        1,
        args.head_dim,
    )
}

/// Dispatch Apple10+ Metal 4 speculative tree-masked GQA-packed SWA ring attention (`head_dim == 128`, `Bf16`).
pub fn encode_swa_ring_attn_tree_tensor_hd128_bf16(
    encoder: &Encoder<'_>,
    q: &Buffer,
    k_ring: &Buffer,
    v_ring: &Buffer,
    gate: Option<&Buffer>,
    out: &Buffer,
    args: SwaRingTreeAttnArgs<'_>,
) -> Result<(), GpuError> {
    if args.tokens == 0 || args.num_q_heads == 0 {
        return Ok(());
    }
    if !encoder.supports_swa_attn_tensor() {
        return Err(GpuError::Encode(
            "swa_ring_attn_tree_tensor_hd128_bf16 requires Apple10+ Metal 4 tensor support".into(),
        ));
    }
    if args.dtype != SwaRingDtype::Bf16 || args.head_dim != 128 {
        return Err(GpuError::Encode(
            "swa_ring_attn_tree_tensor_hd128_bf16 requires Bf16 ring buffers and head_dim == 128"
                .into(),
        ));
    }
    if args.tokens > 16 || args.depths.len() < args.tokens || args.anc_masks.len() < args.tokens {
        return Err(GpuError::Encode(
            "swa_ring_attn_tree_tensor_hd128_bf16 requires 1..=16 tokens with matching depths and anc_masks"
                .into(),
        ));
    }
    let base_args = SwaRingAttnArgs {
        dtype: args.dtype,
        num_q_heads: args.num_q_heads,
        num_kv_heads: args.num_kv_heads,
        head_dim: args.head_dim,
        tokens: args.tokens,
        start_pos: args.start_pos,
        window_size: args.window_size,
        ring_capacity: args.ring_capacity,
        q_row_stride: args.q_row_stride,
        gate_row_stride: args.gate_row_stride,
        out_row_stride: args.out_row_stride,
        scale: args.scale,
    };
    validate_ring_chunk(&base_args)?;
    validate_attn_buffers(&base_args, q, k_ring, v_ring, gate, out)?;
    let mut depths = [0u32; 16];
    let mut anc_masks = [0u32; 16];
    depths[..args.tokens].copy_from_slice(&args.depths[..args.tokens]);
    anc_masks[..args.tokens].copy_from_slice(&args.anc_masks[..args.tokens]);
    let heads_per_kv = args.num_q_heads / args.num_kv_heads;
    let q_blocks = (args.tokens * heads_per_kv).div_ceil(64);
    let params = SwaRingTreeAttnParams {
        num_q_heads: args.num_q_heads as u32,
        num_kv_heads: args.num_kv_heads as u32,
        head_dim: args.head_dim as u32,
        tokens: args.tokens as u32,
        start_pos: args.start_pos as u32,
        window_size: args.window_size as u32,
        ring_capacity: args.ring_capacity as u32,
        q_row_stride: args.q_row_stride as u32,
        gate_row_stride: args.gate_row_stride as u32,
        out_row_stride: args.out_row_stride as u32,
        scale: args.scale,
        has_gate: u32::from(gate.is_some()),
    };
    let masks = SwaRingTreeMasksParams { depths, anc_masks };
    encoder.bind(0, q);
    encoder.bind(1, k_ring);
    encoder.bind(2, v_ring);
    encoder.bind(3, gate.unwrap_or(out));
    encoder.bind(4, out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.set_bytes(6, masks.as_bytes());
    encoder.dispatch_threadgroups_3d(
        SWA_RING_ATTN_TREE_TENSOR_HD128_BF16_KERNEL,
        q_blocks,
        args.num_kv_heads,
        1,
        4 * super::SIMDGROUP_WIDTH,
    )
}

/// Dispatch fused gated strided Split-KV combine writing FP32 (`write_f16 = false`)
/// or FP16 (`write_f16 = true`).
#[allow(clippy::too_many_arguments)]
pub fn encode_swa_ring_attn_split_combine(
    encoder: &Encoder<'_>,
    partial: &Buffer,
    meta: &Buffer,
    gate: Option<&Buffer>,
    out: &Buffer,
    tokens: usize,
    num_q_heads: usize,
    head_dim: usize,
    split_count: usize,
    gate_row_stride: usize,
    out_row_stride: usize,
    write_f16: bool,
) -> Result<(), GpuError> {
    if tokens == 0 || num_q_heads == 0 {
        return Ok(());
    }
    if split_count == 0 || split_count > SWA_RING_MAX_SPLITS {
        return Err(GpuError::Encode(format!(
            "split_count must be in 1..={SWA_RING_MAX_SPLITS} (got {split_count})"
        )));
    }
    let min_stride = num_q_heads * head_dim;
    if out_row_stride < min_stride {
        return Err(GpuError::Encode(format!(
            "out_row_stride {out_row_stride} < {min_stride}"
        )));
    }
    let total_qh = tokens * num_q_heads;
    check_bytes(
        partial,
        split_count * total_qh * head_dim * size_of::<f32>(),
        "partial",
    )?;
    check_bytes(meta, split_count * total_qh * 2 * size_of::<f32>(), "meta")?;
    if let Some(g) = gate {
        if gate_row_stride < min_stride {
            return Err(GpuError::Encode(format!(
                "gate_row_stride {gate_row_stride} < {min_stride}"
            )));
        }
        check_bytes(
            g,
            ((tokens - 1) * gate_row_stride + min_stride) * size_of::<f32>(),
            "gate",
        )?;
    }
    let out_elem_bytes = if write_f16 {
        size_of::<u16>()
    } else {
        size_of::<f32>()
    };
    check_bytes(
        out,
        ((tokens - 1) * out_row_stride + min_stride) * out_elem_bytes,
        "out",
    )?;
    let params = SwaRingSplitCombineParams {
        tokens: tokens as u32,
        num_q_heads: num_q_heads as u32,
        head_dim: head_dim as u32,
        splits: split_count as u32,
        gate_row_stride: gate_row_stride as u32,
        out_row_stride: out_row_stride as u32,
        has_gate: u32::from(gate.is_some()),
        reserved0: 0,
    };
    let kernel = if write_f16 {
        SWA_RING_ATTN_SPLIT_COMBINE_TO_F16_KERNEL
    } else {
        SWA_RING_ATTN_SPLIT_COMBINE_F32_KERNEL
    };
    encoder.bind(0, partial);
    encoder.bind(1, meta);
    encoder.bind(2, gate.unwrap_or(partial));
    encoder.bind(3, out);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(kernel, total_qh, 1, head_dim)
}

/// Dispatch Apple10+ Metal 4 causal `BQ = 64` Split-KV SWA ring attention (`head_dim == 128`, `Bf16`)
/// followed by gated strided online-softmax combine (`write_f16` selects FP16 vs FP32 output).
#[allow(clippy::too_many_arguments)]
pub fn encode_swa_ring_attn_split_tensor_hd128_bf16(
    encoder: &Encoder<'_>,
    q: &Buffer,
    k_ring: &Buffer,
    v_ring: &Buffer,
    gate: Option<&Buffer>,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
    args: SwaRingAttnArgs,
    split_count: usize,
    write_f16: bool,
) -> Result<(), GpuError> {
    if args.tokens == 0 || args.num_q_heads == 0 {
        return Ok(());
    }
    if !encoder.supports_swa_attn_tensor() {
        return Err(GpuError::Encode(
            "swa_ring_attn_split_tensor_hd128_bf16 requires Apple10+ Metal 4 tensor support".into(),
        ));
    }
    if args.dtype != SwaRingDtype::Bf16 || args.head_dim != 128 {
        return Err(GpuError::Encode(
            "swa_ring_attn_split_tensor_hd128_bf16 requires Bf16 ring buffers and head_dim == 128"
                .into(),
        ));
    }
    if split_count == 0 || split_count > SWA_RING_MAX_SPLITS {
        return Err(GpuError::Encode(format!(
            "split_count must be in 1..={SWA_RING_MAX_SPLITS} (got {split_count})"
        )));
    }
    validate_ring_chunk(&args)?;
    let q_min_stride = args.num_q_heads * args.head_dim;
    if args.q_row_stride < q_min_stride || args.out_row_stride < q_min_stride {
        return Err(GpuError::Encode(format!(
            "q/out row stride must be >= num_q_heads * head_dim ({q_min_stride})"
        )));
    }
    check_bytes(q, args.tokens * args.q_row_stride * size_of::<f32>(), "q")?;
    let ring_bytes =
        args.ring_capacity * args.num_kv_heads * args.head_dim * args.dtype.elem_bytes();
    check_bytes(k_ring, ring_bytes, "k_ring")?;
    check_bytes(v_ring, ring_bytes, "v_ring")?;
    let total_qh = args.tokens * args.num_q_heads;
    check_bytes(
        partial,
        split_count * total_qh * args.head_dim * size_of::<f32>(),
        "partial",
    )?;
    check_bytes(meta, split_count * total_qh * 2 * size_of::<f32>(), "meta")?;
    let heads_per_kv = args.num_q_heads / args.num_kv_heads;
    let q_blocks = (args.tokens * heads_per_kv).div_ceil(64);
    let block_k_lo = (args.start_pos + 1).saturating_sub(args.window_size);
    let block_k_hi = args.start_pos + args.tokens;
    let total_tiles = (block_k_hi - block_k_lo).div_ceil(32).max(1);
    let split_kv_tiles = total_tiles.div_ceil(split_count).max(1);

    let params = make_attn_params(&args, false, split_kv_tiles as u32, split_count as u32);
    encoder.bind(0, q);
    encoder.bind(1, k_ring);
    encoder.bind(2, v_ring);
    encoder.bind(3, partial);
    encoder.bind(4, meta);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        SWA_RING_ATTN_SPLIT_TENSOR_HD128_BF16_KERNEL,
        q_blocks,
        args.num_kv_heads,
        split_count,
        4 * super::SIMDGROUP_WIDTH,
    )?;
    encode_swa_ring_attn_split_combine(
        encoder,
        partial,
        meta,
        gate,
        out,
        args.tokens,
        args.num_q_heads,
        args.head_dim,
        split_count,
        args.gate_row_stride,
        args.out_row_stride,
        write_f16,
    )
}

/// Dispatch Apple10+ Metal 4 Split-KV speculative tree-masked GQA-packed SWA ring attention
/// (`head_dim == 128`, `Bf16`, `tokens <= 16`) followed by gated strided online-softmax combine.
#[allow(clippy::too_many_arguments)]
pub fn encode_swa_ring_attn_tree_split_tensor_hd128_bf16(
    encoder: &Encoder<'_>,
    q: &Buffer,
    k_ring: &Buffer,
    v_ring: &Buffer,
    gate: Option<&Buffer>,
    partial: &Buffer,
    meta: &Buffer,
    out: &Buffer,
    args: SwaRingTreeAttnArgs<'_>,
    split_count: usize,
    write_f16: bool,
) -> Result<(), GpuError> {
    if args.tokens == 0 || args.num_q_heads == 0 {
        return Ok(());
    }
    if !encoder.supports_swa_attn_tensor() {
        return Err(GpuError::Encode(
            "swa_ring_attn_tree_split_tensor_hd128_bf16 requires Apple10+ Metal 4 tensor support"
                .into(),
        ));
    }
    if args.dtype != SwaRingDtype::Bf16 || args.head_dim != 128 {
        return Err(GpuError::Encode(
            "swa_ring_attn_tree_split_tensor_hd128_bf16 requires Bf16 ring buffers and head_dim == 128"
                .into(),
        ));
    }
    if args.tokens > 16 || args.depths.len() < args.tokens || args.anc_masks.len() < args.tokens {
        return Err(GpuError::Encode(
            "swa_ring_attn_tree_split_tensor_hd128_bf16 requires 1..=16 tokens with matching depths and anc_masks"
                .into(),
        ));
    }
    if split_count == 0 || split_count > SWA_RING_MAX_SPLITS {
        return Err(GpuError::Encode(format!(
            "split_count must be in 1..={SWA_RING_MAX_SPLITS} (got {split_count})"
        )));
    }
    let base_args = SwaRingAttnArgs {
        dtype: args.dtype,
        num_q_heads: args.num_q_heads,
        num_kv_heads: args.num_kv_heads,
        head_dim: args.head_dim,
        tokens: args.tokens,
        start_pos: args.start_pos,
        window_size: args.window_size,
        ring_capacity: args.ring_capacity,
        q_row_stride: args.q_row_stride,
        gate_row_stride: args.gate_row_stride,
        out_row_stride: args.out_row_stride,
        scale: args.scale,
    };
    validate_ring_chunk(&base_args)?;
    let q_min_stride = args.num_q_heads * args.head_dim;
    if args.q_row_stride < q_min_stride || args.out_row_stride < q_min_stride {
        return Err(GpuError::Encode(format!(
            "q/out row stride must be >= num_q_heads * head_dim ({q_min_stride})"
        )));
    }
    check_bytes(q, args.tokens * args.q_row_stride * size_of::<f32>(), "q")?;
    let ring_bytes =
        args.ring_capacity * args.num_kv_heads * args.head_dim * args.dtype.elem_bytes();
    check_bytes(k_ring, ring_bytes, "k_ring")?;
    check_bytes(v_ring, ring_bytes, "v_ring")?;
    let total_qh = args.tokens * args.num_q_heads;
    check_bytes(
        partial,
        split_count * total_qh * args.head_dim * size_of::<f32>(),
        "partial",
    )?;
    check_bytes(meta, split_count * total_qh * 2 * size_of::<f32>(), "meta")?;

    let mut depths = [0u32; 16];
    let mut anc_masks = [0u32; 16];
    depths[..args.tokens].copy_from_slice(&args.depths[..args.tokens]);
    anc_masks[..args.tokens].copy_from_slice(&args.anc_masks[..args.tokens]);
    let prefix_k_lo = args
        .depths
        .iter()
        .take(args.tokens)
        .map(|&d| (args.start_pos + d as usize + 1).saturating_sub(args.window_size))
        .min()
        .unwrap_or(args.start_pos)
        .min(args.start_pos);
    let total_tiles = (args.start_pos - prefix_k_lo).div_ceil(32).max(1);
    let split_kv_tiles = total_tiles.div_ceil(split_count).max(1);
    let heads_per_kv = args.num_q_heads / args.num_kv_heads;
    let q_blocks = (args.tokens * heads_per_kv).div_ceil(64);
    let params = make_attn_params(&base_args, false, split_kv_tiles as u32, split_count as u32);
    let masks = SwaRingTreeMasksParams { depths, anc_masks };
    encoder.bind(0, q);
    encoder.bind(1, k_ring);
    encoder.bind(2, v_ring);
    encoder.bind(3, partial);
    encoder.bind(4, meta);
    encoder.set_bytes(5, params.as_bytes());
    encoder.set_bytes(6, masks.as_bytes());
    encoder.dispatch_threadgroups_3d(
        SWA_RING_ATTN_TREE_SPLIT_TENSOR_HD128_BF16_KERNEL,
        q_blocks,
        args.num_kv_heads,
        split_count,
        4 * super::SIMDGROUP_WIDTH,
    )?;
    encode_swa_ring_attn_split_combine(
        encoder,
        partial,
        meta,
        gate,
        out,
        args.tokens,
        args.num_q_heads,
        args.head_dim,
        split_count,
        args.gate_row_stride,
        args.out_row_stride,
        write_f16,
    )
}

/// Dispatch speculative tree-masked SWA ring attention using wave-geometry routing:
/// - When `swa_ring_tensor_tree_split_plan(...)` returns `Some(splits)` and
///   Apple10+ Metal 4 SWA tensor kernels are available, dispatches
///   `swa_ring_attn_tree_split_tensor_hd128_bf16` + gated combine (FP32 output).
/// - Otherwise dispatches 1-pass `swa_ring_attn_tree_bf16` (L2-resident short window).
#[allow(clippy::too_many_arguments)]
pub fn encode_swa_ring_attn_tree_auto_bf16(
    encoder: &Encoder<'_>,
    q: &Buffer,
    k_ring: &Buffer,
    v_ring: &Buffer,
    gate: Option<&Buffer>,
    partial: Option<&Buffer>,
    meta: Option<&Buffer>,
    out: &Buffer,
    args: SwaRingTreeAttnArgs<'_>,
    max_splits: usize,
) -> Result<(), GpuError> {
    if args.dtype == SwaRingDtype::Bf16
        && args.head_dim == 128
        && encoder.supports_swa_attn_tensor()
    {
        if let (Some(p_buf), Some(m_buf), Some(splits)) = (
            partial,
            meta,
            swa_ring_tensor_tree_split_plan(
                args.num_q_heads,
                args.num_kv_heads,
                args.tokens,
                args.start_pos,
                args.window_size,
                max_splits,
            ),
        ) {
            return encode_swa_ring_attn_tree_split_tensor_hd128_bf16(
                encoder, q, k_ring, v_ring, gate, p_buf, m_buf, out, args, splits, false,
            );
        }
    }
    encode_swa_ring_attn_tree(encoder, q, k_ring, v_ring, gate, out, args)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::Device;

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Smoke-test every `nn_swa_attn` and (on Apple10+) `nn_swa_attn_tensor` wrapper
    /// under `MTL_DEBUG_LAYER=1` to verify constant-buffer sizes against compiled MSL.
    #[test]
    fn swa_attn_wrappers_validate_constant_buffers_on_device() {
        let kernels = required_swa_attn_kernels();
        let Ok(device) = Device::open(&kernels) else {
            return;
        };
        let qh = 32usize;
        let kvh = 2usize;
        let hd = 128usize;
        let cap = 256usize;
        let win = 128usize;
        let tokens = 4usize;

        let kv_src = device
            .buffer_from_bytes(&f32_bytes(&vec![0.25f32; tokens * kvh * hd]))
            .expect("kv_src");
        let q = device
            .buffer_from_bytes(&f32_bytes(&vec![0.25f32; tokens * qh * hd]))
            .expect("q");
        let gate = device
            .buffer_from_bytes(&f32_bytes(&vec![0.1f32; tokens * qh * hd]))
            .expect("gate");
        let out = device
            .buffer(tokens * qh * hd * size_of::<f32>())
            .expect("out");
        let k_f32 = device
            .buffer(cap * kvh * hd * size_of::<f32>())
            .expect("k_f32");
        let v_f32 = device
            .buffer(cap * kvh * hd * size_of::<f32>())
            .expect("v_f32");
        let k_bf16 = device
            .buffer(cap * kvh * hd * size_of::<u16>())
            .expect("k_bf16");
        let v_bf16 = device
            .buffer(cap * kvh * hd * size_of::<u16>())
            .expect("v_bf16");
        let depths = [0u32, 1, 2, 1];
        let masks = [0b0001u32, 0b0011, 0b0111, 0b1001];

        let enc = device.encode().expect("encode");
        for (dtype, kr, vr) in [
            (SwaRingDtype::F32, &k_f32, &v_f32),
            (SwaRingDtype::Bf16, &k_bf16, &v_bf16),
        ] {
            encode_kv_rmsnorm_unit_scale_rope_ring(
                &enc,
                &kv_src,
                &kv_src,
                kr,
                vr,
                None,
                SwaRingKvPrepArgs {
                    dtype,
                    num_kv_heads: kvh,
                    head_dim: hd,
                    rotary_dim: hd,
                    tokens,
                    k_src_row_stride: kvh * hd,
                    v_src_row_stride: kvh * hd,
                    start_pos: 0,
                    ring_capacity: cap,
                    eps: 1e-5,
                    k_scale: 1.0,
                    rope_theta: 500_000.0,
                    round_bf16: true,
                },
            )
            .expect("kv_prep");
            encode_kv_compact_tree_ring(&enc, dtype, kr, vr, kvh, hd, 0, cap, &[0, 2])
                .expect("compact");
            let args = SwaRingAttnArgs {
                dtype,
                num_q_heads: qh,
                num_kv_heads: kvh,
                head_dim: hd,
                tokens,
                start_pos: 0,
                window_size: win,
                ring_capacity: cap,
                q_row_stride: qh * hd,
                gate_row_stride: qh * hd,
                out_row_stride: qh * hd,
                scale: 1.0 / (hd as f32).sqrt(),
            };
            encode_swa_ring_attn(&enc, &q, kr, vr, Some(&gate), &out, args).expect("attn");
            encode_swa_ring_attn_prefill_mma_hd128(&enc, &q, kr, vr, Some(&gate), &out, args)
                .expect("mma");
            encode_swa_ring_attn_tree(
                &enc,
                &q,
                kr,
                vr,
                Some(&gate),
                &out,
                SwaRingTreeAttnArgs {
                    dtype,
                    num_q_heads: qh,
                    num_kv_heads: kvh,
                    head_dim: hd,
                    tokens,
                    start_pos: 0,
                    window_size: win,
                    ring_capacity: cap,
                    q_row_stride: qh * hd,
                    gate_row_stride: qh * hd,
                    out_row_stride: qh * hd,
                    scale: 1.0 / (hd as f32).sqrt(),
                    depths: &depths,
                    anc_masks: &masks,
                },
            )
            .expect("tree");
        }
        if enc.supports_swa_attn_tensor() {
            let args = SwaRingAttnArgs {
                dtype: SwaRingDtype::Bf16,
                num_q_heads: qh,
                num_kv_heads: kvh,
                head_dim: hd,
                tokens,
                start_pos: 0,
                window_size: win,
                ring_capacity: cap,
                q_row_stride: qh * hd,
                gate_row_stride: qh * hd,
                out_row_stride: qh * hd,
                scale: 1.0 / (hd as f32).sqrt(),
            };
            encode_swa_ring_attn_tensor_hd128_bf16(
                &enc,
                &q,
                &k_bf16,
                &v_bf16,
                Some(&gate),
                &out,
                args,
            )
            .expect("tensor");
            encode_swa_ring_attn_tree_tensor_hd128_bf16(
                &enc,
                &q,
                &k_bf16,
                &v_bf16,
                Some(&gate),
                &out,
                SwaRingTreeAttnArgs {
                    dtype: SwaRingDtype::Bf16,
                    num_q_heads: qh,
                    num_kv_heads: kvh,
                    head_dim: hd,
                    tokens,
                    start_pos: 0,
                    window_size: win,
                    ring_capacity: cap,
                    q_row_stride: qh * hd,
                    gate_row_stride: qh * hd,
                    out_row_stride: qh * hd,
                    scale: 1.0 / (hd as f32).sqrt(),
                    depths: &depths,
                    anc_masks: &masks,
                },
            )
            .expect("tree_tensor");
            let split_count = 4usize;
            let partial = device
                .buffer(split_count * tokens * qh * hd * size_of::<f32>())
                .expect("partial");
            let meta = device
                .buffer(split_count * tokens * qh * 2 * size_of::<f32>())
                .expect("meta");
            let out_f16 = device
                .buffer(tokens * qh * hd * size_of::<u16>())
                .expect("out_f16");
            encode_swa_ring_attn_split_tensor_bq16_hd128_bf16(
                &enc,
                &q,
                &k_bf16,
                &v_bf16,
                &partial,
                &meta,
                &out,
                SwaRingAttnArgs { tokens: 1, ..args },
                split_count,
            )
            .expect("split_bq16");
            encode_swa_ring_attn_split_tensor_hd128_bf16(
                &enc,
                &q,
                &k_bf16,
                &v_bf16,
                Some(&gate),
                &partial,
                &meta,
                &out,
                args,
                split_count,
                false,
            )
            .expect("split_bq64");
            encode_swa_ring_attn_tree_split_tensor_hd128_bf16(
                &enc,
                &q,
                &k_bf16,
                &v_bf16,
                Some(&gate),
                &partial,
                &meta,
                &out_f16,
                SwaRingTreeAttnArgs {
                    dtype: SwaRingDtype::Bf16,
                    num_q_heads: qh,
                    num_kv_heads: kvh,
                    head_dim: hd,
                    tokens,
                    start_pos: 128,
                    window_size: win,
                    ring_capacity: cap,
                    q_row_stride: qh * hd,
                    gate_row_stride: qh * hd,
                    out_row_stride: qh * hd,
                    scale: 1.0 / (hd as f32).sqrt(),
                    depths: &depths,
                    anc_masks: &masks,
                },
                split_count,
                true,
            )
            .expect("tree_split_bq64_f16");
        }
        enc.finish().expect("finish");
    }
}
