//! Apple10+ Metal 4 `mpp::tensor_ops::matmul2d` dense paged `HqK4V3` attention
//! encoders (`nn_hq_kv_tensor.metal`).
//!
//! Strictly model-agnostic and geometry-parameterized (`head_dim in {128, 256}`):
//! - Decode (`_r1`, `BM = 16` Q-heads/TG, `128` threads, `<= 10.00 KiB` TG SRAM)
//! - Chunked prefill (`_m32`, `BM = 32` Q-tokens/TG, `256` threads)
//! - Speculative tree verify (`_tree_*_m32`, `BM = 32`, `anc_masks[32]`)
//! - Warp-reduced base-2 `(m, l)` Split-KV combine (`<= 64` splits)

use std::mem::size_of;

use crate::hq_kv::{HqCodebookTables, HQ_TREE_MAX_WIDTH};
use crate::kv_pool::{KvFormat, KvPoolLayout};
use crate::nn::{Buffer, Encoder, GpuError};

/// Metal library stem for Apple10+ Metal 4 `HqK4V3` TensorOps kernels (`nn_hq_kv_tensor.metal`).
pub const HQ_KV_TENSOR_KERNEL_STEM: &str = "nn_hq_kv_tensor";

pub const ATTN_DECODE_TENSOR_PAGED_SPLIT_HQK4V3_HD128_R1_KERNEL: &str =
    "attn_decode_tensor_paged_split_hqk4v3_hd128_r1";
pub const ATTN_DECODE_TENSOR_PAGED_SPLIT_HQK4V3_HD256_R1_KERNEL: &str =
    "attn_decode_tensor_paged_split_hqk4v3_hd256_r1";
pub const ATTN_PREFILL_TENSOR_PAGED_SPLIT_HQK4V3_HD128_M32_KERNEL: &str =
    "attn_prefill_tensor_paged_split_hqk4v3_hd128_m32";
pub const ATTN_PREFILL_TENSOR_PAGED_SPLIT_HQK4V3_HD256_M32_KERNEL: &str =
    "attn_prefill_tensor_paged_split_hqk4v3_hd256_m32";
pub const ATTN_PREFILL_TENSOR_PAGED_SPLIT_TREE_HQK4V3_HD128_M32_KERNEL: &str =
    "attn_prefill_tensor_paged_split_tree_hqk4v3_hd128_m32";
pub const ATTN_PREFILL_TENSOR_PAGED_SPLIT_TREE_HQK4V3_HD256_M32_KERNEL: &str =
    "attn_prefill_tensor_paged_split_tree_hqk4v3_hd256_m32";
pub const ATTN_HQK4V3_TENSOR_SPLIT_COMBINE_F32_KERNEL: &str =
    "attn_hqk4v3_tensor_split_combine_f32";

/// Every MSL entry point compiled from `nn_hq_kv_tensor.metal` (`genie-tensor.metallib`).
pub const HQ_KV_TENSOR_KERNELS: &[&str] = &[
    ATTN_DECODE_TENSOR_PAGED_SPLIT_HQK4V3_HD128_R1_KERNEL,
    ATTN_DECODE_TENSOR_PAGED_SPLIT_HQK4V3_HD256_R1_KERNEL,
    ATTN_PREFILL_TENSOR_PAGED_SPLIT_HQK4V3_HD128_M32_KERNEL,
    ATTN_PREFILL_TENSOR_PAGED_SPLIT_HQK4V3_HD256_M32_KERNEL,
    ATTN_PREFILL_TENSOR_PAGED_SPLIT_TREE_HQK4V3_HD128_M32_KERNEL,
    ATTN_PREFILL_TENSOR_PAGED_SPLIT_TREE_HQK4V3_HD256_M32_KERNEL,
    ATTN_HQK4V3_TENSOR_SPLIT_COMBINE_F32_KERNEL,
];

/// Maximum Split-KV partitions emitted by [`hq_kv_tensor_split_plan`].
pub const MAX_HQ_KV_TENSOR_SPLITS: usize = 32;

/// Hard upper bound on Split-KV partitions supported by `attn_hqk4v3_tensor_split_combine_f32`.
pub const MAX_HQ_KV_TENSOR_COMBINE_SPLITS: usize = 64;

/// Byte alignment required for sub-slice offsets into shared `HqK4V3` TensorOps
/// Split-KV scratch buffers (`partial_out` / `partial_stats`).
pub const HQ_KV_TENSOR_SPLIT_OFFSET_ALIGN: usize = 256;

/// Round `bytes` up to the next multiple of [`HQ_KV_TENSOR_SPLIT_OFFSET_ALIGN`].
pub const fn align_hq_kv_tensor_split_offset(bytes: usize) -> usize {
    bytes.next_multiple_of(HQ_KV_TENSOR_SPLIT_OFFSET_ALIGN)
}

fn validate_split_offset(name: &str, offset: usize) -> Result<(), GpuError> {
    if offset != 0 && !offset.is_multiple_of(HQ_KV_TENSOR_SPLIT_OFFSET_ALIGN) {
        return Err(GpuError::Encode(format!(
            "nn_hq_kv_tensor {name} ({offset}) must be aligned to {HQ_KV_TENSOR_SPLIT_OFFSET_ALIGN} bytes"
        )));
    }
    Ok(())
}

const HQ_TENSOR_DECODE_THREADS: usize = 128;
const HQ_TENSOR_PREFILL_THREADS: usize = 256;
const HQ_TENSOR_COMBINE_THREADS: usize = 128;

metal_params! {
    /// Mirrors `struct HqTensorDecodeParams` in `nn_hq_kv_tensor.metal`.
    struct HqTensorDecodeParams {
        slot_bytes: u64,
        k_data_offset: u32,
        k_scale_offset: u32,
        v_data_offset: u32,
        v_scale_offset: u32,
        q_heads: u32,
        kv_heads: u32,
        group_size: u32,
        groups_per_kv: u32,
        q_stride: u32,
        out_stride: u32,
        page_size: u32,
        offset: u32,
        tokens: u32,
        num_splits: u32,
        split_keys: u32,
        scale: f32,
    }
}

metal_params! {
    /// Mirrors `struct HqTensorPrefillParams` in `nn_hq_kv_tensor.metal`.
    struct HqTensorPrefillParams {
        slot_bytes: u64,
        k_data_offset: u32,
        k_scale_offset: u32,
        v_data_offset: u32,
        v_scale_offset: u32,
        q_heads: u32,
        kv_heads: u32,
        q_stride: u32,
        out_stride: u32,
        page_size: u32,
        offset: u32,
        tokens: u32,
        num_splits: u32,
        split_keys: u32,
        scale: f32,
    }
}

metal_params! {
    /// Mirrors `struct HqTensorTreePrefillParams` in `nn_hq_kv_tensor.metal`.
    struct HqTensorTreePrefillParams {
        base: HqTensorPrefillParams,
        anc_masks: [u32; HQ_TREE_MAX_WIDTH],
    }
}

metal_params! {
    /// Mirrors `struct HqTensorCombineParams` in `nn_hq_kv_tensor.metal`.
    struct HqTensorCombineParams {
        q_heads: u32,
        tokens: u32,
        num_splits: u32,
        out_stride: u32,
        head_dim: u32,
        _pad0: u32,
    }
}

const _: () = {
    assert!(size_of::<HqTensorDecodeParams>() == size_of::<[u32; 18]>());
    assert!(size_of::<HqTensorPrefillParams>() == size_of::<[u32; 16]>());
    assert!(size_of::<HqTensorTreePrefillParams>() == size_of::<[u32; 48]>());
    assert!(size_of::<HqTensorCombineParams>() == size_of::<[u32; 6]>());
};

/// Compute geometry-derived `(num_splits, split_keys)` targeting `120` TGs/wave
/// (`40` Apple10 cores x `3` TGs/core at `<= 10.00 KiB` TG SRAM).
pub fn hq_kv_tensor_split_plan(base_tgs: usize, attend_cap: usize) -> (usize, usize) {
    const WAVE_TGS: usize = 120;
    const SPLIT_BASE_TG_CUTOFF: usize = 64;
    const SPLIT_KEY_ALIGN: usize = 64;

    if base_tgs > 0 && base_tgs < SPLIT_BASE_TG_CUTOFF && attend_cap > SPLIT_KEY_ALIGN {
        let max_useful = attend_cap.div_ceil(SPLIT_KEY_ALIGN);
        let want_splits = WAVE_TGS
            .div_ceil(base_tgs)
            .min(MAX_HQ_KV_TENSOR_SPLITS)
            .min(max_useful)
            .max(1);
        let split_keys =
            attend_cap.div_ceil(want_splits).div_ceil(SPLIT_KEY_ALIGN) * SPLIT_KEY_ALIGN;
        let num_splits = attend_cap.div_ceil(split_keys).max(1);
        (num_splits, split_keys)
    } else {
        let split_keys =
            attend_cap.max(SPLIT_KEY_ALIGN).div_ceil(SPLIT_KEY_ALIGN) * SPLIT_KEY_ALIGN;
        (1, split_keys)
    }
}

/// Required `(partial_out_bytes, partial_stats_bytes)` for `HqK4V3` TensorOps Split-KV.
pub fn hq_kv_tensor_split_scratch_bytes(
    tokens: usize,
    q_heads: usize,
    head_dim: usize,
    num_splits: usize,
) -> Result<(usize, usize), GpuError> {
    let slots = tokens
        .checked_mul(num_splits)
        .and_then(|v| v.checked_mul(q_heads))
        .ok_or_else(|| GpuError::Encode("hq_kv_tensor split scratch slots overflow".into()))?;
    let partial_out_bytes = slots
        .checked_mul(head_dim)
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("hq_kv_tensor partial_out bytes overflow".into()))?;
    let partial_stats_bytes = slots
        .checked_mul(size_of::<[f32; 2]>())
        .ok_or_else(|| GpuError::Encode("hq_kv_tensor partial_stats bytes overflow".into()))?;
    Ok((partial_out_bytes, partial_stats_bytes))
}

fn validate_tensor_launch(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    tables: &HqCodebookTables,
    attn_layer: usize,
    q_heads: usize,
    num_splits: usize,
    split_keys: usize,
) -> Result<(), GpuError> {
    if !encoder.supports_hq_kv_tensor() {
        return Err(GpuError::Encode(
            "Apple10+ Metal 4 nn_hq_kv_tensor pipelines are not available on this device".into(),
        ));
    }
    if layout.format != KvFormat::HqK4V3 {
        return Err(GpuError::Encode(format!(
            "nn_hq_kv_tensor requires KvFormat::HqK4V3, got {}",
            layout.format
        )));
    }
    if layout.head_dim != tables.head_dim || layout.kv_heads != tables.kv_heads {
        return Err(GpuError::Encode(format!(
            "HqCodebookTables geometry ({}, {}) mismatches KvPoolLayout ({}, {})",
            tables.kv_heads, tables.head_dim, layout.kv_heads, layout.head_dim
        )));
    }
    if attn_layer >= layout.num_attn_layers || attn_layer >= tables.num_attn_layers {
        return Err(GpuError::Encode(format!(
            "nn_hq_kv_tensor attn_layer {attn_layer} out of range"
        )));
    }
    if q_heads == 0 || !q_heads.is_multiple_of(layout.kv_heads) {
        return Err(GpuError::Encode(format!(
            "nn_hq_kv_tensor requires q_heads ({q_heads}) divisible by kv_heads ({})",
            layout.kv_heads
        )));
    }
    if num_splits > MAX_HQ_KV_TENSOR_COMBINE_SPLITS {
        return Err(GpuError::Encode(format!(
            "nn_hq_kv_tensor num_splits ({num_splits}) exceeds {MAX_HQ_KV_TENSOR_COMBINE_SPLITS}"
        )));
    }
    if split_keys == 0 {
        return Err(GpuError::Encode(
            "nn_hq_kv_tensor requires non-zero split_keys".into(),
        ));
    }
    Ok(())
}

/// Encode Apple10+ Metal 4 dense paged `HqK4V3` decode (`_r1`, `BM = 16` Q-heads/TG)
/// with explicit sub-slice offsets for overlapped multi-lane Split-KV scratch buffers.
///
/// When `num_splits == 1`, writes normalized outputs directly to `out_or_partial` at
/// `out_or_partial_offset`. When `num_splits > 1`, writes unnormalized split partials to
/// `out_or_partial` at `out_or_partial_offset` and base-2 `(m, l)` stats to `partial_stats`
/// at `partial_stats_offset`; follow with [`encode_attn_hqk4v3_tensor_split_combine_at_f32`].
#[allow(clippy::too_many_arguments)]
pub fn encode_attn_decode_tensor_paged_split_hqk4v3_stage_at(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    tables: &HqCodebookTables,
    attn_layer: usize,
    tokens: usize,
    q_heads: usize,
    q_stride: usize,
    out_stride: usize,
    offset: usize,
    num_splits: usize,
    split_keys: usize,
    scale: f32,
    q_rot: &Buffer,
    q_rot_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    out_or_partial: &Buffer,
    out_or_partial_offset: usize,
    partial_stats: Option<&Buffer>,
    partial_stats_offset: usize,
) -> Result<(), GpuError> {
    if tokens == 0 || num_splits == 0 {
        return Ok(());
    }
    validate_tensor_launch(
        encoder, layout, tables, attn_layer, q_heads, num_splits, split_keys,
    )?;
    if num_splits > 1 {
        validate_split_offset("partial_out_offset", out_or_partial_offset)?;
    }
    validate_split_offset("partial_stats_offset", partial_stats_offset)?;
    let kernel = match layout.head_dim {
        128 => ATTN_DECODE_TENSOR_PAGED_SPLIT_HQK4V3_HD128_R1_KERNEL,
        256 => ATTN_DECODE_TENSOR_PAGED_SPLIT_HQK4V3_HD256_R1_KERNEL,
        other => {
            return Err(GpuError::Encode(format!(
                "nn_hq_kv_tensor decode supports head_dim in {{128, 256}}, got {other}"
            )));
        }
    };
    let group_size = q_heads / layout.kv_heads;
    let groups_per_kv = group_size.div_ceil(16);
    let (stats_buf, stats_offset) = if num_splits > 1 {
        let buf = partial_stats.ok_or_else(|| {
            GpuError::Encode("nn_hq_kv_tensor split decode requires partial_stats buffer".into())
        })?;
        (buf, partial_stats_offset)
    } else if let Some(buf) = partial_stats {
        (buf, partial_stats_offset)
    } else {
        (out_or_partial, out_or_partial_offset)
    };
    let params = HqTensorDecodeParams {
        slot_bytes: layout.slot_bytes() as u64,
        k_data_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        v_data_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        q_heads: q_heads as u32,
        kv_heads: layout.kv_heads as u32,
        group_size: group_size as u32,
        groups_per_kv: groups_per_kv as u32,
        q_stride: q_stride as u32,
        out_stride: out_stride as u32,
        page_size: layout.page_size as u32,
        offset: offset as u32,
        tokens: tokens as u32,
        num_splits: num_splits as u32,
        split_keys: split_keys as u32,
        scale,
    };
    encoder.bind_at(0, q_rot, q_rot_offset);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, &tables.k4_centroids);
    encoder.bind(4, &tables.v3_centroids);
    encoder.bind_at(5, out_or_partial, out_or_partial_offset);
    encoder.bind_at(6, stats_buf, stats_offset);
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        kernel,
        layout.kv_heads * groups_per_kv,
        tokens,
        num_splits,
        HQ_TENSOR_DECODE_THREADS,
    )
}

/// Encode Apple10+ Metal 4 dense paged `HqK4V3` decode (`_r1`, `BM = 16` Q-heads/TG).
///
/// When `num_splits == 1`, writes normalized outputs directly to `out_or_partial`.
/// When `num_splits > 1`, writes unnormalized split partials to `out_or_partial` and
/// base-2 `(m, l)` stats to `partial_stats`; follow with [`encode_attn_hqk4v3_tensor_split_combine_f32`].
#[allow(clippy::too_many_arguments)]
pub fn encode_attn_decode_tensor_paged_split_hqk4v3(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    tables: &HqCodebookTables,
    attn_layer: usize,
    tokens: usize,
    q_heads: usize,
    q_stride: usize,
    out_stride: usize,
    offset: usize,
    num_splits: usize,
    split_keys: usize,
    scale: f32,
    q_rot: &Buffer,
    q_rot_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    out_or_partial: &Buffer,
    out_or_partial_offset: usize,
    partial_stats: Option<&Buffer>,
) -> Result<(), GpuError> {
    encode_attn_decode_tensor_paged_split_hqk4v3_stage_at(
        encoder,
        layout,
        tables,
        attn_layer,
        tokens,
        q_heads,
        q_stride,
        out_stride,
        offset,
        num_splits,
        split_keys,
        scale,
        q_rot,
        q_rot_offset,
        pool,
        page_table,
        out_or_partial,
        out_or_partial_offset,
        partial_stats,
        0,
    )
}

/// Encode Apple10+ Metal 4 chunked causal prefill (`_m32`, `BM = 32` Q-tokens/TG, `256` threads).
#[allow(clippy::too_many_arguments)]
pub fn encode_attn_prefill_tensor_paged_split_hqk4v3(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    tables: &HqCodebookTables,
    attn_layer: usize,
    tokens: usize,
    q_heads: usize,
    q_stride: usize,
    out_stride: usize,
    offset: usize,
    num_splits: usize,
    split_keys: usize,
    scale: f32,
    q_rot: &Buffer,
    q_rot_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    out_or_partial: &Buffer,
    out_or_partial_offset: usize,
    partial_stats: Option<&Buffer>,
) -> Result<(), GpuError> {
    if tokens == 0 || num_splits == 0 {
        return Ok(());
    }
    validate_tensor_launch(
        encoder, layout, tables, attn_layer, q_heads, num_splits, split_keys,
    )?;
    let kernel = match layout.head_dim {
        128 => ATTN_PREFILL_TENSOR_PAGED_SPLIT_HQK4V3_HD128_M32_KERNEL,
        256 => ATTN_PREFILL_TENSOR_PAGED_SPLIT_HQK4V3_HD256_M32_KERNEL,
        other => {
            return Err(GpuError::Encode(format!(
                "nn_hq_kv_tensor prefill supports head_dim in {{128, 256}}, got {other}"
            )));
        }
    };
    let stats_buf = if num_splits > 1 {
        partial_stats.ok_or_else(|| {
            GpuError::Encode("nn_hq_kv_tensor split prefill requires partial_stats buffer".into())
        })?
    } else {
        partial_stats.unwrap_or(out_or_partial)
    };
    let params = HqTensorPrefillParams {
        slot_bytes: layout.slot_bytes() as u64,
        k_data_offset: layout.k_offset(attn_layer),
        k_scale_offset: layout.k_scale_offset(attn_layer),
        v_data_offset: layout.v_offset(attn_layer),
        v_scale_offset: layout.v_scale_offset(attn_layer),
        q_heads: q_heads as u32,
        kv_heads: layout.kv_heads as u32,
        q_stride: q_stride as u32,
        out_stride: out_stride as u32,
        page_size: layout.page_size as u32,
        offset: offset as u32,
        tokens: tokens as u32,
        num_splits: num_splits as u32,
        split_keys: split_keys as u32,
        scale,
    };
    encoder.bind_at(0, q_rot, q_rot_offset);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, &tables.k4_centroids);
    encoder.bind(4, &tables.v3_centroids);
    encoder.bind_at(5, out_or_partial, out_or_partial_offset);
    encoder.bind(6, stats_buf);
    encoder.set_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        kernel,
        tokens.div_ceil(32),
        q_heads,
        num_splits,
        HQ_TENSOR_PREFILL_THREADS,
    )
}

/// Encode Apple10+ Metal 4 speculative tree verify (`_tree_*_m32`, `W <= 32`, `256` threads)
/// with explicit sub-slice offsets for overlapped multi-lane Split-KV scratch buffers.
#[allow(clippy::too_many_arguments)]
pub fn encode_attn_prefill_tensor_paged_split_tree_hqk4v3_stage_at(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    tables: &HqCodebookTables,
    attn_layer: usize,
    q_heads: usize,
    q_stride: usize,
    out_stride: usize,
    offset: usize,
    num_splits: usize,
    split_keys: usize,
    scale: f32,
    anc_masks: &[u32],
    q_rot: &Buffer,
    q_rot_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    out_or_partial: &Buffer,
    out_or_partial_offset: usize,
    partial_stats: Option<&Buffer>,
    partial_stats_offset: usize,
) -> Result<(), GpuError> {
    let tokens = anc_masks.len();
    if tokens == 0 || num_splits == 0 {
        return Ok(());
    }
    if tokens > HQ_TREE_MAX_WIDTH {
        return Err(GpuError::Encode(format!(
            "nn_hq_kv_tensor tree width {tokens} exceeds {HQ_TREE_MAX_WIDTH}"
        )));
    }
    validate_tensor_launch(
        encoder, layout, tables, attn_layer, q_heads, num_splits, split_keys,
    )?;
    if num_splits > 1 {
        validate_split_offset("partial_out_offset", out_or_partial_offset)?;
    }
    validate_split_offset("partial_stats_offset", partial_stats_offset)?;
    let kernel = match layout.head_dim {
        128 => ATTN_PREFILL_TENSOR_PAGED_SPLIT_TREE_HQK4V3_HD128_M32_KERNEL,
        256 => ATTN_PREFILL_TENSOR_PAGED_SPLIT_TREE_HQK4V3_HD256_M32_KERNEL,
        other => {
            return Err(GpuError::Encode(format!(
                "nn_hq_kv_tensor tree prefill supports head_dim in {{128, 256}}, got {other}"
            )));
        }
    };
    let (stats_buf, stats_offset) = if num_splits > 1 {
        let buf = partial_stats.ok_or_else(|| {
            GpuError::Encode("nn_hq_kv_tensor split tree requires partial_stats buffer".into())
        })?;
        (buf, partial_stats_offset)
    } else if let Some(buf) = partial_stats {
        (buf, partial_stats_offset)
    } else {
        (out_or_partial, out_or_partial_offset)
    };
    let mut masks = [0u32; HQ_TREE_MAX_WIDTH];
    masks[..tokens].copy_from_slice(anc_masks);
    let params = HqTensorTreePrefillParams {
        base: HqTensorPrefillParams {
            slot_bytes: layout.slot_bytes() as u64,
            k_data_offset: layout.k_offset(attn_layer),
            k_scale_offset: layout.k_scale_offset(attn_layer),
            v_data_offset: layout.v_offset(attn_layer),
            v_scale_offset: layout.v_scale_offset(attn_layer),
            q_heads: q_heads as u32,
            kv_heads: layout.kv_heads as u32,
            q_stride: q_stride as u32,
            out_stride: out_stride as u32,
            page_size: layout.page_size as u32,
            offset: offset as u32,
            tokens: tokens as u32,
            num_splits: num_splits as u32,
            split_keys: split_keys as u32,
            scale,
        },
        anc_masks: masks,
    };
    encoder.bind_at(0, q_rot, q_rot_offset);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, &tables.k4_centroids);
    encoder.bind(4, &tables.v3_centroids);
    encoder.bind_at(5, out_or_partial, out_or_partial_offset);
    encoder.bind_at(6, stats_buf, stats_offset);
    encoder.set_inline_bytes(7, params.as_bytes());
    encoder.dispatch_threadgroups_3d(
        kernel,
        tokens.div_ceil(32),
        q_heads,
        num_splits,
        HQ_TENSOR_PREFILL_THREADS,
    )
}

/// Encode Apple10+ Metal 4 speculative tree verify (`_tree_*_m32`, `W <= 32`, `256` threads).
#[allow(clippy::too_many_arguments)]
pub fn encode_attn_prefill_tensor_paged_split_tree_hqk4v3(
    encoder: &Encoder<'_>,
    layout: KvPoolLayout,
    tables: &HqCodebookTables,
    attn_layer: usize,
    q_heads: usize,
    q_stride: usize,
    out_stride: usize,
    offset: usize,
    num_splits: usize,
    split_keys: usize,
    scale: f32,
    anc_masks: &[u32],
    q_rot: &Buffer,
    q_rot_offset: usize,
    pool: &Buffer,
    page_table: &Buffer,
    out_or_partial: &Buffer,
    out_or_partial_offset: usize,
    partial_stats: Option<&Buffer>,
) -> Result<(), GpuError> {
    encode_attn_prefill_tensor_paged_split_tree_hqk4v3_stage_at(
        encoder,
        layout,
        tables,
        attn_layer,
        q_heads,
        q_stride,
        out_stride,
        offset,
        num_splits,
        split_keys,
        scale,
        anc_masks,
        q_rot,
        q_rot_offset,
        pool,
        page_table,
        out_or_partial,
        out_or_partial_offset,
        partial_stats,
        0,
    )
}

/// Encode warp-reduced base-2 `(m, l)` Split-KV combine for `nn_hq_kv_tensor` (`<= 64` splits)
/// reading from aligned sub-slice offsets in shared `partial_out` and `partial_stats` buffers.
#[allow(clippy::too_many_arguments)]
pub fn encode_attn_hqk4v3_tensor_split_combine_at_f32(
    encoder: &Encoder<'_>,
    q_heads: usize,
    tokens: usize,
    head_dim: usize,
    num_splits: usize,
    out_stride: usize,
    partial_out: &Buffer,
    partial_out_offset: usize,
    partial_stats: &Buffer,
    partial_stats_offset: usize,
    out: &Buffer,
    out_offset: usize,
) -> Result<(), GpuError> {
    if tokens == 0 || num_splits == 0 {
        return Ok(());
    }
    if num_splits > MAX_HQ_KV_TENSOR_COMBINE_SPLITS {
        return Err(GpuError::Encode(format!(
            "attn_hqk4v3_tensor_split_combine_f32 num_splits ({num_splits}) exceeds {MAX_HQ_KV_TENSOR_COMBINE_SPLITS}"
        )));
    }
    if head_dim != 128 && head_dim != 256 {
        return Err(GpuError::Encode(format!(
            "attn_hqk4v3_tensor_split_combine_f32 supports head_dim in {{128, 256}}, got {head_dim}"
        )));
    }
    validate_split_offset("partial_out_offset", partial_out_offset)?;
    validate_split_offset("partial_stats_offset", partial_stats_offset)?;
    let params = HqTensorCombineParams {
        q_heads: q_heads as u32,
        tokens: tokens as u32,
        num_splits: num_splits as u32,
        out_stride: out_stride as u32,
        head_dim: head_dim as u32,
        _pad0: 0,
    };
    encoder.bind_at(0, partial_out, partial_out_offset);
    encoder.bind_at(1, partial_stats, partial_stats_offset);
    encoder.bind_at(2, out, out_offset);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(
        ATTN_HQK4V3_TENSOR_SPLIT_COMBINE_F32_KERNEL,
        q_heads,
        tokens,
        HQ_TENSOR_COMBINE_THREADS,
    )
}

/// Encode warp-reduced base-2 `(m, l)` Split-KV combine for `nn_hq_kv_tensor` (`<= 64` splits).
#[allow(clippy::too_many_arguments)]
pub fn encode_attn_hqk4v3_tensor_split_combine_f32(
    encoder: &Encoder<'_>,
    q_heads: usize,
    tokens: usize,
    head_dim: usize,
    num_splits: usize,
    out_stride: usize,
    partial_out: &Buffer,
    partial_stats: &Buffer,
    out: &Buffer,
    out_offset: usize,
) -> Result<(), GpuError> {
    encode_attn_hqk4v3_tensor_split_combine_at_f32(
        encoder,
        q_heads,
        tokens,
        head_dim,
        num_splits,
        out_stride,
        partial_out,
        0,
        partial_stats,
        0,
        out,
        out_offset,
    )
}
