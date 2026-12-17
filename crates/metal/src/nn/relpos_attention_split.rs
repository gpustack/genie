//! Apple10+ Metal 4 Split-KV GQA-shared paged INT8 relative-position attention
//! (`HD = 128`, `page_size == 32`, `1 <= GQA <= 4`, `rel_dim <= 32`).
//!
//! Solves long-context (`2K-128K`) DRAM-bandwidth amplification for `M = 2..16`
//! causal and tree-masked verification/decode (single-lane and `1..=8` batched
//! lanes) by loading each `32`-key INT8 page once across `m_q x GQA` fused rows
//! while splitting across whole pages to saturate 40+ GPU cores.

use super::draft_select_tree::DRAFT_SELECT_MAX_WIDTH;
use super::loop_ops::{
    BatchedLaneMaxPages, BatchedLaneMeta, RelPosAttnParams, RelPosAttnSplitScratch,
    RelPosPagedAttentionLaunch, RelPosPagedLaneSlice, ATTN_FLAG_CLIP_KEYS, ATTN_FLAG_GATE,
    ATTN_FLAG_LOG_SCALE, ATTN_FLAG_NORM_V, ATTN_FLAG_Q_CLIP, ATTN_FLAG_Q_SCALE, ATTN_FLAG_REL_CLIP,
    ATTN_FLAG_REL_POS, ATTN_FLAG_REL_SCALE, ATTN_FLAG_SINKS, ATTN_RELPOS_BF16_KV_REDUCE_KERNEL,
    MAX_BATCHED_STATE_LANES, MAX_SHORTCONV_BATCHED_ROWS,
};
use super::relpos_prefill::MAX_RELPOS_FLASH_DIM;
use super::{Buffer, Device, Encoder, GpuError};
use crate::kv_pool::KvFormat;

/// Kernel stem for the Metal 4 Split-KV paged INT8 RelPos attention library.
pub const RELPOS_ATTENTION_SPLIT_KERNEL_STEM: &str = "nn_relpos_attention_split";

/// Single-lane causal Split-KV GQA-shared paged INT8 RelPos attention (`HD = 128`).
pub const ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_HD128_KERNEL: &str =
    "attn_relpos_paged_int8_tensor_gqa_split_hd128";

/// Single-lane causal-tree Split-KV GQA-shared paged INT8 RelPos attention (`HD = 128`).
pub const ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_HD128_KERNEL: &str =
    "attn_relpos_paged_tree_int8_tensor_gqa_split_hd128";

/// Multi-lane (`1..=8`) batched causal Split-KV GQA-shared paged INT8 RelPos attention (`HD = 128`).
pub const ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_B8_HD128_KERNEL: &str =
    "attn_relpos_paged_int8_tensor_gqa_split_b8_hd128";

/// Multi-lane (`1..=8`) batched causal-tree Split-KV GQA-shared paged INT8 RelPos attention (`HD = 128`).
pub const ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_B8_HD128_KERNEL: &str =
    "attn_relpos_paged_tree_int8_tensor_gqa_split_b8_hd128";

/// 4-simdgroup (`128` threads/TG) Split-KV reducer supporting both `F32` and padded `F16` output.
pub const ATTN_RELPOS_INT8_SPLIT_REDUCE_HD128_KERNEL: &str = "attn_relpos_int8_split_reduce_hd128";

/// Wide `BQ = 64` (`4` simdgroups = `128` threads/TG, `6.52 KiB` TG SRAM -> up to `4` TGs/core)
/// single-lane causal Split-KV GQA-shared paged INT8 RelPos attention (`HD = 128`).
pub const ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_HD128_KERNEL: &str =
    "attn_relpos_paged_int8_tensor_gqa64_split_hd128";

/// Wide `BQ = 64` (`4` simdgroups = `128` threads/TG, `6.52 KiB` TG SRAM) single-lane
/// causal-tree Split-KV GQA-shared paged INT8 RelPos attention (`HD = 128`).
pub const ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_HD128_KERNEL: &str =
    "attn_relpos_paged_tree_int8_tensor_gqa64_split_hd128";

/// Wide `BQ = 64` (`4` simdgroups = `128` threads/TG, `6.52 KiB` TG SRAM) multi-lane (`1..=8`)
/// batched causal Split-KV GQA-shared paged INT8 RelPos attention (`HD = 128`).
pub const ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_B8_HD128_KERNEL: &str =
    "attn_relpos_paged_int8_tensor_gqa64_split_b8_hd128";

/// Wide `BQ = 64` (`4` simdgroups = `128` threads/TG) multi-lane (`1..=8`)
/// batched causal-tree Split-KV GQA-shared paged INT8 RelPos attention (`HD = 128`).
pub const ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_B8_HD128_KERNEL: &str =
    "attn_relpos_paged_tree_int8_tensor_gqa64_split_b8_hd128";

/// Low-VGPR pure-prefix `BQ = 32` (`2` simdgroups) single-lane Split-KV paged INT8 attention (`HD = 128`).
pub const ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_PREFIX_HD128_KERNEL: &str =
    "attn_relpos_paged_int8_tensor_gqa_split_prefix_hd128";

/// Low-VGPR pure-prefix `BQ = 64` (`4` simdgroups) single-lane Split-KV paged INT8 attention (`HD = 128`).
pub const ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_PREFIX_HD128_KERNEL: &str =
    "attn_relpos_paged_int8_tensor_gqa64_split_prefix_hd128";

/// Low-VGPR pure-prefix `BQ = 32` (`2` simdgroups) multi-lane (`1..=8`) Split-KV paged INT8 attention (`HD = 128`).
pub const ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_PREFIX_B8_HD128_KERNEL: &str =
    "attn_relpos_paged_int8_tensor_gqa_split_prefix_b8_hd128";

/// Low-VGPR pure-prefix `BQ = 64` (`4` simdgroups) multi-lane (`1..=8`) Split-KV paged INT8 attention (`HD = 128`).
pub const ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_PREFIX_B8_HD128_KERNEL: &str =
    "attn_relpos_paged_int8_tensor_gqa64_split_prefix_b8_hd128";

/// Transposed `[rel_extent, 16]` `rel_proj` (`REL_T16`) Split-KV GQA-shared paged INT8 RelPos attention kernels (`HD = 128`).
pub const ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_T16_HD128_KERNEL: &str =
    "attn_relpos_paged_int8_tensor_gqa_split_t16_hd128";
pub const ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_T16_HD128_KERNEL: &str =
    "attn_relpos_paged_tree_int8_tensor_gqa_split_t16_hd128";
pub const ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL: &str =
    "attn_relpos_paged_int8_tensor_gqa_split_b8_t16_hd128";
pub const ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL: &str =
    "attn_relpos_paged_tree_int8_tensor_gqa_split_b8_t16_hd128";
pub const ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_T16_HD128_KERNEL: &str =
    "attn_relpos_paged_int8_tensor_gqa64_split_t16_hd128";
pub const ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_T16_HD128_KERNEL: &str =
    "attn_relpos_paged_tree_int8_tensor_gqa64_split_t16_hd128";
pub const ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_B8_T16_HD128_KERNEL: &str =
    "attn_relpos_paged_int8_tensor_gqa64_split_b8_t16_hd128";
pub const ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_B8_T16_HD128_KERNEL: &str =
    "attn_relpos_paged_tree_int8_tensor_gqa64_split_b8_t16_hd128";

/// Intra-TG Split-K (`SK = 4`, `BN = 32`) Apple10 Metal 4 `Q6G64` small-M tensor matmul (`rows <= 32`).
pub const Q6_MATMUL_SG_TENSOR_SK4_M32_KERNEL: &str = "q6_matmul_sg_tensor_sk4_m32";

/// Intra-TG Split-K (`SK = 8`, `BN = 32`, `8 KiB` SRAM) Apple10 Metal 4 `Q6G64` small-M tensor matmul (`rows <= 16`).
pub const Q6_MATMUL_SG_TENSOR_SK8_M16_KERNEL: &str = "q6_matmul_sg_tensor_sk8_m16";

/// Single-pass `BM = 32` (`SK = 4`, `BN = 32`, `8 KiB` SRAM) Apple10 Metal 4 `Q6G64` tensor matmul (`17 <= rows <= 32`).
pub const Q6_MATMUL_SG_TENSOR_SK4_R32_KERNEL: &str = "q6_matmul_sg_tensor_sk4_r32";

/// Single-pass `BM = 32` (`SK = 8`, `BN = 32`, `8 KiB` SRAM) Apple10 Metal 4 `Q6G64` tensor matmul (`17 <= rows <= 32`).
pub const Q6_MATMUL_SG_TENSOR_SK8_R32_KERNEL: &str = "q6_matmul_sg_tensor_sk8_r32";

/// Intra-TG Split-K (`SK = 4`, `BN = 32`) Apple10 Metal 4 `Q6G64` 5-way split tensor matmul (`rows <= 32`).
pub const Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_M32_KERNEL: &str = "q6_matmul_sg_tensor_split5_sk4_m32";

/// Single-pass `BM = 32` (`SK = 4`, `BN = 32`, `8 KiB` SRAM) Apple10 Metal 4 `Q6G64` 5-way split tensor matmul (`17 <= rows <= 32`).
pub const Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_R32_KERNEL: &str = "q6_matmul_sg_tensor_split5_sk4_r32";

/// Intra-TG Split-K (`SK = 4`, `BN = 32`) Apple10 Metal 4 `Q4G64` Grouped MoE `w13 + SITU` (`m16`).
pub const MOE_W13_Q4_TENSOR_SK4_M16_KERNEL: &str = "moe_gemm_w13_situ_q4_tensor_sk4_m16";

/// Indexed-gather Intra-TG Split-K (`SK = 4`, `BN = 32`) Apple10 Metal 4 `Q4G64` Grouped MoE `w13 + SITU` (`m16`).
pub const MOE_W13_Q4_IDX_TENSOR_SK4_M16_KERNEL: &str = "moe_gemm_w13_situ_q4_idx_tensor_sk4_m16";

/// Intra-TG Split-K (`SK = 4`, `BN = 32`) Apple10 Metal 4 `Q4G64` Grouped MoE `w2` FP32-out (`m16`).
pub const MOE_W2_Q4_TENSOR_SK4_M16_KERNEL: &str = "moe_gemm_w2_q4_tensor_sk4_m16";

/// Intra-TG Split-K (`SK = 4`, `BN = 32`) Apple10 Metal 4 `Q4G64` Grouped MoE `w2` BF16-out (`m16`).
pub const MOE_W2_Q4_TENSOR_BF16_SK4_M16_KERNEL: &str = "moe_gemm_w2_q4_tensor_bf16_sk4_m16";

/// Single-threadgroup (`32` threads) GPU tree topology packer bridging
/// `draft_select_tree_gpu` outputs directly into contiguous `token_ids`,
/// `tree_attn_meta`, and `tree_sconv_slots`.
pub const PACK_RELPOS_GPU_TREE_INPUTS_KERNEL: &str = "pack_relpos_gpu_tree_inputs";

/// Threadgroup size for `pack_relpos_gpu_tree_inputs` (`1` simdgroup = `32` threads).
pub const PACK_RELPOS_GPU_TREE_TG_THREADS: usize = 32;

const BASE_RELPOS_INT8_SPLIT_KERNELS: &[&str] = &[
    ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_HD128_KERNEL,
    ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_HD128_KERNEL,
    ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_B8_HD128_KERNEL,
    ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_B8_HD128_KERNEL,
    ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_HD128_KERNEL,
    ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_HD128_KERNEL,
    ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_B8_HD128_KERNEL,
    ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_B8_HD128_KERNEL,
    ATTN_RELPOS_INT8_SPLIT_REDUCE_HD128_KERNEL,
];

/// All Metal 4 tensor kernels in `nn_relpos_attention_split.metal`.
pub const RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS: &[&str] = &[
    ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_HD128_KERNEL,
    ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_HD128_KERNEL,
    ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_B8_HD128_KERNEL,
    ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_B8_HD128_KERNEL,
    ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_HD128_KERNEL,
    ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_HD128_KERNEL,
    ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_B8_HD128_KERNEL,
    ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_B8_HD128_KERNEL,
    ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_PREFIX_HD128_KERNEL,
    ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_PREFIX_HD128_KERNEL,
    ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_PREFIX_B8_HD128_KERNEL,
    ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_PREFIX_B8_HD128_KERNEL,
    ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_T16_HD128_KERNEL,
    ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_T16_HD128_KERNEL,
    ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL,
    ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL,
    ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_T16_HD128_KERNEL,
    ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_T16_HD128_KERNEL,
    ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_B8_T16_HD128_KERNEL,
    ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_B8_T16_HD128_KERNEL,
    ATTN_RELPOS_INT8_SPLIT_REDUCE_HD128_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_M32_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK8_M16_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK4_R32_KERNEL,
    Q6_MATMUL_SG_TENSOR_SK8_R32_KERNEL,
    Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_M32_KERNEL,
    Q6_MATMUL_SG_TENSOR_SPLIT5_SK4_R32_KERNEL,
    MOE_W13_Q4_TENSOR_SK4_M16_KERNEL,
    MOE_W13_Q4_IDX_TENSOR_SK4_M16_KERNEL,
    MOE_W2_Q4_TENSOR_SK4_M16_KERNEL,
    MOE_W2_Q4_TENSOR_BF16_SK4_M16_KERNEL,
    PACK_RELPOS_GPU_TREE_INPUTS_KERNEL,
];

/// Threadgroup size (`2` simdgroups x `32` lanes) for `BQ = 32` `gqa_split`.
const RELPOS_INT8_SPLIT_THREADS_PER_TG: usize = 64;

/// Threadgroup size (`4` simdgroups x `32` lanes) for `BQ = 64` `gqa64_split`.
const RELPOS_INT8_SPLIT_WIDE_THREADS_PER_TG: usize = 128;

/// Fused `(query, GQA)` rows processed per threadgroup in small-M `gqa_split` (`2` simdgroups x `16` rows).
pub const RELPOS_INT8_SPLIT_FUSED_ROWS: usize = 32;

/// Fused `(query, GQA)` rows processed per threadgroup in wide `gqa64_split` (`4` simdgroups x `16` rows).
pub const RELPOS_INT8_SPLIT_WIDE_FUSED_ROWS: usize = 64;

/// Minimum GPU core count threshold at which every core already executes `>= 1` base TG,
/// avoiding fine-grained KV splitting when each TG scans fewer than `32` pages.
const SATURATED_BASE_GROUPS_FLOOR: usize = 40;
const MIN_PAGES_PER_SPLIT_WHEN_SATURATED: usize = 32;

/// Maximum split count per `(kvh, q_block, lane)` for 4-warp `BQ = 64` dispatches.
const MAX_RELPOS_INT8_TENSOR_SPLITS: usize = 20;

/// Maximum split count per `(kvh, q_block, lane)` for 2-warp `BQ = 32` dispatches (`8` TGs/core = `16` warps/core).
const MAX_RELPOS_INT8_TENSOR_NARROW_SPLITS: usize = 40;

/// Target total threadgroups for 4-warp `BQ = 64` waves (`4` TGs/core x `40` cores = `160`).
const TARGET_RELPOS_INT8_TENSOR_TGS: usize = 160;

/// Target active simdgroups across the GPU (`16` warps/core x `40` cores = `640` warps),
/// yielding `320` TGs for 2-warp `BQ = 32` and `160` TGs for 4-warp `BQ = 64`.
const TARGET_RELPOS_INT8_TENSOR_WARPS: usize = 640;

/// Minimum pure-prefix pages (`8,192` tokens at `page_size == 32`) required to amortize
/// splitting into a low-VGPR pure-prefix dispatch plus a short RelPos/boundary tail.
const PREFIX_SPLIT_MIN_PAGES: usize = 256;

const RELPOS_SPLIT_FLAG_OUT_F16: u32 = 1u32 << 16;
const RELPOS_SPLIT_FLAG_TREE_META: u32 = 1u32 << 17;

impl Device {
    /// Whether this device loaded the Apple10+ Metal 4 Split-KV GQA-shared paged INT8
    /// RelPos attention kernels (`nn_relpos_attention_split.metal`).
    pub fn supports_relpos_paged_int8_tensor_gqa_split_hd128(&self) -> bool {
        BASE_RELPOS_INT8_SPLIT_KERNELS
            .iter()
            .all(|k| self.max_threads_per_threadgroup(k).is_some())
    }

    /// Whether this device loaded the single-threadgroup GPU tree topology packer
    /// (`pack_relpos_gpu_tree_inputs`).
    pub fn supports_pack_relpos_gpu_tree_inputs(&self) -> bool {
        self.max_threads_per_threadgroup(PACK_RELPOS_GPU_TREE_INPUTS_KERNEL)
            .is_some_and(|max_threads| max_threads >= PACK_RELPOS_GPU_TREE_TG_THREADS)
    }
}

impl Encoder<'_> {
    /// Whether the underlying device loaded the Apple10+ Metal 4 Split-KV GQA-shared
    /// paged INT8 RelPos attention kernels.
    pub fn supports_relpos_paged_int8_tensor_gqa_split_hd128(&self) -> bool {
        self.device()
            .supports_relpos_paged_int8_tensor_gqa_split_hd128()
    }

    /// Whether the underlying device loaded `pack_relpos_gpu_tree_inputs`.
    pub fn supports_pack_relpos_gpu_tree_inputs(&self) -> bool {
        self.device().supports_pack_relpos_gpu_tree_inputs()
    }
}

metal_params! {
    #[allow(dead_code)]
    struct RelPosSplitPagedInt8Params {
        num_queries: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        start_pos: u32,
        window_size: u32,
        d_rel: u32,
        rel_extent: u32,
        flags: u32,
        log_n_floor: u32,
        log_alpha: f32,
        qk_clip_threshold: f32,
        rel_clip_threshold: f32,
        value_rms_eps: f32,
        pad0: u32,
        pad1: u32,
        slot_bytes: u64,
        k_offset: u32,
        k_scale_offset: u32,
        v_offset: u32,
        v_scale_offset: u32,
        page_size: u32,
        max_pages: u32,
        q_blocks: u32,
        pad_align: u32,
        split_range: u32,
        prefix_page_end: u32,
    }
}

impl RelPosSplitPagedInt8Params {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn from_base(
        base: RelPosAttnParams,
        slot_bytes: u64,
        k_offset: u32,
        k_scale_offset: u32,
        v_offset: u32,
        v_scale_offset: u32,
        page_size: u32,
        max_pages: u32,
        q_blocks: u32,
        pad_align: u32,
        split_range: u32,
        prefix_page_end: u32,
    ) -> Self {
        Self {
            num_queries: base.num_queries,
            num_q_heads: base.num_q_heads,
            num_kv_heads: base.num_kv_heads,
            head_dim: base.head_dim,
            start_pos: base.start_pos,
            window_size: base.window_size,
            d_rel: base.d_rel,
            rel_extent: base.rel_extent,
            flags: base.flags,
            log_n_floor: base.log_n_floor,
            log_alpha: base.log_alpha,
            qk_clip_threshold: base.qk_clip_threshold,
            rel_clip_threshold: base.rel_clip_threshold,
            value_rms_eps: base.v_rms_eps,
            pad0: base.pad0,
            pad1: base.pad1,
            slot_bytes,
            k_offset,
            k_scale_offset,
            v_offset,
            v_scale_offset,
            page_size,
            max_pages,
            q_blocks,
            pad_align,
            split_range,
            prefix_page_end,
        }
    }
}

metal_params! {
    #[allow(dead_code)]
    struct RelPosSplitPagedInt8BatchedParams {
        num_queries: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        start_pos: u32,
        window_size: u32,
        d_rel: u32,
        rel_extent: u32,
        flags: u32,
        log_n_floor: u32,
        log_alpha: f32,
        qk_clip_threshold: f32,
        rel_clip_threshold: f32,
        value_rms_eps: f32,
        pad0: u32,
        pad1: u32,
        slot_bytes: u64,
        k_offset: u32,
        k_scale_offset: u32,
        v_offset: u32,
        v_scale_offset: u32,
        page_size: u32,
        max_pages: u32,
        q_blocks: u32,
        pad_align: u32,
        split_range: u32,
        prefix_page_end: u32,
        num_lanes: u32,
        max_q_blocks: u32,
        has_tree: u32,
        pad: u32,
    }
}

impl RelPosSplitPagedInt8BatchedParams {
    #[inline]
    fn from_paged(
        paged: RelPosSplitPagedInt8Params,
        num_lanes: u32,
        max_q_blocks: u32,
        has_tree: u32,
    ) -> Self {
        Self {
            num_queries: paged.num_queries,
            num_q_heads: paged.num_q_heads,
            num_kv_heads: paged.num_kv_heads,
            head_dim: paged.head_dim,
            start_pos: paged.start_pos,
            window_size: paged.window_size,
            d_rel: paged.d_rel,
            rel_extent: paged.rel_extent,
            flags: paged.flags,
            log_n_floor: paged.log_n_floor,
            log_alpha: paged.log_alpha,
            qk_clip_threshold: paged.qk_clip_threshold,
            rel_clip_threshold: paged.rel_clip_threshold,
            value_rms_eps: paged.value_rms_eps,
            pad0: paged.pad0,
            pad1: paged.pad1,
            slot_bytes: paged.slot_bytes,
            k_offset: paged.k_offset,
            k_scale_offset: paged.k_scale_offset,
            v_offset: paged.v_offset,
            v_scale_offset: paged.v_scale_offset,
            page_size: paged.page_size,
            max_pages: paged.max_pages,
            q_blocks: paged.q_blocks,
            pad_align: paged.pad_align,
            split_range: paged.split_range,
            prefix_page_end: paged.prefix_page_end,
            num_lanes,
            max_q_blocks,
            has_tree,
            pad: 0,
        }
    }
}

metal_params! {
    #[allow(dead_code)]
    struct RelPosSplitReduceParams {
        num_queries: u32,
        num_q_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        start_pos: u32,
        window_size: u32,
        d_rel: u32,
        rel_extent: u32,
        flags: u32,
        log_n_floor: u32,
        log_alpha: f32,
        qk_clip_threshold: f32,
        rel_clip_threshold: f32,
        value_rms_eps: f32,
        base_pad0: u32,
        base_pad1: u32,
        padded_rows: u32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

impl RelPosSplitReduceParams {
    #[inline]
    fn from_base(base: RelPosAttnParams, padded_rows: u32) -> Self {
        Self {
            num_queries: base.num_queries,
            num_q_heads: base.num_q_heads,
            num_kv_heads: base.num_kv_heads,
            head_dim: base.head_dim,
            start_pos: base.start_pos,
            window_size: base.window_size,
            d_rel: base.d_rel,
            rel_extent: base.rel_extent,
            flags: base.flags,
            log_n_floor: base.log_n_floor,
            log_alpha: base.log_alpha,
            qk_clip_threshold: base.qk_clip_threshold,
            rel_clip_threshold: base.rel_clip_threshold,
            value_rms_eps: base.v_rms_eps,
            base_pad0: base.pad0,
            base_pad1: base.pad1,
            padded_rows,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        }
    }
}

#[inline]
fn checked_f32_bytes(rows: usize, cols: usize, label: &str) -> Result<usize, GpuError> {
    rows.checked_mul(cols)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| GpuError::Encode(format!("{label} byte size overflow")))
}

#[inline]
fn check_buf_bytes(buf: &Buffer, req: usize, label: &str) -> Result<(), GpuError> {
    if buf.len() < req {
        return Err(GpuError::Encode(format!(
            "{label} buffer too small: {} < {req} bytes",
            buf.len()
        )));
    }
    Ok(())
}

#[inline]
fn checked_f16_bytes(rows: usize, cols: usize, label: &str) -> Result<usize, GpuError> {
    rows.checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| GpuError::Encode(format!("{label} byte size overflow")))
}

/// Number of fused `(query, GQA)` query blocks for `num_queries` and `n_rep`
/// (`1` block via `BQ = 32` when `num_queries * n_rep <= 32`, else `ceil(num_queries * n_rep / 64)` via `BQ = 64`).
#[inline]
pub fn relpos_int8_split_q_blocks(num_queries: usize, n_rep: usize) -> usize {
    num_queries
        .saturating_mul(n_rep)
        .div_ceil(RELPOS_INT8_SPLIT_WIDE_FUSED_ROWS)
        .max(1)
}

/// Minimum pages (`16,384` tokens) at which wave-quantization splitting (`s = 2..=4`)
/// amortizes `partial_v`/`partial_ml` reduce traffic on large query grids (`base_groups >= 80`).
const WAVE_QUANT_SPLIT_MIN_PAGES: usize = 512;

/// Minimum pages per split during wave-quantization splitting (`4,096` tokens/split).
const WAVE_QUANT_MIN_PAGES_PER_SPLIT: usize = 128;

/// Target wave fill efficiency (`90%`) for `160`-TG Apple10 waves (`4` TGs/core x `40` cores).
const WAVE_QUANT_TARGET_EFF: f64 = 0.90;

/// Minimum relative wave-efficiency gain required to add another KV split.
const WAVE_QUANT_MIN_EFF_GAIN: f64 = 0.08;

/// Maximum split count used solely to resolve wave quantization on large query grids.
const MAX_WAVE_QUANT_SPLITS: usize = 4;

/// Choose `(splits, pages_per_split)` for Split-KV INT8 tensor RelPos attention.
pub fn choose_relpos_int8_tensor_splits(
    num_kv_heads: usize,
    num_lanes: usize,
    max_q_blocks: usize,
    total_pages: usize,
    total_queries: usize,
    max_slots_per_head: usize,
) -> (usize, usize) {
    let base_groups = num_kv_heads
        .saturating_mul(num_lanes)
        .saturating_mul(max_q_blocks)
        .max(1);
    let max_splits_from_scratch = (max_slots_per_head / total_queries.max(1)).max(1);
    let max_splits_from_pages = if base_groups >= SATURATED_BASE_GROUPS_FLOOR {
        (total_pages / MIN_PAGES_PER_SPLIT_WHEN_SATURATED).max(1)
    } else {
        // SWA-1024 (`32` pages) fills one `160`-TG Apple10 wave at `2` pages/split
        // (`16` splits x `8` KV heads = `128` TGs), halving the serial page loop vs `4` pages/split.
        total_pages.div_ceil(2).max(1)
    };
    let hard_cap = MAX_RELPOS_INT8_TENSOR_SPLITS
        .min(max_splits_from_pages)
        .min(max_splits_from_scratch)
        .max(1);

    let want_splits = if total_pages >= WAVE_QUANT_SPLIT_MIN_PAGES && base_groups >= 80 {
        // At long context (`>= 16K` tokens) and large query grids (`M >= 214` at GQA=3), pick the
        // smallest split count `s in 1..=4` that resolves `160`-TG wave quantization (e.g.
        // `M=256` `96 -> 288` `s=3`, `M=384` `144` stays `s=1`, `M=512` `192 -> 576` `s=3`,
        // `M=1024` `384 -> 768` `s=2`).
        let wave_cap = hard_cap
            .min((total_pages / WAVE_QUANT_MIN_PAGES_PER_SPLIT).max(1))
            .min(MAX_WAVE_QUANT_SPLITS);
        let wave_eff = |s: usize| -> f64 {
            let total_tgs = base_groups * s;
            let waves = total_tgs.div_ceil(TARGET_RELPOS_INT8_TENSOR_TGS);
            (total_tgs as f64) / ((waves * TARGET_RELPOS_INT8_TENSOR_TGS) as f64)
        };
        let mut best_s = 1usize;
        let mut best_eff = wave_eff(1);
        if best_eff < WAVE_QUANT_TARGET_EFF {
            for s in 2..=wave_cap {
                let eff = wave_eff(s);
                if eff >= best_eff + WAVE_QUANT_MIN_EFF_GAIN {
                    best_s = s;
                    best_eff = eff;
                    if best_eff >= WAVE_QUANT_TARGET_EFF {
                        break;
                    }
                }
            }
        }
        best_s
    } else {
        let occ_splits = if base_groups >= TARGET_RELPOS_INT8_TENSOR_TGS {
            1
        } else {
            TARGET_RELPOS_INT8_TENSOR_TGS.div_ceil(base_groups)
        };
        occ_splits.clamp(1, hard_cap)
    };
    let pages_per_split = total_pages.div_ceil(want_splits).max(1);
    let splits = total_pages.div_ceil(pages_per_split).max(1);
    (splits, pages_per_split)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RelPosInt8SplitPlan {
    Unified {
        splits: usize,
        pages_per_split: usize,
    },
    PrefixTail {
        prefix_splits: usize,
        prefix_pps: usize,
        tail_splits: usize,
        tail_pps: usize,
    },
}

#[inline]
fn relpos_safe_prefix_end_pages(
    start_pos: usize,
    rel_extent: Option<usize>,
    max_pages: usize,
) -> usize {
    let rel_min = match rel_extent {
        Some(re) => (start_pos + 1).saturating_sub(re),
        None => start_pos,
    };
    (start_pos.min(rel_min) / 32).min(max_pages)
}

#[allow(clippy::too_many_arguments)]
fn choose_relpos_int8_tensor_split_plan(
    num_kv_heads: usize,
    num_lanes: usize,
    max_q_blocks: usize,
    total_pages: usize,
    prefix_pages: usize,
    max_tail_pages: usize,
    total_queries: usize,
    max_slots_per_head: usize,
    use_bq64: bool,
    allow_prefix_split: bool,
) -> RelPosInt8SplitPlan {
    let base_groups = num_kv_heads
        .saturating_mul(num_lanes)
        .saturating_mul(max_q_blocks)
        .max(1);
    let max_splits_from_scratch = (max_slots_per_head / total_queries.max(1)).max(1);

    if allow_prefix_split && prefix_pages >= PREFIX_SPLIT_MIN_PAGES && max_tail_pages > 0 {
        let tail_want = if base_groups >= SATURATED_BASE_GROUPS_FLOOR {
            1
        } else {
            (SATURATED_BASE_GROUPS_FLOOR * 2)
                .div_ceil(base_groups)
                .min(max_tail_pages.div_ceil(2))
                .max(1)
        };
        if max_splits_from_scratch > tail_want {
            let prefix_scratch_cap = max_splits_from_scratch - tail_want;
            let warps_per_tg = if use_bq64 { 4usize } else { 2usize };
            let target_tgs = TARGET_RELPOS_INT8_TENSOR_WARPS / warps_per_tg;
            let max_prefix_splits = if use_bq64 {
                MAX_RELPOS_INT8_TENSOR_SPLITS
            } else {
                MAX_RELPOS_INT8_TENSOR_NARROW_SPLITS
            };
            let prefix_pages_cap = if base_groups >= SATURATED_BASE_GROUPS_FLOOR {
                (prefix_pages / MIN_PAGES_PER_SPLIT_WHEN_SATURATED).max(1)
            } else {
                prefix_pages.div_ceil(2).max(1)
            };
            let prefix_hard_cap = max_prefix_splits
                .min(prefix_pages_cap)
                .min(prefix_scratch_cap)
                .max(1);

            let want_prefix =
                if prefix_pages >= WAVE_QUANT_SPLIT_MIN_PAGES && base_groups >= 80 && use_bq64 {
                    let wave_cap = prefix_hard_cap
                        .min((prefix_pages / WAVE_QUANT_MIN_PAGES_PER_SPLIT).max(1))
                        .min(MAX_WAVE_QUANT_SPLITS);
                    let wave_eff = |s: usize| -> f64 {
                        let total_tgs = base_groups * s;
                        let waves = total_tgs.div_ceil(TARGET_RELPOS_INT8_TENSOR_TGS);
                        (total_tgs as f64) / ((waves * TARGET_RELPOS_INT8_TENSOR_TGS) as f64)
                    };
                    let mut best_s = 1usize;
                    let mut best_eff = wave_eff(1);
                    if best_eff < WAVE_QUANT_TARGET_EFF {
                        for s in 2..=wave_cap {
                            let eff = wave_eff(s);
                            if eff >= best_eff + WAVE_QUANT_MIN_EFF_GAIN {
                                best_s = s;
                                best_eff = eff;
                                if best_eff >= WAVE_QUANT_TARGET_EFF {
                                    break;
                                }
                            }
                        }
                    }
                    best_s
                } else if base_groups >= target_tgs {
                    1
                } else {
                    target_tgs.div_ceil(base_groups).clamp(1, prefix_hard_cap)
                };

            let prefix_pps = prefix_pages.div_ceil(want_prefix).max(1);
            let prefix_splits = prefix_pages.div_ceil(prefix_pps).max(1);
            let tail_pps = max_tail_pages.div_ceil(tail_want).max(1);
            let tail_splits = max_tail_pages.div_ceil(tail_pps).max(1);
            if prefix_splits + tail_splits <= max_splits_from_scratch {
                return RelPosInt8SplitPlan::PrefixTail {
                    prefix_splits,
                    prefix_pps,
                    tail_splits,
                    tail_pps,
                };
            }
        }
    }

    let (splits, pages_per_split) = choose_relpos_int8_tensor_splits(
        num_kv_heads,
        num_lanes,
        max_q_blocks,
        total_pages,
        total_queries,
        max_slots_per_head,
    );
    RelPosInt8SplitPlan::Unified {
        splits,
        pages_per_split,
    }
}

struct ValidatedInt8SplitParams<'a> {
    base_params: RelPosAttnParams,
    paged_params: RelPosSplitPagedInt8Params,
    r_queries: &'a Buffer,
    rel_proj: &'a Buffer,
    q_scale: &'a Buffer,
    r_scale: &'a Buffer,
    sinks: &'a Buffer,
    attn_gate: &'a Buffer,
}

#[allow(clippy::too_many_arguments)]
fn validate_relpos_int8_split_params<'a>(
    cfg: RelPosPagedAttentionLaunch<'a>,
    total_splits: u32,
    pages_per_split: u32,
    q_blocks: u32,
    split_offset: u32,
    local_splits: u32,
    prefix_page_end: u32,
    has_tree_meta: bool,
    out_f16: Option<(&Buffer, usize)>,
) -> Result<ValidatedInt8SplitParams<'a>, GpuError> {
    if cfg.layout.format != KvFormat::Int8 {
        return Err(GpuError::Encode(format!(
            "relpos int8 tensor gqa split requires KvFormat::Int8, got {:?}",
            cfg.layout.format
        )));
    }
    if cfg.layout.page_size != 32 {
        return Err(GpuError::Encode(format!(
            "relpos int8 tensor gqa split requires page_size == 32, got {}",
            cfg.layout.page_size
        )));
    }
    if cfg.head_dim != 128 {
        return Err(GpuError::Encode(format!(
            "relpos int8 tensor gqa split requires head_dim == 128, got {}",
            cfg.head_dim
        )));
    }
    if cfg.num_queries == 0 || cfg.num_kv_heads == 0 || cfg.num_q_heads == 0 {
        return Err(GpuError::Encode(
            "relpos int8 tensor gqa split requires non-zero queries and heads".into(),
        ));
    }
    if !cfg.num_q_heads.is_multiple_of(cfg.num_kv_heads) {
        return Err(GpuError::Encode(format!(
            "num_q_heads ({}) must be a multiple of num_kv_heads ({})",
            cfg.num_q_heads, cfg.num_kv_heads
        )));
    }
    let n_rep = cfg.num_q_heads / cfg.num_kv_heads;
    if !(1..=4).contains(&n_rep) {
        return Err(GpuError::Encode(format!(
            "relpos int8 tensor gqa split requires 1 <= GQA <= 4, got {n_rep}"
        )));
    }
    if cfg.f32_batch_kv.is_some() {
        return Err(GpuError::Encode(
            "relpos int8 tensor gqa split does not support f32_batch_kv".into(),
        ));
    }
    if cfg.value_rms_norm_eps.is_some() {
        return Err(GpuError::Encode(
            "relpos int8 tensor gqa split requires pre-normalized V in the KV pool".into(),
        ));
    }
    if cfg.qk_clip.is_some_and(|(_, _, clip_keys)| clip_keys) {
        return Err(GpuError::Encode(
            "relpos int8 tensor gqa split requires pre-clipped K in the KV pool".into(),
        ));
    }
    if let Some(0) = cfg.window_size {
        return Err(GpuError::Encode("SWA window_size must be non-zero".into()));
    }
    if cfg.attn_layer >= cfg.layout.num_attn_layers {
        return Err(GpuError::Encode(format!(
            "attn_layer {} out of bounds for pool layout ({} layers)",
            cfg.attn_layer, cfg.layout.num_attn_layers
        )));
    }
    if cfg.layout.kv_heads != cfg.num_kv_heads || cfg.layout.head_dim != cfg.head_dim {
        return Err(GpuError::Encode(
            "pool layout geometry does not match attention launch".into(),
        ));
    }

    let q_dim = cfg.num_q_heads * cfg.head_dim;
    let q_bytes = checked_f32_bytes(cfg.num_queries, q_dim, "q")?;
    check_buf_bytes(cfg.q, q_bytes, "q")?;
    let mut pad_align = 0u32;
    if let Some((out_h, padded_rows)) = out_f16 {
        if padded_rows < cfg.num_queries {
            return Err(GpuError::Encode(format!(
                "padded_rows ({padded_rows}) < num_queries ({})",
                cfg.num_queries
            )));
        }
        check_buf_bytes(
            out_h,
            checked_f16_bytes(padded_rows, q_dim, "out_f16")?,
            "out_f16",
        )?;
        pad_align = u32::try_from(padded_rows)
            .map_err(|_| GpuError::Encode("padded_rows u32 overflow".into()))?;
    } else {
        check_buf_bytes(cfg.out, q_bytes, "out")?;
    }
    if cfg.pool.len() < cfg.layout.slot_bytes() {
        return Err(GpuError::Encode(
            "KV pool buffer smaller than 1 slot".into(),
        ));
    }
    let req_pages = (cfg.start_pos + cfg.num_queries).div_ceil(cfg.layout.page_size);
    if cfg.max_pages < req_pages {
        return Err(GpuError::Encode(format!(
            "max_pages ({}) < required pages ({req_pages})",
            cfg.max_pages
        )));
    }
    check_buf_bytes(
        cfg.page_table,
        checked_f32_bytes(cfg.max_pages, 1, "page_table")?,
        "page_table",
    )?;

    let dummy = cfg.q;
    let mut flags = 0u32;
    let mut qk_th = 1.0f32;
    let mut q_scale_buf = dummy;
    if let Some((th, qsc_opt, clip_keys)) = cfg.qk_clip {
        if !th.is_finite() || th <= 0.0 {
            return Err(GpuError::Encode(
                "qk_clip threshold must be finite and positive".into(),
            ));
        }
        flags |= ATTN_FLAG_Q_CLIP;
        if clip_keys {
            flags |= ATTN_FLAG_CLIP_KEYS;
        }
        qk_th = th;
        if let Some(qsc) = qsc_opt {
            check_buf_bytes(qsc, checked_f32_bytes(q_dim, 1, "q_scale")?, "q_scale")?;
            flags |= ATTN_FLAG_Q_SCALE;
            q_scale_buf = qsc;
        }
    }
    let v_eps = 1.0e-6f32;
    debug_assert_eq!(flags & (ATTN_FLAG_CLIP_KEYS | ATTN_FLAG_NORM_V), 0);

    let mut d_rel = 0usize;
    let mut rel_extent = 0usize;
    let mut rel_th = 1.0f32;
    let mut r_queries_buf = dummy;
    let mut rel_proj_buf = dummy;
    let mut r_scale_buf = dummy;
    if let Some(rp_cfg) = cfg.rel_pos {
        let dr = rp_cfg.rel_dim;
        let re = rp_cfg.rel_extent;
        if dr == 0 || re == 0 || dr > MAX_RELPOS_FLASH_DIM {
            return Err(GpuError::Encode(format!(
                "invalid rel_pos dimensions d_rel={dr} (max {MAX_RELPOS_FLASH_DIM}), rel_extent={re}"
            )));
        }
        let r_dim = cfg.num_q_heads * dr;
        check_buf_bytes(
            rp_cfg.r_queries,
            checked_f32_bytes(cfg.num_queries, r_dim, "r_queries")?,
            "r_queries",
        )?;
        check_buf_bytes(
            rp_cfg.rel_proj,
            checked_f32_bytes(dr, re, "rel_proj")?,
            "rel_proj",
        )?;
        flags |= ATTN_FLAG_REL_POS;
        d_rel = dr;
        rel_extent = re;
        r_queries_buf = rp_cfg.r_queries;
        rel_proj_buf = rp_cfg.rel_proj;
        if let Some(th) = rp_cfg.clip_threshold {
            if !th.is_finite() || th <= 0.0 {
                return Err(GpuError::Encode(
                    "rel_clip threshold must be finite and positive".into(),
                ));
            }
            flags |= ATTN_FLAG_REL_CLIP;
            rel_th = th;
        }
        if let Some(rsc) = rp_cfg.clip_scale {
            check_buf_bytes(rsc, checked_f32_bytes(r_dim, 1, "r_scale")?, "r_scale")?;
            flags |= ATTN_FLAG_REL_SCALE;
            r_scale_buf = rsc;
        }
    }

    let mut sinks_buf = dummy;
    if let Some(sb) = cfg.sinks {
        check_buf_bytes(
            sb,
            checked_f32_bytes(cfg.num_queries, cfg.num_q_heads, "sinks")?,
            "sinks",
        )?;
        flags |= ATTN_FLAG_SINKS;
        sinks_buf = sb;
    }

    let mut gate_buf = dummy;
    if let Some(gb) = cfg.attn_gate {
        check_buf_bytes(gb, q_bytes, "attn_gate")?;
        flags |= ATTN_FLAG_GATE;
        gate_buf = gb;
    }

    let mut log_n_floor = 1u32;
    let mut log_alpha = 0.0f32;
    if let Some((nf, alpha)) = cfg.log_scale {
        if nf == 0 || !alpha.is_finite() || alpha < 0.0 {
            return Err(GpuError::Encode("invalid log_scale parameters".into()));
        }
        flags |= ATTN_FLAG_LOG_SCALE;
        log_n_floor = nf as u32;
        log_alpha = alpha;
    }

    if out_f16.is_some() {
        flags |= RELPOS_SPLIT_FLAG_OUT_F16;
    }
    if has_tree_meta {
        flags |= RELPOS_SPLIT_FLAG_TREE_META;
    }

    let base_params = RelPosAttnParams {
        num_queries: cfg.num_queries as u32,
        num_q_heads: cfg.num_q_heads as u32,
        num_kv_heads: cfg.num_kv_heads as u32,
        head_dim: cfg.head_dim as u32,
        start_pos: cfg.start_pos as u32,
        window_size: cfg.window_size.unwrap_or(0) as u32,
        d_rel: d_rel as u32,
        rel_extent: rel_extent as u32,
        flags,
        log_n_floor,
        log_alpha,
        qk_clip_threshold: qk_th,
        rel_clip_threshold: rel_th,
        v_rms_eps: v_eps,
        pad0: total_splits,
        pad1: pages_per_split,
    };

    let split_range = (split_offset & 0xFFFF) | ((local_splits & 0xFFFF) << 16);
    let paged_params = RelPosSplitPagedInt8Params::from_base(
        base_params,
        cfg.layout.slot_bytes() as u64,
        cfg.layout.k_offset(cfg.attn_layer),
        cfg.layout.k_scale_offset(cfg.attn_layer),
        cfg.layout.v_offset(cfg.attn_layer),
        cfg.layout.v_scale_offset(cfg.attn_layer),
        cfg.layout.page_size as u32,
        cfg.max_pages as u32,
        q_blocks,
        pad_align,
        split_range,
        prefix_page_end,
    );

    Ok(ValidatedInt8SplitParams {
        base_params,
        paged_params,
        r_queries: r_queries_buf,
        rel_proj: rel_proj_buf,
        q_scale: q_scale_buf,
        r_scale: r_scale_buf,
        sinks: sinks_buf,
        attn_gate: gate_buf,
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_relpos_int8_split_reduce(
    encoder: &Encoder<'_>,
    scratch: RelPosAttnSplitScratch<'_>,
    sinks: &Buffer,
    attn_gate: &Buffer,
    out_buf: &Buffer,
    base_params: RelPosAttnParams,
    num_q_heads: usize,
    num_queries: usize,
    out_f16_padded_rows: Option<usize>,
) -> Result<(), GpuError> {
    if encoder
        .device()
        .max_threads_per_threadgroup(ATTN_RELPOS_INT8_SPLIT_REDUCE_HD128_KERNEL)
        .is_some()
    {
        let padded = out_f16_padded_rows.unwrap_or(num_queries);
        let rparams = RelPosSplitReduceParams::from_base(base_params, padded as u32);

        encoder.bind(0, scratch.partial_v);
        encoder.bind(1, scratch.partial_ml);
        encoder.bind(2, sinks);
        encoder.bind(3, attn_gate);
        encoder.bind(4, out_buf);
        encoder.set_bytes(5, rparams.as_bytes());
        return encoder.dispatch_threadgroups(
            ATTN_RELPOS_INT8_SPLIT_REDUCE_HD128_KERNEL,
            num_q_heads.div_ceil(4),
            padded,
            128,
        );
    }
    if out_f16_padded_rows.is_some() {
        return Err(GpuError::Encode(format!(
            "missing pipeline {ATTN_RELPOS_INT8_SPLIT_REDUCE_HD128_KERNEL} for FP16 split reduce"
        )));
    }
    encoder.bind(0, scratch.partial_v);
    encoder.bind(1, scratch.partial_ml);
    encoder.bind(2, sinks);
    encoder.bind(3, attn_gate);
    encoder.bind(4, out_buf);
    encoder.set_bytes(5, base_params.as_bytes());
    encoder.dispatch_threadgroups(
        ATTN_RELPOS_BF16_KV_REDUCE_KERNEL,
        num_q_heads,
        num_queries,
        32,
    )
}

/// Dispatch single-lane Apple10 Metal 4 Split-KV GQA-shared paged INT8 RelPos attention
/// (`HD = 128`, `page_size == 32`, `1 <= GQA <= 4`, `rel_dim <= 32`), optionally applying
/// causal-tree ancestor masks (`tree_meta: [num_queries]` `uint2(depth, anc_mask)`).
pub fn encode_relpos_paged_int8_tensor_gqa_split(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    scratch: RelPosAttnSplitScratch<'_>,
    tree_meta: Option<&Buffer>,
) -> Result<(), GpuError> {
    encode_relpos_paged_int8_tensor_gqa_split_impl(encoder, cfg, scratch, tree_meta, None)
}

/// Like [`encode_relpos_paged_int8_tensor_gqa_split`], writing `FP16` (`half`) directly into
/// `out_f16` and zero-padding rows `[cfg.num_queries .. padded_rows)` so downstream `FP16`
/// TensorOps projections (`wo`) skip `encode_f32_to_f16`.
pub fn encode_relpos_paged_int8_tensor_gqa_split_f16_out(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    scratch: RelPosAttnSplitScratch<'_>,
    tree_meta: Option<&Buffer>,
    out_f16: &Buffer,
    padded_rows: usize,
) -> Result<(), GpuError> {
    encode_relpos_paged_int8_tensor_gqa_split_impl(
        encoder,
        cfg,
        scratch,
        tree_meta,
        Some((out_f16, padded_rows)),
    )
}

/// Like [`encode_relpos_paged_int8_tensor_gqa_split`], accepting optional pre-transposed
/// `[rel_extent, 16]` `rel_proj_t` and optional direct-`FP16` output `(out_f16, padded_rows)`.
pub fn encode_relpos_paged_int8_tensor_gqa_split_t16_opt(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    scratch: RelPosAttnSplitScratch<'_>,
    tree_meta: Option<&Buffer>,
    out_f16: Option<(&Buffer, usize)>,
    rel_proj_t: Option<&Buffer>,
) -> Result<(), GpuError> {
    let n_rep = cfg.num_q_heads.checked_div(cfg.num_kv_heads).unwrap_or(0);
    let flat_rows = cfg.num_queries.saturating_mul(n_rep);
    let want_wide = flat_rows > RELPOS_INT8_SPLIT_FUSED_ROWS;
    encode_relpos_paged_int8_tensor_gqa_split_with_width(
        encoder, cfg, scratch, tree_meta, out_f16, want_wide, rel_proj_t,
    )
}

fn encode_relpos_paged_int8_tensor_gqa_split_impl(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    scratch: RelPosAttnSplitScratch<'_>,
    tree_meta: Option<&Buffer>,
    out_f16: Option<(&Buffer, usize)>,
) -> Result<(), GpuError> {
    encode_relpos_paged_int8_tensor_gqa_split_t16_opt(
        encoder, cfg, scratch, tree_meta, out_f16, None,
    )
}

fn encode_relpos_paged_int8_tensor_gqa_split_with_width(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    scratch: RelPosAttnSplitScratch<'_>,
    tree_meta: Option<&Buffer>,
    out_f16: Option<(&Buffer, usize)>,
    prefer_wide_bq64: bool,
    rel_proj_t: Option<&Buffer>,
) -> Result<(), GpuError> {
    if let Some(tm) = tree_meta {
        if cfg.num_queries > 32 {
            return Err(GpuError::Encode(
                "tree int8 tensor gqa split paged attention requires num_queries <= 32".into(),
            ));
        }
        let req_tm = cfg
            .num_queries
            .checked_mul(8)
            .ok_or_else(|| GpuError::Encode("tree_meta byte size overflow".into()))?;
        check_buf_bytes(tm, req_tm, "tree_meta")?;
    }

    let n_rep = cfg.num_q_heads.checked_div(cfg.num_kv_heads).unwrap_or(0);
    if !(1..=4).contains(&n_rep) {
        return Err(GpuError::Encode(format!(
            "relpos int8 tensor gqa split requires 1 <= GQA <= 4, got {n_rep}"
        )));
    }

    let wide_kernel = if tree_meta.is_some() {
        ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_HD128_KERNEL
    } else {
        ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_HD128_KERNEL
    };
    let use_bq64 = prefer_wide_bq64
        && encoder
            .device()
            .max_threads_per_threadgroup(wide_kernel)
            .is_some();
    let (fused_rows, threads_per_tg, base_kernel_name) = if use_bq64 {
        (
            RELPOS_INT8_SPLIT_WIDE_FUSED_ROWS,
            RELPOS_INT8_SPLIT_WIDE_THREADS_PER_TG,
            wide_kernel,
        )
    } else {
        let narrow = if tree_meta.is_some() {
            ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_HD128_KERNEL
        } else {
            ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_HD128_KERNEL
        };
        (
            RELPOS_INT8_SPLIT_FUSED_ROWS,
            RELPOS_INT8_SPLIT_THREADS_PER_TG,
            narrow,
        )
    };
    let t16_kernel_name = match (use_bq64, tree_meta.is_some()) {
        (true, true) => ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_T16_HD128_KERNEL,
        (true, false) => ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_T16_HD128_KERNEL,
        (false, true) => ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_T16_HD128_KERNEL,
        (false, false) => ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_T16_HD128_KERNEL,
    };
    let use_t16_buf = rel_proj_t.filter(|buf| {
        cfg.rel_pos
            .is_some_and(|rp| rp.rel_dim == 16 && buf.len() >= rp.rel_extent.saturating_mul(16 * 2))
            && encoder
                .device()
                .max_threads_per_threadgroup(t16_kernel_name)
                .is_some()
    });
    let kernel_name = if use_t16_buf.is_some() {
        t16_kernel_name
    } else {
        base_kernel_name
    };
    let q_blocks = cfg
        .num_queries
        .saturating_mul(n_rep)
        .div_ceil(fused_rows)
        .max(1);

    let k_end_last = cfg.start_pos + cfg.num_queries;
    let tg_k_start_raw = match cfg.window_size {
        Some(w) if cfg.start_pos + 1 > w => cfg.start_pos + 1 - w,
        _ => 0,
    };
    let tg_page_start = tg_k_start_raw / 32;
    let tg_page_end = k_end_last.div_ceil(32);
    let total_pages = tg_page_end.saturating_sub(tg_page_start).max(1);

    let prefix_kernel = if use_bq64 {
        ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_PREFIX_HD128_KERNEL
    } else {
        ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_PREFIX_HD128_KERNEL
    };
    let rel_extent = cfg.rel_pos.map(|rp| rp.rel_extent);
    let prefix_page_end = if cfg.window_size.is_none() {
        relpos_safe_prefix_end_pages(cfg.start_pos, rel_extent, cfg.max_pages)
    } else {
        0
    };
    let tail_pages = tg_page_end.saturating_sub(prefix_page_end);
    let allow_prefix_split = cfg.window_size.is_none()
        && encoder
            .device()
            .max_threads_per_threadgroup(prefix_kernel)
            .is_some();

    let plan = choose_relpos_int8_tensor_split_plan(
        cfg.num_kv_heads,
        1,
        q_blocks,
        total_pages,
        prefix_page_end,
        tail_pages,
        cfg.num_queries,
        scratch.max_slots_per_head,
        use_bq64,
        allow_prefix_split,
    );

    let total_splits = match plan {
        RelPosInt8SplitPlan::Unified { splits, .. } => splits,
        RelPosInt8SplitPlan::PrefixTail {
            prefix_splits,
            tail_splits,
            ..
        } => prefix_splits + tail_splits,
    };

    let total_slots = cfg
        .num_queries
        .checked_mul(total_splits)
        .ok_or_else(|| GpuError::Encode("split-KV int8 tensor slot count overflow".into()))?;
    if total_splits > 1 {
        let pv_bytes = checked_f32_bytes(total_slots, cfg.num_q_heads * 128, "split partial_v")?;
        let ml_bytes = checked_f32_bytes(total_slots, cfg.num_q_heads * 2, "split partial_ml")?;
        check_buf_bytes(scratch.partial_v, pv_bytes, "split partial_v")?;
        check_buf_bytes(scratch.partial_ml, ml_bytes, "split partial_ml")?;
    }

    let dst_out = out_f16.map_or(cfg.out, |(b, _)| b);
    let reduce_meta = match plan {
        RelPosInt8SplitPlan::Unified {
            splits,
            pages_per_split,
        } => {
            let v = validate_relpos_int8_split_params(
                cfg,
                splits as u32,
                pages_per_split as u32,
                q_blocks as u32,
                0u32,
                splits as u32,
                0u32,
                tree_meta.is_some(),
                out_f16,
            )?;
            encoder.bind(0, cfg.q);
            encoder.bind(1, cfg.pool);
            encoder.bind(2, cfg.page_table);
            encoder.bind(3, v.r_queries);
            encoder.bind(4, use_t16_buf.unwrap_or(v.rel_proj));
            encoder.bind(5, v.q_scale);
            encoder.bind(6, v.r_scale);
            encoder.bind(7, v.sinks);
            encoder.bind(8, v.attn_gate);
            encoder.bind(9, scratch.partial_v);
            encoder.bind(10, scratch.partial_ml);
            encoder.bind(11, dst_out);
            if let Some(tm) = tree_meta {
                encoder.bind(12, tm);
                encoder.set_bytes(13, v.paged_params.as_bytes());
            } else {
                encoder.set_bytes(12, v.paged_params.as_bytes());
            }
            encoder.dispatch_threadgroups(
                kernel_name,
                cfg.num_kv_heads * splits * q_blocks,
                1,
                threads_per_tg,
            )?;
            v
        }
        RelPosInt8SplitPlan::PrefixTail {
            prefix_splits,
            prefix_pps,
            tail_splits,
            tail_pps,
        } => {
            let vp = validate_relpos_int8_split_params(
                cfg,
                total_splits as u32,
                prefix_pps as u32,
                q_blocks as u32,
                0u32,
                prefix_splits as u32,
                prefix_page_end as u32,
                tree_meta.is_some(),
                out_f16,
            )?;
            encoder.bind(0, cfg.q);
            encoder.bind(1, cfg.pool);
            encoder.bind(2, cfg.page_table);
            encoder.bind(3, vp.q_scale);
            encoder.bind(4, scratch.partial_v);
            encoder.bind(5, scratch.partial_ml);
            encoder.bind(6, tree_meta.unwrap_or(cfg.q));
            encoder.set_bytes(7, vp.paged_params.as_bytes());
            encoder.dispatch_threadgroups(
                prefix_kernel,
                cfg.num_kv_heads * prefix_splits * q_blocks,
                1,
                threads_per_tg,
            )?;

            let vt = validate_relpos_int8_split_params(
                cfg,
                total_splits as u32,
                tail_pps as u32,
                q_blocks as u32,
                prefix_splits as u32,
                tail_splits as u32,
                prefix_page_end as u32,
                tree_meta.is_some(),
                out_f16,
            )?;
            encoder.bind(0, cfg.q);
            encoder.bind(1, cfg.pool);
            encoder.bind(2, cfg.page_table);
            encoder.bind(3, vt.r_queries);
            encoder.bind(4, use_t16_buf.unwrap_or(vt.rel_proj));
            encoder.bind(5, vt.q_scale);
            encoder.bind(6, vt.r_scale);
            encoder.bind(7, vt.sinks);
            encoder.bind(8, vt.attn_gate);
            encoder.bind(9, scratch.partial_v);
            encoder.bind(10, scratch.partial_ml);
            encoder.bind(11, dst_out);
            if let Some(tm) = tree_meta {
                encoder.bind(12, tm);
                encoder.set_bytes(13, vt.paged_params.as_bytes());
            } else {
                encoder.set_bytes(12, vt.paged_params.as_bytes());
            }
            encoder.dispatch_threadgroups(
                kernel_name,
                cfg.num_kv_heads * tail_splits * q_blocks,
                1,
                threads_per_tg,
            )?;
            vt
        }
    };

    if total_splits > 1 {
        encode_relpos_int8_split_reduce(
            encoder,
            scratch,
            reduce_meta.sinks,
            reduce_meta.attn_gate,
            dst_out,
            reduce_meta.base_params,
            cfg.num_q_heads,
            cfg.num_queries,
            out_f16.map(|(_, pr)| pr),
        )?;
    }
    Ok(())
}

/// Dispatch wide `BQ = 64` (`4` simdgroups = `128` threads/TG, `6.52 KiB` TG SRAM -> up to `4` TGs/core)
/// direct-DMA Split-KV GQA-shared paged INT8 RelPos attention (`1 <= GQA <= 4`).
pub fn encode_relpos_paged_int8_tensor_gqa64_split(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    _q_packed_scratch: &Buffer,
    scratch: RelPosAttnSplitScratch<'_>,
) -> Result<(), GpuError> {
    encode_relpos_paged_int8_tensor_gqa64_split_impl(encoder, cfg, scratch, None, None)
}

/// Dispatch wide `BQ = 64` (`128` threads/TG) Split-KV GQA-shared paged INT8 RelPos attention
/// with optional causal-tree ancestor masks (`tree_meta: [num_queries]` `uint2(depth, anc_mask)`).
pub fn encode_relpos_paged_tree_int8_tensor_gqa64_split(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    scratch: RelPosAttnSplitScratch<'_>,
    tree_meta: Option<&Buffer>,
) -> Result<(), GpuError> {
    encode_relpos_paged_int8_tensor_gqa64_split_impl(encoder, cfg, scratch, tree_meta, None)
}

/// Like [`encode_relpos_paged_int8_tensor_gqa64_split`], writing saturated `FP16` (`half`)
/// directly into `out_f16` and zero-padding rows `[cfg.num_queries .. padded_rows)`.
pub fn encode_relpos_paged_int8_tensor_gqa64_split_f16_out(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    _q_packed_scratch: &Buffer,
    scratch: RelPosAttnSplitScratch<'_>,
    out_f16: &Buffer,
    padded_rows: usize,
) -> Result<(), GpuError> {
    encode_relpos_paged_int8_tensor_gqa64_split_impl(
        encoder,
        cfg,
        scratch,
        None,
        Some((out_f16, padded_rows)),
    )
}

fn encode_relpos_paged_int8_tensor_gqa64_split_impl(
    encoder: &Encoder<'_>,
    cfg: RelPosPagedAttentionLaunch<'_>,
    scratch: RelPosAttnSplitScratch<'_>,
    tree_meta: Option<&Buffer>,
    out_f16: Option<(&Buffer, usize)>,
) -> Result<(), GpuError> {
    let want_kernel = if tree_meta.is_some() {
        ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_HD128_KERNEL
    } else {
        ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_HD128_KERNEL
    };
    if encoder
        .device()
        .max_threads_per_threadgroup(want_kernel)
        .is_none()
    {
        return Err(GpuError::Encode(format!("device missing {want_kernel}")));
    }
    encode_relpos_paged_int8_tensor_gqa_split_with_width(
        encoder, cfg, scratch, tree_meta, out_f16, true, None,
    )
}

/// Dispatch multi-lane (`1..=8`) batched Apple10 Metal 4 Split-KV GQA-shared paged INT8
/// RelPos attention (`HD = 128`, `page_size == 32`, `1 <= GQA <= 4`, `rel_dim <= 32`),
/// optionally applying per-lane tree ancestor masks (`tree_meta: [lanes.len(), 16]` `uint2`).
pub fn encode_relpos_paged_int8_tensor_gqa_split_batched(
    encoder: &Encoder<'_>,
    base_cfg: RelPosPagedAttentionLaunch<'_>,
    lanes: &[RelPosPagedLaneSlice<'_>],
    scratch: RelPosAttnSplitScratch<'_>,
    tree_meta: Option<&Buffer>,
) -> Result<(), GpuError> {
    encode_relpos_paged_int8_tensor_gqa_split_batched_impl(
        encoder, base_cfg, lanes, scratch, tree_meta, None, None,
    )
}

/// Like [`encode_relpos_paged_int8_tensor_gqa_split_batched`], writing `FP16` (`half`) directly
/// into `out_f16` and zero-padding rows `[base_cfg.num_queries .. padded_rows)`.
pub fn encode_relpos_paged_int8_tensor_gqa_split_batched_f16_out(
    encoder: &Encoder<'_>,
    base_cfg: RelPosPagedAttentionLaunch<'_>,
    lanes: &[RelPosPagedLaneSlice<'_>],
    scratch: RelPosAttnSplitScratch<'_>,
    tree_meta: Option<&Buffer>,
    out_f16: &Buffer,
    padded_rows: usize,
) -> Result<(), GpuError> {
    encode_relpos_paged_int8_tensor_gqa_split_batched_impl(
        encoder,
        base_cfg,
        lanes,
        scratch,
        tree_meta,
        Some((out_f16, padded_rows)),
        None,
    )
}

/// Like [`encode_relpos_paged_int8_tensor_gqa_split_batched`], accepting optional
/// pre-transposed `[rel_extent, 16]` `rel_proj_t` and optional direct-`FP16` output.
pub fn encode_relpos_paged_int8_tensor_gqa_split_batched_t16_opt(
    encoder: &Encoder<'_>,
    base_cfg: RelPosPagedAttentionLaunch<'_>,
    lanes: &[RelPosPagedLaneSlice<'_>],
    scratch: RelPosAttnSplitScratch<'_>,
    tree_meta: Option<&Buffer>,
    out_f16: Option<(&Buffer, usize)>,
    rel_proj_t: Option<&Buffer>,
) -> Result<(), GpuError> {
    encode_relpos_paged_int8_tensor_gqa_split_batched_impl(
        encoder, base_cfg, lanes, scratch, tree_meta, out_f16, rel_proj_t,
    )
}

fn encode_relpos_paged_int8_tensor_gqa_split_batched_impl(
    encoder: &Encoder<'_>,
    base_cfg: RelPosPagedAttentionLaunch<'_>,
    lanes: &[RelPosPagedLaneSlice<'_>],
    scratch: RelPosAttnSplitScratch<'_>,
    tree_meta: Option<&Buffer>,
    out_f16: Option<(&Buffer, usize)>,
    rel_proj_t: Option<&Buffer>,
) -> Result<(), GpuError> {
    if lanes.is_empty() || lanes.len() > MAX_BATCHED_STATE_LANES {
        return Err(GpuError::Encode(format!(
            "encode_relpos_paged_int8_tensor_gqa_split_batched requires 1..={MAX_BATCHED_STATE_LANES} lanes, got {}",
            lanes.len()
        )));
    }
    if lanes.len() == 1 && lanes[0].row_offset == 0 && lanes[0].rows == base_cfg.num_queries {
        let mut single_cfg = base_cfg;
        single_cfg.start_pos = lanes[0].start_pos;
        single_cfg.window_size = lanes[0].window_size;
        single_cfg.page_table = lanes[0].page_table;
        single_cfg.max_pages = lanes[0].max_pages;
        return encode_relpos_paged_int8_tensor_gqa_split_t16_opt(
            encoder, single_cfg, scratch, tree_meta, out_f16, rel_proj_t,
        );
    }

    let n_rep = base_cfg
        .num_q_heads
        .checked_div(base_cfg.num_kv_heads)
        .unwrap_or(0);
    if !(1..=4).contains(&n_rep) {
        return Err(GpuError::Encode(format!(
            "relpos int8 tensor gqa split batched requires 1 <= GQA <= 4, got {n_rep}"
        )));
    }

    let mut max_flat_rows = 1usize;
    let mut max_total_pages = 1usize;
    let mut max_prefix_pages = 0usize;
    let mut max_tail_pages = 0usize;
    let mut all_lanes_global = true;
    let rel_extent = base_cfg.rel_pos.map(|rp| rp.rel_extent);
    for l in lanes {
        if l.rows == 0 || l.row_offset.saturating_add(l.rows) > base_cfg.num_queries {
            return Err(GpuError::Encode(
                "invalid RelPosPagedLaneSlice bounds".into(),
            ));
        }
        if tree_meta.is_some() && l.rows > 32 {
            return Err(GpuError::Encode(
                "tree int8 tensor gqa split batched requires lane.rows <= 32".into(),
            ));
        }
        if let Some(0) = l.window_size {
            return Err(GpuError::Encode("SWA window_size must be non-zero".into()));
        }
        if l.window_size.is_some() {
            all_lanes_global = false;
        }
        let req_pages = (l.start_pos + l.rows).div_ceil(base_cfg.layout.page_size);
        if l.max_pages < req_pages {
            return Err(GpuError::Encode(format!(
                "lane max_pages ({}) < required pages ({req_pages})",
                l.max_pages
            )));
        }
        check_buf_bytes(
            l.page_table,
            checked_f32_bytes(l.max_pages, 1, "lane page_table")?,
            "lane page_table",
        )?;
        let k_end = l.start_pos + l.rows;
        let k_start_raw = match l.window_size {
            Some(w) if l.start_pos + 1 > w => l.start_pos + 1 - w,
            _ => 0,
        };
        let lane_page_end = k_end.div_ceil(32);
        let lane_pages = lane_page_end.saturating_sub(k_start_raw / 32).max(1);
        max_total_pages = max_total_pages.max(lane_pages);
        max_flat_rows = max_flat_rows.max(l.rows.saturating_mul(n_rep));
        if l.window_size.is_none() {
            let lp = relpos_safe_prefix_end_pages(l.start_pos, rel_extent, l.max_pages);
            max_prefix_pages = max_prefix_pages.max(lp);
            max_tail_pages = max_tail_pages.max(lane_page_end.saturating_sub(lp));
        }
    }

    let wide_b8_kernel = if tree_meta.is_some() {
        ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_B8_HD128_KERNEL
    } else {
        ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_B8_HD128_KERNEL
    };
    let use_bq64 = max_flat_rows > RELPOS_INT8_SPLIT_FUSED_ROWS
        && encoder
            .device()
            .max_threads_per_threadgroup(wide_b8_kernel)
            .is_some();
    let (fused_rows, threads_per_tg, base_b8_kernel, b8_prefix_kernel) = if use_bq64 {
        (
            RELPOS_INT8_SPLIT_WIDE_FUSED_ROWS,
            RELPOS_INT8_SPLIT_WIDE_THREADS_PER_TG,
            wide_b8_kernel,
            ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_PREFIX_B8_HD128_KERNEL,
        )
    } else {
        let narrow = if tree_meta.is_some() {
            ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_B8_HD128_KERNEL
        } else {
            ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_B8_HD128_KERNEL
        };
        (
            RELPOS_INT8_SPLIT_FUSED_ROWS,
            RELPOS_INT8_SPLIT_THREADS_PER_TG,
            narrow,
            ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_PREFIX_B8_HD128_KERNEL,
        )
    };
    let t16_b8_kernel = match (use_bq64, tree_meta.is_some()) {
        (true, true) => ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA64_SPLIT_B8_T16_HD128_KERNEL,
        (true, false) => ATTN_RELPOS_PAGED_INT8_TENSOR_GQA64_SPLIT_B8_T16_HD128_KERNEL,
        (false, true) => ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL,
        (false, false) => ATTN_RELPOS_PAGED_INT8_TENSOR_GQA_SPLIT_B8_T16_HD128_KERNEL,
    };
    let use_t16_buf = rel_proj_t.filter(|buf| {
        base_cfg
            .rel_pos
            .is_some_and(|rp| rp.rel_dim == 16 && buf.len() >= rp.rel_extent.saturating_mul(16 * 2))
            && encoder
                .device()
                .max_threads_per_threadgroup(t16_b8_kernel)
                .is_some()
    });
    let b8_kernel = if use_t16_buf.is_some() {
        t16_b8_kernel
    } else {
        base_b8_kernel
    };
    let max_q_blocks = max_flat_rows.div_ceil(fused_rows).max(1);

    if let Some(tm) = tree_meta {
        check_buf_bytes(
            tm,
            lanes
                .len()
                .checked_mul(32 * 8)
                .ok_or_else(|| GpuError::Encode("tree_meta byte overflow".into()))?,
            "paged attention tree_meta",
        )?;
    }

    let allow_prefix_split = all_lanes_global
        && encoder
            .device()
            .max_threads_per_threadgroup(b8_prefix_kernel)
            .is_some();

    let plan = choose_relpos_int8_tensor_split_plan(
        base_cfg.num_kv_heads,
        lanes.len(),
        max_q_blocks,
        max_total_pages,
        max_prefix_pages,
        max_tail_pages,
        base_cfg.num_queries,
        scratch.max_slots_per_head,
        use_bq64,
        allow_prefix_split,
    );

    let total_splits = match plan {
        RelPosInt8SplitPlan::Unified { splits, .. } => splits,
        RelPosInt8SplitPlan::PrefixTail {
            prefix_splits,
            tail_splits,
            ..
        } => prefix_splits + tail_splits,
    };

    let total_slots = base_cfg
        .num_queries
        .checked_mul(total_splits)
        .ok_or_else(|| GpuError::Encode("split-KV int8 tensor batched slot overflow".into()))?;
    if total_splits > 1 {
        let pv_bytes =
            checked_f32_bytes(total_slots, base_cfg.num_q_heads * 128, "split partial_v")?;
        let ml_bytes =
            checked_f32_bytes(total_slots, base_cfg.num_q_heads * 2, "split partial_ml")?;
        check_buf_bytes(scratch.partial_v, pv_bytes, "split partial_v")?;
        check_buf_bytes(scratch.partial_ml, ml_bytes, "split partial_ml")?;
    }

    let mut val_cfg = base_cfg;
    val_cfg.start_pos = 0;
    val_cfg.window_size = None;
    val_cfg.max_pages = base_cfg
        .num_queries
        .div_ceil(base_cfg.layout.page_size)
        .max(1);
    let dummy_pt_buf;
    if lanes[0].page_table.len() < val_cfg.max_pages * 4 {
        dummy_pt_buf = encoder.device().buffer(val_cfg.max_pages * 4)?;
        val_cfg.page_table = &dummy_pt_buf;
    } else {
        val_cfg.page_table = lanes[0].page_table;
    }
    let dst_out = out_f16.map_or(base_cfg.out, |(b, _)| b);

    let mut lane_meta = BatchedLaneMeta::zeroed();
    let mut lane_max_pages = BatchedLaneMaxPages::zeroed();
    for (idx, l) in lanes.iter().enumerate() {
        lane_meta.lanes[idx] = [
            l.row_offset as u32,
            l.rows as u32,
            l.start_pos as u32,
            l.window_size.unwrap_or(0) as u32,
        ];
        lane_max_pages.max_pages[idx] = l.max_pages as u32;
    }
    let lane_meta_bytes = lane_meta.as_bytes_for(lanes.len());
    let lane_max_pages_bytes = lane_max_pages.as_bytes_for(lanes.len());

    let build_bparams = |paged: RelPosSplitPagedInt8Params| -> RelPosSplitPagedInt8BatchedParams {
        RelPosSplitPagedInt8BatchedParams::from_paged(
            paged,
            lanes.len() as u32,
            max_q_blocks as u32,
            u32::from(tree_meta.is_some()),
        )
    };

    let fb_pt = lanes[0].page_table;
    let reduce_meta = match plan {
        RelPosInt8SplitPlan::Unified {
            splits,
            pages_per_split,
        } => {
            let v = validate_relpos_int8_split_params(
                val_cfg,
                splits as u32,
                pages_per_split as u32,
                max_q_blocks as u32,
                0u32,
                splits as u32,
                0u32,
                tree_meta.is_some(),
                out_f16,
            )?;
            let bparams = build_bparams(v.paged_params);
            encoder.bind(0, base_cfg.q);
            encoder.bind(1, base_cfg.pool);
            encoder.bind(2, v.r_queries);
            encoder.bind(3, use_t16_buf.unwrap_or(v.rel_proj));
            encoder.bind(4, v.q_scale);
            encoder.bind(5, v.r_scale);
            encoder.bind(6, v.sinks);
            encoder.bind(7, v.attn_gate);
            encoder.bind(8, scratch.partial_v);
            encoder.bind(9, scratch.partial_ml);
            encoder.bind(10, dst_out);
            for idx in 0..MAX_BATCHED_STATE_LANES {
                encoder.bind(11 + idx, lanes.get(idx).map_or(fb_pt, |l| l.page_table));
            }
            if let Some(tm) = tree_meta {
                encoder.bind(19, tm);
                encoder.set_bytes(20, bparams.as_bytes());
                encoder.set_bytes(21, lane_meta_bytes);
                encoder.set_bytes(22, lane_max_pages_bytes);
            } else {
                encoder.set_bytes(19, bparams.as_bytes());
                encoder.set_bytes(20, lane_meta_bytes);
                encoder.set_bytes(21, lane_max_pages_bytes);
            }
            encoder.dispatch_threadgroups(
                b8_kernel,
                base_cfg.num_kv_heads * splits * max_q_blocks,
                lanes.len(),
                threads_per_tg,
            )?;
            v
        }
        RelPosInt8SplitPlan::PrefixTail {
            prefix_splits,
            prefix_pps,
            tail_splits,
            tail_pps,
        } => {
            let vp = validate_relpos_int8_split_params(
                val_cfg,
                total_splits as u32,
                prefix_pps as u32,
                max_q_blocks as u32,
                0u32,
                prefix_splits as u32,
                max_prefix_pages as u32,
                tree_meta.is_some(),
                out_f16,
            )?;
            let bp_prefix = build_bparams(vp.paged_params);
            encoder.bind(0, base_cfg.q);
            encoder.bind(1, base_cfg.pool);
            encoder.bind(2, vp.q_scale);
            encoder.bind(3, scratch.partial_v);
            encoder.bind(4, scratch.partial_ml);
            for idx in 0..MAX_BATCHED_STATE_LANES {
                encoder.bind(5 + idx, lanes.get(idx).map_or(fb_pt, |l| l.page_table));
            }
            encoder.bind(13, tree_meta.unwrap_or(base_cfg.q));
            encoder.set_bytes(14, bp_prefix.as_bytes());
            encoder.set_bytes(15, lane_meta_bytes);
            encoder.set_bytes(16, lane_max_pages_bytes);
            encoder.dispatch_threadgroups(
                b8_prefix_kernel,
                base_cfg.num_kv_heads * prefix_splits * max_q_blocks,
                lanes.len(),
                threads_per_tg,
            )?;

            let vt = validate_relpos_int8_split_params(
                val_cfg,
                total_splits as u32,
                tail_pps as u32,
                max_q_blocks as u32,
                prefix_splits as u32,
                tail_splits as u32,
                max_prefix_pages as u32,
                tree_meta.is_some(),
                out_f16,
            )?;
            let bp_tail = build_bparams(vt.paged_params);
            encoder.bind(0, base_cfg.q);
            encoder.bind(1, base_cfg.pool);
            encoder.bind(2, vt.r_queries);
            encoder.bind(3, use_t16_buf.unwrap_or(vt.rel_proj));
            encoder.bind(4, vt.q_scale);
            encoder.bind(5, vt.r_scale);
            encoder.bind(6, vt.sinks);
            encoder.bind(7, vt.attn_gate);
            encoder.bind(8, scratch.partial_v);
            encoder.bind(9, scratch.partial_ml);
            encoder.bind(10, dst_out);
            for idx in 0..MAX_BATCHED_STATE_LANES {
                encoder.bind(11 + idx, lanes.get(idx).map_or(fb_pt, |l| l.page_table));
            }
            if let Some(tm) = tree_meta {
                encoder.bind(19, tm);
                encoder.set_bytes(20, bp_tail.as_bytes());
                encoder.set_bytes(21, lane_meta_bytes);
                encoder.set_bytes(22, lane_max_pages_bytes);
            } else {
                encoder.set_bytes(19, bp_tail.as_bytes());
                encoder.set_bytes(20, lane_meta_bytes);
                encoder.set_bytes(21, lane_max_pages_bytes);
            }
            encoder.dispatch_threadgroups(
                b8_kernel,
                base_cfg.num_kv_heads * tail_splits * max_q_blocks,
                lanes.len(),
                threads_per_tg,
            )?;
            vt
        }
    };

    if total_splits > 1 {
        encode_relpos_int8_split_reduce(
            encoder,
            scratch,
            reduce_meta.sinks,
            reduce_meta.attn_gate,
            dst_out,
            reduce_meta.base_params,
            base_cfg.num_q_heads,
            base_cfg.num_queries,
            out_f16.map(|(_, pr)| pr),
        )?;
    }
    Ok(())
}

/// Per-lane geometry for [`encode_pack_relpos_gpu_tree_inputs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelPosGpuTreePackLane {
    /// Fixed verification width reserved for this lane (`1..=16`).
    pub fixed_width: usize,
    /// Starting row index for this lane inside contiguous `token_ids`.
    pub row_offset: usize,
    /// Logical sequence position (`start_step`) at which this round's tree begins.
    pub start_step: usize,
    /// ShortConv ring slot count for this lane (`>= 1`).
    pub ring_slots: usize,
}

/// Borrowed GPU buffers for [`encode_pack_relpos_gpu_tree_inputs`].
#[derive(Clone, Copy)]
pub struct RelPosGpuTreePackBuffers<'a> {
    pub verify_tokens: &'a Buffer,
    pub verify_parent: &'a Buffer,
    pub verify_depths: &'a Buffer,
    pub verify_anc_masks: &'a Buffer,
    pub verify_width: &'a Buffer,
    pub token_ids: &'a Buffer,
    pub tree_attn_meta: &'a Buffer,
    pub tree_sconv_slots: &'a Buffer,
}

/// Encode `pack_relpos_gpu_tree_inputs` (`1` threadgroup of `32` threads) to pack
/// `draft_select_tree_gpu` outputs directly into contiguous `token_ids`,
/// `tree_attn_meta`, and `tree_sconv_slots` with zero CPU readback.
pub fn encode_pack_relpos_gpu_tree_inputs(
    encoder: &Encoder<'_>,
    lanes: &[RelPosGpuTreePackLane],
    buffers: RelPosGpuTreePackBuffers<'_>,
) -> Result<(), GpuError> {
    if lanes.is_empty() {
        return Err(GpuError::Encode(
            "pack_relpos_gpu_tree_inputs requires at least 1 lane".to_owned(),
        ));
    }
    if lanes.len() > MAX_BATCHED_STATE_LANES {
        return Err(GpuError::Encode(format!(
            "pack_relpos_gpu_tree_inputs supports at most {MAX_BATCHED_STATE_LANES} lanes, got {}",
            lanes.len()
        )));
    }
    let mut max_token_end = 0usize;
    let mut lane_params = BatchedLaneMeta::zeroed();
    for (idx, lane) in lanes.iter().enumerate() {
        if lane.fixed_width == 0 || lane.fixed_width > DRAFT_SELECT_MAX_WIDTH {
            return Err(GpuError::Encode(format!(
                "pack_relpos_gpu_tree_inputs lane {idx} fixed_width {} must be in 1..={DRAFT_SELECT_MAX_WIDTH}",
                lane.fixed_width
            )));
        }
        if lane.ring_slots == 0 {
            return Err(GpuError::Encode(format!(
                "pack_relpos_gpu_tree_inputs lane {idx} requires ring_slots >= 1"
            )));
        }
        let end = lane
            .row_offset
            .checked_add(lane.fixed_width)
            .ok_or_else(|| {
                GpuError::Encode("pack_relpos_gpu_tree_inputs row_offset overflow".into())
            })?;
        max_token_end = max_token_end.max(end);
        let fixed_w_u32 = u32::try_from(lane.fixed_width)
            .map_err(|_| GpuError::Encode("fixed_width exceeds u32".into()))?;
        let row_off_u32 = u32::try_from(lane.row_offset)
            .map_err(|_| GpuError::Encode("row_offset exceeds u32".into()))?;
        let start_step_u32 = u32::try_from(lane.start_step)
            .map_err(|_| GpuError::Encode("start_step exceeds u32".into()))?;
        let ring_slots_u32 = u32::try_from(lane.ring_slots)
            .map_err(|_| GpuError::Encode("ring_slots exceeds u32".into()))?;
        lane_params.lanes[idx] = [fixed_w_u32, row_off_u32, start_step_u32, ring_slots_u32];
    }

    let tree_elems = lanes.len() * DRAFT_SELECT_MAX_WIDTH;
    check_buf_bytes(buffers.verify_tokens, tree_elems * 4, "verify_tokens")?;
    check_buf_bytes(buffers.verify_parent, tree_elems * 4, "verify_parent")?;
    check_buf_bytes(buffers.verify_depths, tree_elems * 4, "verify_depths")?;
    check_buf_bytes(buffers.verify_anc_masks, tree_elems * 4, "verify_anc_masks")?;
    check_buf_bytes(buffers.verify_width, lanes.len() * 4, "verify_width")?;
    check_buf_bytes(buffers.token_ids, max_token_end * 4, "token_ids")?;
    check_buf_bytes(
        buffers.tree_attn_meta,
        lanes.len() * MAX_SHORTCONV_BATCHED_ROWS * 8,
        "tree_attn_meta",
    )?;
    check_buf_bytes(
        buffers.tree_sconv_slots,
        lanes.len() * MAX_SHORTCONV_BATCHED_ROWS * 16,
        "tree_sconv_slots",
    )?;

    encoder.bind(0, buffers.verify_tokens);
    encoder.bind(1, buffers.verify_parent);
    encoder.bind(2, buffers.verify_depths);
    encoder.bind(3, buffers.verify_anc_masks);
    encoder.bind(4, buffers.verify_width);
    encoder.bind(5, buffers.token_ids);
    encoder.bind(6, buffers.tree_attn_meta);
    encoder.bind(7, buffers.tree_sconv_slots);
    encoder.set_bytes(8, lane_params.as_bytes_for(lanes.len()));
    encoder.set_u32x4(
        9,
        [lanes.len() as u32, MAX_SHORTCONV_BATCHED_ROWS as u32, 0, 0],
    );
    encoder.dispatch_threadgroups(
        PACK_RELPOS_GPU_TREE_INPUTS_KERNEL,
        1,
        1,
        PACK_RELPOS_GPU_TREE_TG_THREADS,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_pool::KvPoolLayout;
    use crate::nn::loop_ops::{required_loop_ops_kernels, RelPosBiasLaunch};

    fn prng_f32(len: usize, mut state: u64, scale: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = ((state >> 40) as f32) * (1.0 / ((1u32 << 24) as f32));
            out.push((u * 2.0 - 1.0) * scale);
        }
        out
    }

    fn f32_bytes(xs: &[f32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    }

    fn u32_bytes(xs: &[u32]) -> Vec<u8> {
        let mut b = Vec::with_capacity(xs.len() * 4);
        for &x in xs {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b
    }

    fn read_f32(buf: &Buffer, len: usize) -> Vec<f32> {
        let mut xs = buf.read_f32().expect("read f32 buffer");
        xs.truncate(len);
        xs
    }

    fn upload_bytes(dev: &Device, data: &[u8]) -> Buffer {
        dev.buffer_from_bytes(data).expect("upload buffer")
    }

    /// Populate a realistic INT8 paged KV pool with non-trivial per-page/per-token
    /// scales and codes, supporting arbitrary page-table permutations.
    fn populate_int8_pool(
        layout: KvPoolLayout,
        attn_layer: usize,
        num_phys_pages: usize,
        page_table: &[u32],
        total_tokens: usize,
        seed: u64,
    ) -> Vec<u8> {
        let mut pool = vec![0u8; num_phys_pages * layout.slot_bytes()];
        let kv_dim = layout.kv_heads * layout.head_dim;
        let k_off = layout.k_offset(attn_layer) as usize;
        let k_sc_off = layout.k_scale_offset(attn_layer) as usize;
        let v_off = layout.v_offset(attn_layer) as usize;
        let v_sc_off = layout.v_scale_offset(attn_layer) as usize;

        // Deterministic fast PRNG per token without allocating gigabytes of f32s for 64K KV.
        let mut state = seed;
        let mut next_u32 = || -> u32 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as u32
        };

        for t in 0..total_tokens {
            let pg = t / layout.page_size;
            let in_pg = t % layout.page_size;
            let phys = page_table[pg] as usize;
            let slot_base = phys * layout.slot_bytes();
            for kvh in 0..layout.kv_heads {
                // Keep K/V magnitudes realistic (~0.35 RMS) with distinct per-token scales.
                // Give the trailing 16 slots slightly stronger scales so causal/tree tail
                // tokens carry realistic softmax mass (exercising `anc_masks` strictly).
                let tail_boost = if t + 16 >= total_tokens {
                    3.5f32
                } else {
                    1.0f32
                };
                let ks =
                    (0.004f32 + ((next_u32() & 0xFF) as f32) * (0.008f32 / 255.0f32)) * tail_boost;
                let vs =
                    (0.005f32 + ((next_u32() & 0xFF) as f32) * (0.010f32 / 255.0f32)) * tail_boost;
                let sc_idx = (in_pg * layout.kv_heads + kvh) * 4;
                pool[slot_base + k_sc_off + sc_idx..slot_base + k_sc_off + sc_idx + 4]
                    .copy_from_slice(&ks.to_le_bytes());
                pool[slot_base + v_sc_off + sc_idx..slot_base + v_sc_off + sc_idx + 4]
                    .copy_from_slice(&vs.to_le_bytes());

                let elem_base = in_pg * kv_dim + kvh * layout.head_dim;
                for d in 0..layout.head_dim {
                    let r = next_u32();
                    let kc = (((r & 0xFF) as i32) - 128).clamp(-127, 127) as i8;
                    let vc = ((((r >> 8) & 0xFF) as i32) - 128).clamp(-127, 127) as i8;
                    pool[slot_base + k_off + elem_base + d] = kc as u8;
                    pool[slot_base + v_off + elem_base + d] = vc as u8;
                }
            }
        }
        pool
    }

    /// Exact FP32 CPU reference for paged INT8 RelPos attention (causal or tree-masked).
    #[allow(clippy::too_many_arguments)]
    fn cpu_relpos_paged_int8_ref(
        q: &[f32],
        pool: &[u8],
        layout: KvPoolLayout,
        attn_layer: usize,
        page_table: &[u32],
        r_queries: &[f32],
        rel_proj: &[f32],
        q_scale: &[f32],
        r_scale: &[f32],
        sinks: &[f32],
        attn_gate: &[f32],
        num_queries: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        start_pos: usize,
        window_size: Option<usize>,
        d_rel: usize,
        rel_extent: usize,
        qk_clip_th: f32,
        rel_clip_th: f32,
        log_scale: Option<(usize, f32)>,
        tree_meta: Option<&[(u32, u32)]>,
        quantize_q_i8: bool,
    ) -> Vec<f32> {
        let hd = layout.head_dim;
        let q_dim = num_q_heads * hd;
        let kv_dim = num_kv_heads * hd;
        let n_rep = num_q_heads / num_kv_heads;
        let k_off = layout.k_offset(attn_layer) as usize;
        let k_sc_off = layout.k_scale_offset(attn_layer) as usize;
        let v_off = layout.v_offset(attn_layer) as usize;
        let v_sc_off = layout.v_scale_offset(attn_layer) as usize;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();

        let mut out = vec![0.0f32; num_queries * q_dim];
        let phys_end = start_pos + num_queries;

        for qi in 0..num_queries {
            let (d_q, anc_mask) = match tree_meta {
                Some(tm) => (tm[qi].0 as usize, tm[qi].1),
                None => (qi, u32::MAX),
            };
            let pos = start_pos + d_q;
            let my_k_end = pos + 1;
            let my_k_start = match window_size {
                Some(w) if my_k_end > w => my_k_end - w,
                _ => 0,
            };
            let tau = match log_scale {
                Some((nf, alpha)) => {
                    1.0f32 + alpha * (((pos + 1) as f32 / nf as f32).max(1.0)).ln()
                }
                None => 1.0f32,
            };

            let scan_start = if tree_meta.is_some() {
                my_k_start.min(start_pos)
            } else {
                my_k_start
            };
            let scan_end = if tree_meta.is_some() {
                phys_end
            } else {
                my_k_end.min(phys_end)
            };

            for h in 0..num_q_heads {
                let kvh = h / n_rep;
                let q_base = qi * q_dim + h * hd;
                let mut qv = vec![0.0f32; hd];
                let mut q_sq = 0.0f32;
                for d in 0..hd {
                    let val = q[q_base + d] * q_scale[h * hd + d];
                    qv[d] = val;
                    q_sq += val * val;
                }
                let q_fac =
                    tau * inv_sqrt_hd * (qk_clip_th / (q_sq.sqrt() + 1.0e-6f32)).min(1.0f32);
                for x in &mut qv {
                    *x *= q_fac;
                }
                if quantize_q_i8 {
                    let q_amax = qv.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let q_sc = if q_amax > 1.0e-12 {
                        q_amax / 127.0
                    } else {
                        0.0
                    };
                    let inv_q = if q_amax > 1.0e-12 {
                        127.0 / q_amax
                    } else {
                        0.0
                    };
                    for x in &mut qv {
                        let qi8 = (*x * inv_q).round_ties_even().clamp(-127.0, 127.0) as i8;
                        *x = (qi8 as f32) * q_sc;
                    }
                }

                let r_base = qi * num_q_heads * d_rel + h * d_rel;
                let mut rv = vec![0.0f32; d_rel];
                let mut r_sq = 0.0f32;
                for rc in 0..d_rel {
                    let val = r_queries[r_base + rc] * r_scale[h * d_rel + rc];
                    rv[rc] = val;
                    r_sq += val * val;
                }
                let r_fac = tau * (rel_clip_th / (r_sq.sqrt() + 1.0e-6f32)).min(1.0f32);
                for x in &mut rv {
                    *x *= r_fac;
                }

                // Online FP64 softmax accumulation for clean ground-truth reference.
                let mut running_max = f64::from(sinks[qi * num_q_heads + h]);
                let mut running_sum = 1.0f64;
                let mut acc = vec![0.0f64; hd];

                for key in scan_start..scan_end {
                    let (key_ok, dist) = if let Some(tm) = tree_meta {
                        if key < start_pos {
                            if key >= my_k_start && key <= pos {
                                (true, pos - key)
                            } else {
                                (false, 0)
                            }
                        } else {
                            let tj = key - start_pos;
                            if tj < num_queries && ((anc_mask >> tj) & 1) != 0 {
                                let k_log = start_pos + tm[tj].0 as usize;
                                if k_log >= my_k_start && k_log <= pos {
                                    (true, pos - k_log)
                                } else {
                                    (false, 0)
                                }
                            } else {
                                (false, 0)
                            }
                        }
                    } else if key >= my_k_start && key <= pos {
                        (true, pos - key)
                    } else {
                        (false, 0)
                    };
                    if !key_ok {
                        continue;
                    }

                    let pg = key / layout.page_size;
                    let in_pg = key % layout.page_size;
                    let phys = page_table[pg] as usize;
                    let slot_base = phys * layout.slot_bytes();
                    let sc_idx = (in_pg * num_kv_heads + kvh) * 4;
                    let ks = f32::from_le_bytes(
                        pool[slot_base + k_sc_off + sc_idx..slot_base + k_sc_off + sc_idx + 4]
                            .try_into()
                            .unwrap(),
                    );
                    let vs = f32::from_le_bytes(
                        pool[slot_base + v_sc_off + sc_idx..slot_base + v_sc_off + sc_idx + 4]
                            .try_into()
                            .unwrap(),
                    );
                    let elem_base = in_pg * kv_dim + kvh * hd;
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        let kc = pool[slot_base + k_off + elem_base + d] as i8;
                        dot += f64::from(qv[d]) * (f64::from(kc) * f64::from(ks));
                    }
                    if dist < rel_extent {
                        for rc in 0..d_rel {
                            dot += f64::from(rv[rc]) * f64::from(rel_proj[rc * rel_extent + dist]);
                        }
                    }

                    if dot > running_max {
                        let factor = (running_max - dot).exp();
                        running_max = dot;
                        running_sum = running_sum * factor + 1.0;
                        for d in 0..hd {
                            let vc = pool[slot_base + v_off + elem_base + d] as i8;
                            acc[d] = acc[d] * factor + f64::from(vc) * f64::from(vs);
                        }
                    } else {
                        let w = (dot - running_max).exp();
                        running_sum += w;
                        for d in 0..hd {
                            let vc = pool[slot_base + v_off + elem_base + d] as i8;
                            acc[d] += w * f64::from(vc) * f64::from(vs);
                        }
                    }
                }

                let inv_d = if running_sum > 0.0 {
                    1.0 / running_sum
                } else {
                    0.0
                };
                for d in 0..hd {
                    let g = attn_gate[q_base + d];
                    let sig = 1.0f32 / (1.0f32 + (-g).exp());
                    out[q_base + d] = (acc[d] * inv_d) as f32 * sig;
                }
            }
        }
        out
    }

    fn build_branching_tree_meta(num_queries: usize) -> Vec<(u32, u32)> {
        // Multi-branch speculative tree with 2 sibling branches off root (depth 0),
        // exercising both ancestor visibility and sibling exclusion (`anc_mask`).
        let mut meta = Vec::with_capacity(num_queries);
        for i in 0..num_queries {
            if i == 0 {
                meta.push((0, 1u32 << 0));
            } else if i % 2 == 1 {
                // Odd branch: 0 -> 1 -> 3 -> 5 -> ...
                let depth = i.div_ceil(2) as u32;
                let mut mask = 1u32 << 0;
                let mut k = 1;
                while k <= i {
                    mask |= 1u32 << k;
                    k += 2;
                }
                meta.push((depth, mask));
            } else {
                // Even branch: 0 -> 2 -> 4 -> 6 -> ...
                let depth = (i / 2) as u32;
                let mut mask = 1u32 << 0;
                let mut k = 2;
                while k <= i {
                    mask |= 1u32 << k;
                    k += 2;
                }
                meta.push((depth, mask));
            }
        }
        meta
    }

    #[allow(clippy::too_many_arguments)]
    fn check_relpos_parity(
        got: &[f32],
        fp64_ref: &[f32],
        q8_ref: &[f32],
        tol_abs: f32,
        tol_rel: f32,
        q8_tol_abs: f32,
        q8_tol_rel: f32,
        label: &str,
    ) -> (f32, f32) {
        let mut worst_fp64 = 0.0f32;
        let mut worst_q8 = 0.0f32;
        for ((&g, &r64), &rq8) in got.iter().zip(fp64_ref.iter()).zip(q8_ref.iter()) {
            assert!(g.is_finite(), "{label}: non-finite GPU output {g}");
            let d64 = (g - r64).abs();
            let dq8 = (g - rq8).abs();
            let lim64 = tol_abs.max(tol_rel * r64.abs());
            let limq8 = q8_tol_abs.max(q8_tol_rel * rq8.abs());
            assert!(
                d64 <= lim64,
                "{label}: FP64 parity exceeded ({d64:.6} > {lim64:.6}, got={g:.6}, ref={r64:.6})"
            );
            assert!(
                dq8 <= limq8,
                "{label}: INT8-Q parity exceeded ({dq8:.6} > {limq8:.6}, got={g:.6}, q8_ref={rq8:.6})"
            );
            worst_fp64 = worst_fp64.max(d64);
            worst_q8 = worst_q8.max(dq8);
        }
        (worst_fp64, worst_q8)
    }

    #[test]
    fn choose_relpos_int8_tensor_splits_scales_across_cores_and_scratch() {
        // Verify `relpos_int8_split_q_blocks` across BQ=32 and BQ=64 boundaries (GQA=3):
        assert_eq!(relpos_int8_split_q_blocks(1, 3), 1);
        assert_eq!(relpos_int8_split_q_blocks(8, 3), 1);
        assert_eq!(relpos_int8_split_q_blocks(10, 3), 1);
        assert_eq!(relpos_int8_split_q_blocks(11, 3), 1);
        assert_eq!(relpos_int8_split_q_blocks(16, 3), 1);
        assert_eq!(relpos_int8_split_q_blocks(21, 3), 1);
        assert_eq!(relpos_int8_split_q_blocks(22, 3), 2);
        assert_eq!(relpos_int8_split_q_blocks(145, 3), 7);

        // 8 KV heads, 1 lane, M=8 (q_blocks=1), KV=75K (2344 pages), 448 slots:
        // targets 160 TGs -> 20 splits (160 TGs = 4 x 40 cores).
        let (splits_m8, pps_m8) = choose_relpos_int8_tensor_splits(8, 1, 1, 2344, 8, 256);
        assert_eq!(splits_m8, 20);
        assert!(pps_m8 * splits_m8 >= 2344);

        // 8 KV heads, 1 lane, M=16 with BQ=64 (q_blocks=1) and 448 slots -> 20 splits!
        let (splits_m16_bq64, pps_m16_bq64) =
            choose_relpos_int8_tensor_splits(8, 1, 1, 2344, 16, 448);
        assert_eq!(splits_m16_bq64, 20);
        assert!(pps_m16_bq64 * splits_m16_bq64 >= 2344);

        // 8 KV heads, 1 lane, q_blocks=2, KV=75K:
        // base_groups=16 -> 10 splits (160 TGs = 4 x 40 cores).
        let (splits_m16, pps_m16) = choose_relpos_int8_tensor_splits(8, 1, 2, 2344, 16, 256);
        assert_eq!(splits_m16, 10);
        assert!(pps_m16 * splits_m16 >= 2344);

        // 8 KV heads, 2 lanes, M_l=16 with BQ=64 (total=32, max_q_blocks=1), KV=75K, 448 slots:
        // base_groups=16 -> 10 splits (160 TGs = 4 x 40 cores).
        let (splits_b2, pps_b2) = choose_relpos_int8_tensor_splits(8, 2, 1, 2344, 32, 448);
        assert_eq!(splits_b2, 10);
        assert!(pps_b2 * splits_b2 >= 2344);

        // Saturated base_groups >= 40 on SWA-1024 (e.g. Q=145 -> base_groups=56, 37 pages):
        // avoids fine-grained splitting (< 32 pages/split) -> splits = 1 (zero split_reduce!).
        let (splits_swa, pps_swa) = choose_relpos_int8_tensor_splits(8, 1, 7, 37, 145, 580);
        assert_eq!(splits_swa, 1);
        assert_eq!(pps_swa, 37);

        // Tight scratch caps splits safely.
        let (splits_tight, _) = choose_relpos_int8_tensor_splits(8, 1, 1, 2344, 16, 32);
        assert_eq!(splits_tight, 2);

        // Long-context (`>= 16K`) wave-quantization splitting on large query grids (`M = 256..1024`):
        // M=256 (base=96) -> s=3 (288 TGs, 90% of 2x160 waves)
        let (s_256, _) = choose_relpos_int8_tensor_splits(8, 1, 12, 2200, 256, 6144);
        assert_eq!(s_256, 3);
        // M=384 (base=144) -> s=1 (already 90% of 1x160 wave, zero split_reduce!)
        let (s_384, _) = choose_relpos_int8_tensor_splits(8, 1, 18, 2200, 384, 6144);
        assert_eq!(s_384, 1);
        // M=512 (base=192) -> s=3 (576 TGs, 90% of 4x160 waves)
        let (s_512, _) = choose_relpos_int8_tensor_splits(8, 1, 24, 2200, 512, 6144);
        assert_eq!(s_512, 3);
        // M=1024 (base=384) -> s=2 (768 TGs, 96% of 5x160 waves)
        let (s_1024, _) = choose_relpos_int8_tensor_splits(8, 1, 48, 2200, 1024, 6144);
        assert_eq!(s_1024, 2);
        // Short context (kv=4096, 144 pages < 512) stays unsplit (s=1) at M=512 -> zero 8K regression!
        let (s_4k_512, _) = choose_relpos_int8_tensor_splits(8, 1, 24, 144, 512, 6144);
        assert_eq!(s_4k_512, 1);
    }

    #[test]
    fn relpos_paged_int8_tensor_gqa_split_parity_and_negative_controls() {
        // `populate_int8_pool` boosts trailing 16 K/V scales by `3.5x` (`|K| <= 5.33`,
        // `|V| <= 6.67`) so sibling/ancestor masking carries heavy softmax weight;
        // symmetric `INT8` `Q` (`[-127, 127]`) + `bfloat` `P * v_scale` (`2^-7` step)
        // stays within `<= 3.0e-2` abs vs unquantized FP64 and `<= 1.5e-2` vs INT8-Q FP64.
        const TOLERANCE_ABS: f32 = 3.0e-2;
        const TOLERANCE_ABS_F16: f32 = 3.2e-2;
        const TOLERANCE_REL: f32 = 2.5e-2;
        const Q8_TOLERANCE_ABS: f32 = 1.5e-2;
        const Q8_TOLERANCE_ABS_F16: f32 = 1.8e-2;
        const Q8_TOLERANCE_REL: f32 = 1.2e-2;

        let mut kernels = required_loop_ops_kernels();
        for &k in RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        let Ok(dev) = Device::open(&kernels) else {
            return;
        };
        if !dev.supports_relpos_paged_int8_tensor_gqa_split_hd128() {
            return;
        }

        let num_q_heads = 24usize;
        let num_kv_heads = 8usize;
        let head_dim = 128usize;
        let d_rel = 16usize;
        let rel_extent = 1024usize;
        let page_size = 32usize;
        let qk_clip_th = 22.627417f32;
        let rel_clip_th = 8.0f32;
        let log_scale = Some((8192usize, 0.1f32));
        let layout = KvPoolLayout::new(KvFormat::Int8, 1, page_size, num_kv_heads, head_dim)
            .expect("valid int8 pool layout");

        let q_scale = prng_f32(num_q_heads * head_dim, 0x1111, 0.5)
            .into_iter()
            .map(|x| x.abs() + 0.5)
            .collect::<Vec<_>>();
        let r_scale = prng_f32(num_q_heads * d_rel, 0x2222, 0.5)
            .into_iter()
            .map(|x| x.abs() + 0.5)
            .collect::<Vec<_>>();
        let rel_proj = prng_f32(d_rel * rel_extent, 0x3333, 0.35);

        let q_scale_buf = upload_bytes(&dev, &f32_bytes(&q_scale));
        let r_scale_buf = upload_bytes(&dev, &f32_bytes(&r_scale));
        let rel_proj_buf = upload_bytes(&dev, &f32_bytes(&rel_proj));

        let max_slots_per_head = 512usize;
        let partial_v = dev
            .buffer(max_slots_per_head * num_q_heads * head_dim * 4)
            .unwrap();
        let partial_ml = dev
            .buffer(max_slots_per_head * num_q_heads * 2 * 4)
            .unwrap();
        let scratch = RelPosAttnSplitScratch {
            partial_v: &partial_v,
            partial_ml: &partial_ml,
            max_slots_per_head,
        };

        // 1. Single-lane parity matrix across BQ=32 (M=2, 8) and BQ=64 (M=11, 16, 17, 21, 32)
        //    covering non-32-aligned KV (0, 1, 31, 32, 33, 512, 4096, 70000), SWA-1024, causal & tree.
        let cases: &[(usize, usize, bool, Option<usize>)] = &[
            (0, 2, true, None),
            (1, 11, true, None),
            (31, 8, true, None),
            (32, 16, true, None),
            (33, 17, true, None),
            (512, 21, true, None),
            (512, 32, true, None),
            (4096, 8, false, None),
            (4096, 11, false, None),
            (4096, 16, false, None),
            (4096, 21, false, Some(1024)),
            (4096, 8, true, None),
            (4096, 16, true, None),
            (4096, 16, true, Some(1024)),
            (70_000, 8, false, None),
            (70_000, 16, true, None),
        ];

        for &(start_pos, num_queries, is_tree, window_size) in cases {
            let total_tokens = start_pos + num_queries;
            let num_pages = total_tokens.div_ceil(page_size);
            // Non-trivial reversed/permuted page table to catch any linear-addressing bug.
            let page_table: Vec<u32> = (0..num_pages)
                .map(|i| ((i * 37 + 13) % num_pages) as u32)
                .collect();
            // Ensure bijection when gcd(37, num_pages) != 1 by using simple reversal instead.
            let page_table: Vec<u32> = if num_pages.is_multiple_of(37) {
                (0..num_pages).rev().map(|i| i as u32).collect()
            } else {
                page_table
            };
            let pool_bytes = populate_int8_pool(
                layout,
                0,
                num_pages,
                &page_table,
                total_tokens,
                0xA5A5_0000 ^ (start_pos as u64) ^ ((num_queries as u64) << 16),
            );
            let q = prng_f32(
                num_queries * num_q_heads * head_dim,
                0x4444 ^ start_pos as u64,
                0.8,
            );
            let r_q = prng_f32(
                num_queries * num_q_heads * d_rel,
                0x5555 ^ num_queries as u64,
                0.6,
            );
            let sinks = prng_f32(num_queries * num_q_heads, 0x6666, 0.5);
            let attn_gate = prng_f32(num_queries * num_q_heads * head_dim, 0x7777, 1.2);
            let tree_vec = is_tree.then(|| build_branching_tree_meta(num_queries));

            let pool_buf = upload_bytes(&dev, &pool_bytes);
            let pt_buf = upload_bytes(&dev, &u32_bytes(&page_table));
            let q_buf = upload_bytes(&dev, &f32_bytes(&q));
            let r_q_buf = upload_bytes(&dev, &f32_bytes(&r_q));
            let sinks_buf = upload_bytes(&dev, &f32_bytes(&sinks));
            let gate_buf = upload_bytes(&dev, &f32_bytes(&attn_gate));
            let out_buf = dev.buffer(q.len() * 4).unwrap();
            let tm_buf = tree_vec.as_ref().map(|tm| {
                let mut flat = Vec::with_capacity(tm.len() * 2);
                for &(d, m) in tm {
                    flat.push(d);
                    flat.push(m);
                }
                upload_bytes(&dev, &u32_bytes(&flat))
            });

            let launch = RelPosPagedAttentionLaunch {
                num_queries,
                num_q_heads,
                num_kv_heads,
                head_dim,
                start_pos,
                window_size,
                layout,
                attn_layer: 0,
                pool: &pool_buf,
                page_table: &pt_buf,
                max_pages: num_pages,
                q: &q_buf,
                f32_batch_kv: None,
                qk_clip: Some((qk_clip_th, Some(&q_scale_buf), false)),
                value_rms_norm_eps: None,
                rel_pos: Some(RelPosBiasLaunch {
                    r_queries: &r_q_buf,
                    rel_proj: &rel_proj_buf,
                    rel_dim: d_rel,
                    rel_extent,
                    clip_threshold: Some(rel_clip_th),
                    clip_scale: Some(&r_scale_buf),
                }),
                sinks: Some(&sinks_buf),
                attn_gate: Some(&gate_buf),
                log_scale,
                out: &out_buf,
            };

            let enc = dev.encode().unwrap();
            encode_relpos_paged_int8_tensor_gqa_split(&enc, launch, scratch, tm_buf.as_ref())
                .unwrap();
            enc.finish().unwrap();

            let gpu_out = read_f32(&out_buf, q.len());
            let cpu_ref = cpu_relpos_paged_int8_ref(
                &q,
                &pool_bytes,
                layout,
                0,
                &page_table,
                &r_q,
                &rel_proj,
                &q_scale,
                &r_scale,
                &sinks,
                &attn_gate,
                num_queries,
                num_q_heads,
                num_kv_heads,
                start_pos,
                window_size,
                d_rel,
                rel_extent,
                qk_clip_th,
                rel_clip_th,
                log_scale,
                tree_vec.as_deref(),
                false,
            );
            let cpu_q8_ref = cpu_relpos_paged_int8_ref(
                &q,
                &pool_bytes,
                layout,
                0,
                &page_table,
                &r_q,
                &rel_proj,
                &q_scale,
                &r_scale,
                &sinks,
                &attn_gate,
                num_queries,
                num_q_heads,
                num_kv_heads,
                start_pos,
                window_size,
                d_rel,
                rel_extent,
                qk_clip_th,
                rel_clip_th,
                log_scale,
                tree_vec.as_deref(),
                true,
            );
            let (max_abs, max_q8) = check_relpos_parity(
                &gpu_out,
                &cpu_ref,
                &cpu_q8_ref,
                TOLERANCE_ABS,
                TOLERANCE_REL,
                Q8_TOLERANCE_ABS,
                Q8_TOLERANCE_REL,
                &format!(
                    "single KV={start_pos} M={num_queries} tree={is_tree} win={window_size:?}"
                ),
            );
            eprintln!(
                "  PASS KV={start_pos} M={num_queries} tree={is_tree} win={window_size:?}: fp64_abs={max_abs:.6e}, q8_abs={max_q8:.6e}"
            );

            // Negative controls on (KV=4096, M=16, tree=true, global):
            if start_pos == 4096 && num_queries == 16 && is_tree && window_size.is_none() {
                // A) Corrupted `anc_masks` MUST fail parity (`max_abs > 1e-2`).
                let mut bad_tm = tree_vec.clone().unwrap();
                for (i, entry) in bad_tm.iter_mut().enumerate().skip(1) {
                    // Expose sibling bit and drop root ancestor bit 0.
                    entry.1 = (entry.1 ^ 1u32) | (1u32 << ((i ^ 1).min(num_queries - 1)));
                }
                let mut flat_bad = Vec::with_capacity(bad_tm.len() * 2);
                for &(d, m) in &bad_tm {
                    flat_bad.push(d);
                    flat_bad.push(m);
                }
                let bad_tm_buf = upload_bytes(&dev, &u32_bytes(&flat_bad));
                let bad_out_buf = dev.buffer(q.len() * 4).unwrap();
                let mut bad_launch = launch;
                bad_launch.out = &bad_out_buf;
                let enc = dev.encode().unwrap();
                encode_relpos_paged_int8_tensor_gqa_split(
                    &enc,
                    bad_launch,
                    scratch,
                    Some(&bad_tm_buf),
                )
                .unwrap();
                enc.finish().unwrap();
                let bad_out = read_f32(&bad_out_buf, q.len());
                let bad_anc_diff = bad_out
                    .iter()
                    .zip(cpu_ref.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    bad_anc_diff > 1.0e-2,
                    "negative control (corrupted anc_masks) must diverge > 1e-2, got {bad_anc_diff:.6}"
                );

                // B) Corrupted `rel_proj` MUST fail parity (`max_abs > 1e-2`).
                let bad_rel_proj: Vec<f32> = rel_proj.iter().map(|&x| -x * 3.0).collect();
                let bad_rel_buf = upload_bytes(&dev, &f32_bytes(&bad_rel_proj));
                let bad_rel_out_buf = dev.buffer(q.len() * 4).unwrap();
                let mut bad_rel_launch = launch;
                bad_rel_launch.out = &bad_rel_out_buf;
                bad_rel_launch.rel_pos = Some(RelPosBiasLaunch {
                    r_queries: &r_q_buf,
                    rel_proj: &bad_rel_buf,
                    rel_dim: d_rel,
                    rel_extent,
                    clip_threshold: Some(rel_clip_th),
                    clip_scale: Some(&r_scale_buf),
                });
                let enc = dev.encode().unwrap();
                encode_relpos_paged_int8_tensor_gqa_split(
                    &enc,
                    bad_rel_launch,
                    scratch,
                    tm_buf.as_ref(),
                )
                .unwrap();
                enc.finish().unwrap();
                let bad_rel_out = read_f32(&bad_rel_out_buf, q.len());
                let bad_rel_diff = bad_rel_out
                    .iter()
                    .zip(cpu_ref.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    bad_rel_diff > 1.0e-2,
                    "negative control (corrupted rel_pos) must diverge > 1e-2, got {bad_rel_diff:.6}"
                );
            }
        }

        // 2. Multi-lane `b8` batched parity across BQ=32 (`2x8`) and BQ=64 (`2x11`, `2x16`, `3-lane 16+8+1`),
        //    covering causal & tree-masked, F32 & poisoned F16 out, non-32-aligned KV, and 70K KV.
        type LaneBatchSpec = (usize, usize, Option<usize>);
        let batch_configs: &[(&[LaneBatchSpec], bool)] = &[
            (&[(4096, 8, None), (2048, 8, None)], true),
            (&[(512, 11, None), (33, 11, None)], true),
            (&[(4096, 16, None), (512, 16, Some(1024))], true),
            (&[(512, 24, None), (1024, 32, Some(1024))], true),
            (&[(70_000, 16, None), (4096, 16, None)], false),
            (&[(512, 16, None), (31, 8, None), (0, 1, None)], true),
        ];
        let q_dim = num_q_heads * head_dim;
        let r_dim = num_q_heads * d_rel;
        for &(lane_specs, run_both_tree_modes) in batch_configs {
            let mut page_tables: Vec<Vec<u32>> = Vec::with_capacity(lane_specs.len());
            let mut page_offsets: Vec<usize> = Vec::with_capacity(lane_specs.len());
            let mut total_pool_pages = 0usize;
            let mut total_batch = 0usize;
            for &(l_start, l_rows, _) in lane_specs {
                let l_pages = (l_start + l_rows).div_ceil(page_size).max(1);
                page_offsets.push(total_pool_pages);
                let pt: Vec<u32> = (0..l_pages)
                    .rev()
                    .map(|i| (total_pool_pages + i) as u32)
                    .collect();
                page_tables.push(pt);
                total_pool_pages += l_pages;
                total_batch += l_rows;
            }
            let mut pool_bn = vec![0u8; total_pool_pages * layout.slot_bytes()];
            for (li, &(l_start, l_rows, _)) in lane_specs.iter().enumerate() {
                let l_pages = page_tables[li].len();
                let local_pt: Vec<u32> = (0..l_pages).rev().map(|i| i as u32).collect();
                let lane_bytes = populate_int8_pool(
                    layout,
                    0,
                    l_pages,
                    &local_pt,
                    l_start + l_rows,
                    0xB1B1_0001 ^ ((li as u64) << 24) ^ (l_start as u64),
                );
                let dst_off = page_offsets[li] * layout.slot_bytes();
                pool_bn[dst_off..dst_off + lane_bytes.len()].copy_from_slice(&lane_bytes);
            }
            let pool_bn_buf = upload_bytes(&dev, &pool_bn);
            let pt_bufs: Vec<Buffer> = page_tables
                .iter()
                .map(|pt| upload_bytes(&dev, &u32_bytes(pt)))
                .collect();

            let q_bn = prng_f32(total_batch * q_dim, 0x8888 ^ (total_batch as u64), 0.8);
            let r_bn = prng_f32(total_batch * r_dim, 0x9999 ^ (total_batch as u64), 0.6);
            let sinks_bn = prng_f32(total_batch * num_q_heads, 0xAAAA, 0.5);
            let gate_bn = prng_f32(total_batch * q_dim, 0xBBBB, 1.2);

            let q_bn_buf = upload_bytes(&dev, &f32_bytes(&q_bn));
            let r_bn_buf = upload_bytes(&dev, &f32_bytes(&r_bn));
            let sinks_bn_buf = upload_bytes(&dev, &f32_bytes(&sinks_bn));
            let gate_bn_buf = upload_bytes(&dev, &f32_bytes(&gate_bn));

            let mut row_off = 0usize;
            let mut slices = Vec::with_capacity(lane_specs.len());
            for (li, &(l_start, l_rows, l_win)) in lane_specs.iter().enumerate() {
                slices.push(RelPosPagedLaneSlice {
                    row_offset: row_off,
                    rows: l_rows,
                    start_pos: l_start,
                    window_size: l_win,
                    page_table: &pt_bufs[li],
                    max_pages: page_tables[li].len(),
                });
                row_off += l_rows;
            }

            let tree_modes: &[bool] = if run_both_tree_modes {
                &[false, true]
            } else {
                &[true]
            };
            for &is_tree in tree_modes {
                let tms: Vec<Option<Vec<(u32, u32)>>> = lane_specs
                    .iter()
                    .map(|&(_, l_rows, _)| is_tree.then(|| build_branching_tree_meta(l_rows)))
                    .collect();
                let tm_buf = if is_tree {
                    let mut flat = vec![0u32; lane_specs.len() * 32 * 2];
                    for (li, tm_opt) in tms.iter().enumerate() {
                        for (i, &(d, m)) in tm_opt.as_ref().unwrap().iter().enumerate() {
                            flat[(li * 32 + i) * 2] = d;
                            flat[(li * 32 + i) * 2 + 1] = m;
                        }
                    }
                    Some(upload_bytes(&dev, &u32_bytes(&flat)))
                } else {
                    None
                };

                let out_bn_buf = dev.buffer(q_bn.len() * 4).unwrap();
                let base_launch = RelPosPagedAttentionLaunch {
                    num_queries: total_batch,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    start_pos: 0,
                    window_size: None,
                    layout,
                    attn_layer: 0,
                    pool: &pool_bn_buf,
                    page_table: &pt_bufs[0],
                    max_pages: page_tables[0].len(),
                    q: &q_bn_buf,
                    f32_batch_kv: None,
                    qk_clip: Some((qk_clip_th, Some(&q_scale_buf), false)),
                    value_rms_norm_eps: None,
                    rel_pos: Some(RelPosBiasLaunch {
                        r_queries: &r_bn_buf,
                        rel_proj: &rel_proj_buf,
                        rel_dim: d_rel,
                        rel_extent,
                        clip_threshold: Some(rel_clip_th),
                        clip_scale: Some(&r_scale_buf),
                    }),
                    sinks: Some(&sinks_bn_buf),
                    attn_gate: Some(&gate_bn_buf),
                    log_scale,
                    out: &out_bn_buf,
                };

                let padded_rows = ((total_batch + 7) & !7) + 8;
                let poison_f16 = [0x00u8, 0x3Cu8].repeat(padded_rows * q_dim);
                let out_bn_f16 = upload_bytes(&dev, &poison_f16);

                let enc = dev.encode().unwrap();
                encode_relpos_paged_int8_tensor_gqa_split_batched(
                    &enc,
                    base_launch,
                    &slices,
                    scratch,
                    tm_buf.as_ref(),
                )
                .unwrap();
                encode_relpos_paged_int8_tensor_gqa_split_batched_f16_out(
                    &enc,
                    base_launch,
                    &slices,
                    scratch,
                    tm_buf.as_ref(),
                    &out_bn_f16,
                    padded_rows,
                )
                .unwrap();
                enc.finish().unwrap();

                let gpu_bn = read_f32(&out_bn_buf, q_bn.len());
                let gpu_bn_f16 = read_f16_as_f32(&out_bn_f16, padded_rows * q_dim);

                let mut full_ref = Vec::with_capacity(q_bn.len());
                let mut full_q8_ref = Vec::with_capacity(q_bn.len());
                let mut r_cursor = 0usize;
                for (li, &(l_start, l_rows, l_win)) in lane_specs.iter().enumerate() {
                    let ref_l = cpu_relpos_paged_int8_ref(
                        &q_bn[r_cursor * q_dim..(r_cursor + l_rows) * q_dim],
                        &pool_bn,
                        layout,
                        0,
                        &page_tables[li],
                        &r_bn[r_cursor * r_dim..(r_cursor + l_rows) * r_dim],
                        &rel_proj,
                        &q_scale,
                        &r_scale,
                        &sinks_bn[r_cursor * num_q_heads..(r_cursor + l_rows) * num_q_heads],
                        &gate_bn[r_cursor * q_dim..(r_cursor + l_rows) * q_dim],
                        l_rows,
                        num_q_heads,
                        num_kv_heads,
                        l_start,
                        l_win,
                        d_rel,
                        rel_extent,
                        qk_clip_th,
                        rel_clip_th,
                        log_scale,
                        tms[li].as_deref(),
                        false,
                    );
                    let q8_l = cpu_relpos_paged_int8_ref(
                        &q_bn[r_cursor * q_dim..(r_cursor + l_rows) * q_dim],
                        &pool_bn,
                        layout,
                        0,
                        &page_tables[li],
                        &r_bn[r_cursor * r_dim..(r_cursor + l_rows) * r_dim],
                        &rel_proj,
                        &q_scale,
                        &r_scale,
                        &sinks_bn[r_cursor * num_q_heads..(r_cursor + l_rows) * num_q_heads],
                        &gate_bn[r_cursor * q_dim..(r_cursor + l_rows) * q_dim],
                        l_rows,
                        num_q_heads,
                        num_kv_heads,
                        l_start,
                        l_win,
                        d_rel,
                        rel_extent,
                        qk_clip_th,
                        rel_clip_th,
                        log_scale,
                        tms[li].as_deref(),
                        true,
                    );
                    full_ref.extend_from_slice(&ref_l);
                    full_q8_ref.extend_from_slice(&q8_l);
                    r_cursor += l_rows;
                }

                let (max_abs, max_q8) = check_relpos_parity(
                    &gpu_bn,
                    &full_ref,
                    &full_q8_ref,
                    TOLERANCE_ABS,
                    TOLERANCE_REL,
                    Q8_TOLERANCE_ABS,
                    Q8_TOLERANCE_REL,
                    &format!("b8 lanes={lane_specs:?} tree={is_tree} F32"),
                );
                let _ = check_relpos_parity(
                    &gpu_bn_f16[..total_batch * q_dim],
                    &full_ref,
                    &full_q8_ref,
                    TOLERANCE_ABS_F16,
                    TOLERANCE_REL,
                    Q8_TOLERANCE_ABS_F16,
                    Q8_TOLERANCE_REL,
                    &format!("b8 lanes={lane_specs:?} tree={is_tree} F16"),
                );
                for (idx, &tail_v) in gpu_bn_f16[total_batch * q_dim..].iter().enumerate() {
                    assert_eq!(
                        tail_v, 0.0,
                        "b8 F16 tail zero-padding failed at lanes={lane_specs:?} tail_idx={idx}"
                    );
                }
                eprintln!(
                    "  PASS b8 lanes={lane_specs:?} tree={is_tree}: fp64_abs={max_abs:.6e}, q8_abs={max_q8:.6e}"
                );

                // Negative control on `2x16` (`gqa64_split_b8` tree): corrupted `anc_masks` MUST fail!
                if is_tree
                    && lane_specs.len() == 2
                    && lane_specs[0].1 == 16
                    && lane_specs[0].0 == 4096
                {
                    let mut bad_flat = vec![0u32; 2 * 32 * 2];
                    for li in 0..2 {
                        for (i, &(d, m)) in tms[li].as_ref().unwrap().iter().enumerate() {
                            let corrupt = if i > 0 {
                                (m ^ 1u32) | (1u32 << ((i ^ 1).min(15)))
                            } else {
                                m
                            };
                            bad_flat[(li * 32 + i) * 2] = d;
                            bad_flat[(li * 32 + i) * 2 + 1] = corrupt;
                        }
                    }
                    let bad_tm_buf = upload_bytes(&dev, &u32_bytes(&bad_flat));
                    let bad_out = dev.buffer(q_bn.len() * 4).unwrap();
                    let enc_bad = dev.encode().unwrap();
                    encode_relpos_paged_int8_tensor_gqa_split_batched(
                        &enc_bad,
                        RelPosPagedAttentionLaunch {
                            out: &bad_out,
                            ..base_launch
                        },
                        &slices,
                        scratch,
                        Some(&bad_tm_buf),
                    )
                    .unwrap();
                    enc_bad.finish().unwrap();
                    let bad_vec = read_f32(&bad_out, q_bn.len());
                    let bad_diff = bad_vec
                        .iter()
                        .zip(full_ref.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        bad_diff > 2.0e-2,
                        "negative control (2x16 gqa64_split_b8 corrupted anc_masks) must diverge > 2e-2, got {bad_diff:.6}"
                    );
                }
            }
        }
    }

    fn f16_to_f32(bits: u16) -> f32 {
        let sign = u32::from(bits >> 15) << 31;
        let exp = u32::from((bits >> 10) & 0x1F);
        let mant = u32::from(bits & 0x03FF);
        if exp == 0 {
            if mant == 0 {
                f32::from_bits(sign)
            } else {
                let v = (mant as f32) * (2.0f32).powi(-24);
                if sign != 0 {
                    -v
                } else {
                    v
                }
            }
        } else if exp == 31 {
            f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
        } else {
            f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
        }
    }

    fn read_f16_as_f32(buf: &Buffer, elem_count: usize) -> Vec<f32> {
        let bytes = buf.read_bytes();
        bytes[..elem_count * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f16_to_f32(u16::from_le_bytes(*b)))
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_relpos_paged_int8_ref_sampled(
        q: &[f32],
        pool: &[u8],
        layout: KvPoolLayout,
        attn_layer: usize,
        page_table: &[u32],
        r_queries: &[f32],
        rel_proj: &[f32],
        q_scale: &[f32],
        r_scale: &[f32],
        sinks: &[f32],
        attn_gate: &[f32],
        num_queries: usize,
        sampled_qis: &[usize],
        num_q_heads: usize,
        num_kv_heads: usize,
        start_pos: usize,
        window_size: Option<usize>,
        d_rel: usize,
        rel_extent: usize,
        qk_clip_th: f32,
        rel_clip_th: f32,
        log_scale: Option<(usize, f32)>,
        quantize_q_i8: bool,
    ) -> Vec<(usize, Vec<f32>)> {
        let hd = layout.head_dim;
        let q_dim = num_q_heads * hd;
        let kv_dim = num_kv_heads * hd;
        let n_rep = num_q_heads / num_kv_heads;
        let k_off = layout.k_offset(attn_layer) as usize;
        let k_sc_off = layout.k_scale_offset(attn_layer) as usize;
        let v_off = layout.v_offset(attn_layer) as usize;
        let v_sc_off = layout.v_scale_offset(attn_layer) as usize;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        let phys_end = start_pos + num_queries;

        let mut results = Vec::with_capacity(sampled_qis.len());
        for &qi in sampled_qis {
            let pos = start_pos + qi;
            let my_k_end = pos + 1;
            let my_k_start = match window_size {
                Some(w) if my_k_end > w => my_k_end - w,
                _ => 0,
            };
            let tau = match log_scale {
                Some((nf, alpha)) => {
                    1.0f32 + alpha * (((pos + 1) as f32 / nf as f32).max(1.0)).ln()
                }
                None => 1.0f32,
            };
            let scan_end = my_k_end.min(phys_end);
            let mut row_out = vec![0.0f32; q_dim];

            for h in 0..num_q_heads {
                let kvh = h / n_rep;
                let q_base = qi * q_dim + h * hd;
                let mut qv = vec![0.0f32; hd];
                let mut q_sq = 0.0f32;
                for d in 0..hd {
                    let val = q[q_base + d] * q_scale[h * hd + d];
                    qv[d] = val;
                    q_sq += val * val;
                }
                let q_fac =
                    tau * inv_sqrt_hd * (qk_clip_th / (q_sq.sqrt() + 1.0e-6f32)).min(1.0f32);
                for x in &mut qv {
                    *x *= q_fac;
                }
                if quantize_q_i8 {
                    let q_amax = qv.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    let q_sc = if q_amax > 1.0e-12 {
                        q_amax / 127.0
                    } else {
                        0.0
                    };
                    let inv_q = if q_amax > 1.0e-12 {
                        127.0 / q_amax
                    } else {
                        0.0
                    };
                    for x in &mut qv {
                        let qi8 = (*x * inv_q).round_ties_even().clamp(-127.0, 127.0) as i8;
                        *x = (qi8 as f32) * q_sc;
                    }
                }

                let r_base = qi * num_q_heads * d_rel + h * d_rel;
                let mut rv = vec![0.0f32; d_rel];
                let mut r_sq = 0.0f32;
                for rc in 0..d_rel {
                    let val = r_queries[r_base + rc] * r_scale[h * d_rel + rc];
                    rv[rc] = val;
                    r_sq += val * val;
                }
                let r_fac = tau * (rel_clip_th / (r_sq.sqrt() + 1.0e-6f32)).min(1.0f32);
                for x in &mut rv {
                    *x *= r_fac;
                }

                let mut running_max = f64::from(sinks[qi * num_q_heads + h]);
                let mut running_sum = 1.0f64;
                let mut acc = vec![0.0f64; hd];

                for key in my_k_start..scan_end {
                    let dist = pos - key;
                    let pg = key / layout.page_size;
                    let in_pg = key % layout.page_size;
                    let phys = page_table[pg] as usize;
                    let slot_base = phys * layout.slot_bytes();
                    let sc_idx = (in_pg * num_kv_heads + kvh) * 4;
                    let ks = f32::from_le_bytes(
                        pool[slot_base + k_sc_off + sc_idx..slot_base + k_sc_off + sc_idx + 4]
                            .try_into()
                            .unwrap(),
                    );
                    let vs = f32::from_le_bytes(
                        pool[slot_base + v_sc_off + sc_idx..slot_base + v_sc_off + sc_idx + 4]
                            .try_into()
                            .unwrap(),
                    );
                    let elem_base = in_pg * kv_dim + kvh * hd;
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        let kc = pool[slot_base + k_off + elem_base + d] as i8;
                        dot += f64::from(qv[d]) * (f64::from(kc) * f64::from(ks));
                    }
                    if dist < rel_extent {
                        for rc in 0..d_rel {
                            dot += f64::from(rv[rc]) * f64::from(rel_proj[rc * rel_extent + dist]);
                        }
                    }
                    if dot > running_max {
                        let factor = (running_max - dot).exp();
                        running_max = dot;
                        running_sum = running_sum * factor + 1.0;
                        for d in 0..hd {
                            let vc = pool[slot_base + v_off + elem_base + d] as i8;
                            acc[d] = acc[d] * factor + f64::from(vc) * f64::from(vs);
                        }
                    } else {
                        let w = (dot - running_max).exp();
                        running_sum += w;
                        for d in 0..hd {
                            let vc = pool[slot_base + v_off + elem_base + d] as i8;
                            acc[d] += w * f64::from(vc) * f64::from(vs);
                        }
                    }
                }

                let inv_d = if running_sum > 0.0 {
                    1.0 / running_sum
                } else {
                    0.0
                };
                for d in 0..hd {
                    let g = attn_gate[q_base + d];
                    let sig = 1.0f32 / (1.0f32 + (-g).exp());
                    row_out[h * hd + d] = (acc[d] * inv_d) as f32 * sig;
                }
            }
            results.push((qi, row_out));
        }
        results
    }

    #[test]
    fn relpos_paged_int8_tensor_gqa_split_delta_prefill_and_boundary_matrix() {
        const TOLERANCE_ABS: f32 = 1.5e-2;
        const TOLERANCE_ABS_F16: f32 = 1.8e-2;
        const TOLERANCE_REL: f32 = 1.5e-2;
        const Q8_TOLERANCE_ABS: f32 = 5.0e-3;
        const Q8_TOLERANCE_ABS_F16: f32 = 6.0e-3;
        const Q8_TOLERANCE_REL: f32 = 8.0e-3;

        let mut kernels = required_loop_ops_kernels();
        for &k in RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        let Ok(dev) = Device::open(&kernels) else {
            return;
        };
        if !dev.supports_relpos_paged_int8_tensor_gqa_split_hd128() {
            return;
        }

        let num_q_heads = 24usize;
        let num_kv_heads = 8usize;
        let head_dim = 128usize;
        let q_dim = num_q_heads * head_dim;
        let d_rel = 16usize;
        let rel_extent = 1024usize;
        let page_size = 32usize;
        let qk_clip_th = 22.627417f32;
        let rel_clip_th = 8.0f32;
        let log_scale = Some((8192usize, 0.1f32));
        let layout = KvPoolLayout::new(KvFormat::Int8, 1, page_size, num_kv_heads, head_dim)
            .expect("valid int8 pool layout");

        let q_scale = prng_f32(q_dim, 0x2101, 0.5)
            .into_iter()
            .map(|x| x.abs() + 0.5)
            .collect::<Vec<_>>();
        let r_scale = prng_f32(num_q_heads * d_rel, 0x2102, 0.5)
            .into_iter()
            .map(|x| x.abs() + 0.5)
            .collect::<Vec<_>>();
        let rel_proj = prng_f32(d_rel * rel_extent, 0x2103, 0.35);

        let q_scale_buf = upload_bytes(&dev, &f32_bytes(&q_scale));
        let r_scale_buf = upload_bytes(&dev, &f32_bytes(&r_scale));
        let rel_proj_buf = upload_bytes(&dev, &f32_bytes(&rel_proj));

        // Allocate reusable 72K-token paged pool (`2,250` pages = `18.6 MiB`) once.
        let max_total_tokens: usize = 70_000 + 1_370;
        let max_pool_pages = max_total_tokens.div_ceil(page_size);
        let page_table_all: Vec<u32> = (0..max_pool_pages).rev().map(|i| i as u32).collect();
        let pool_bytes = populate_int8_pool(
            layout,
            0,
            max_pool_pages,
            &page_table_all,
            max_total_tokens,
            0x7000_BEEF,
        );
        let pool_buf = upload_bytes(&dev, &pool_bytes);
        let pt_all_buf = upload_bytes(&dev, &u32_bytes(&page_table_all));

        let max_slots_per_head = 6_144usize;
        let partial_v = dev.buffer(max_slots_per_head * q_dim * 4).unwrap();
        let partial_ml = dev
            .buffer(max_slots_per_head * num_q_heads * 2 * 4)
            .unwrap();
        let scratch = RelPosAttnSplitScratch {
            partial_v: &partial_v,
            partial_ml: &partial_ml,
            max_slots_per_head,
        };

        // Cover every required `kv_len = 0, 1, 31, 32, 33, 512, 2048, 4096, 70000` and
        // `num_queries = 1, 2, 8, 11, 16, 17, 21, 32, 64, 145, 512, 1370` (incl. SWA-1024 & FP16 out).
        let cases: &[(usize, usize, Option<usize>, bool)] = &[
            (0, 1, None, false),
            (0, 11, None, true),
            (0, 17, None, true),
            (1, 2, None, false),
            (31, 8, None, false),
            (31, 21, None, true),
            (32, 16, None, true),
            (33, 17, None, true),
            (33, 32, Some(64), false),
            (512, 64, None, true),
            (512, 145, Some(1024), true),
            (2048, 1370, None, true),
            (4096, 17, None, true),
            (4096, 512, None, true),
            (70_000, 11, None, true),
            (70_000, 16, None, true),
            (70_000, 21, None, true),
            (70_000, 32, None, true),
            (70_000, 145, None, true),
            (70_000, 145, Some(1024), true),
            (70_000, 512, None, true),
            (70_000, 1370, None, true),
        ];

        let (_, _, max_q_packed_bytes) = crate::nn::relpos_prefill::relpos_gqa_tensor_scratch_plan(
            1_370,
            num_q_heads,
            num_kv_heads,
        )
        .unwrap();
        let q_packed_buf = dev.buffer(max_q_packed_bytes).unwrap();

        for &(start_pos, num_queries, window_size, test_f16_out) in cases {
            let req_pages = (start_pos + num_queries).div_ceil(page_size).max(1);
            let q = prng_f32(
                num_queries * q_dim,
                0x3100 ^ (start_pos as u64) ^ ((num_queries as u64) << 20),
                0.8,
            );
            let r_q = prng_f32(
                num_queries * num_q_heads * d_rel,
                0x3200 ^ (num_queries as u64),
                0.6,
            );
            let sinks = prng_f32(num_queries * num_q_heads, 0x3300, 0.5);
            let attn_gate = prng_f32(num_queries * q_dim, 0x3400, 1.2);

            let q_buf = upload_bytes(&dev, &f32_bytes(&q));
            let r_q_buf = upload_bytes(&dev, &f32_bytes(&r_q));
            let sinks_buf = upload_bytes(&dev, &f32_bytes(&sinks));
            let gate_buf = upload_bytes(&dev, &f32_bytes(&attn_gate));
            let out_buf = dev.buffer(q.len() * 4).unwrap();

            let launch = RelPosPagedAttentionLaunch {
                num_queries,
                num_q_heads,
                num_kv_heads,
                head_dim,
                start_pos,
                window_size,
                layout,
                attn_layer: 0,
                pool: &pool_buf,
                page_table: &pt_all_buf,
                max_pages: req_pages,
                q: &q_buf,
                f32_batch_kv: None,
                qk_clip: Some((qk_clip_th, Some(&q_scale_buf), false)),
                value_rms_norm_eps: None,
                rel_pos: Some(RelPosBiasLaunch {
                    r_queries: &r_q_buf,
                    rel_proj: &rel_proj_buf,
                    rel_dim: d_rel,
                    rel_extent,
                    clip_threshold: Some(rel_clip_th),
                    clip_scale: Some(&r_scale_buf),
                }),
                sinks: Some(&sinks_buf),
                attn_gate: Some(&gate_buf),
                log_scale,
                out: &out_buf,
            };

            let mut sampled: Vec<usize> = vec![0];
            for cand in [
                1usize,
                7,
                15,
                16,
                20,
                21,
                22,
                31,
                32,
                63,
                64,
                num_queries / 2,
                num_queries.saturating_sub(2),
                num_queries - 1,
            ] {
                if cand < num_queries && !sampled.contains(&cand) {
                    sampled.push(cand);
                }
            }
            let cpu_rows = cpu_relpos_paged_int8_ref_sampled(
                &q,
                &pool_bytes,
                layout,
                0,
                &page_table_all,
                &r_q,
                &rel_proj,
                &q_scale,
                &r_scale,
                &sinks,
                &attn_gate,
                num_queries,
                &sampled,
                num_q_heads,
                num_kv_heads,
                start_pos,
                window_size,
                d_rel,
                rel_extent,
                qk_clip_th,
                rel_clip_th,
                log_scale,
                false,
            );
            let cpu_q8_rows = cpu_relpos_paged_int8_ref_sampled(
                &q,
                &pool_bytes,
                layout,
                0,
                &page_table_all,
                &r_q,
                &rel_proj,
                &q_scale,
                &r_scale,
                &sinks,
                &attn_gate,
                num_queries,
                &sampled,
                num_q_heads,
                num_kv_heads,
                start_pos,
                window_size,
                d_rel,
                rel_extent,
                qk_clip_th,
                rel_clip_th,
                log_scale,
                true,
            );

            let enc = dev.encode().unwrap();
            encode_relpos_paged_int8_tensor_gqa_split(&enc, launch, scratch, None).unwrap();
            enc.finish().unwrap();

            let gpu_f32 = read_f32(&out_buf, q.len());
            let mut max_abs_f32 = 0.0f32;
            let mut max_q8_f32 = 0.0f32;
            for ((qi, ref_row), (_, q8_row)) in cpu_rows.iter().zip(cpu_q8_rows.iter()) {
                let row_slice = &gpu_f32[qi * q_dim..(qi + 1) * q_dim];
                let (d64, dq8) = check_relpos_parity(
                    row_slice,
                    ref_row,
                    q8_row,
                    TOLERANCE_ABS,
                    TOLERANCE_REL,
                    Q8_TOLERANCE_ABS,
                    Q8_TOLERANCE_REL,
                    &format!(
                        "matrix F32 KV={start_pos} Q={num_queries} win={window_size:?} qi={qi}"
                    ),
                );
                max_abs_f32 = max_abs_f32.max(d64);
                max_q8_f32 = max_q8_f32.max(dq8);
            }

            if test_f16_out {
                let padded_rows = (num_queries + 7) & !7;
                let padded_rows = if padded_rows == num_queries {
                    num_queries + 8
                } else {
                    padded_rows
                };
                // Pre-poison `out_f16` with `1.0h` (`0x3C00`) to verify tail zero-padding.
                let poison = [0x00u8, 0x3Cu8].repeat(padded_rows * q_dim);
                let out_f16 = upload_bytes(&dev, &poison);
                let enc = dev.encode().unwrap();
                encode_relpos_paged_int8_tensor_gqa_split_f16_out(
                    &enc,
                    launch,
                    scratch,
                    None,
                    &out_f16,
                    padded_rows,
                )
                .unwrap();
                enc.finish().unwrap();

                let gpu_f16 = read_f16_as_f32(&out_f16, padded_rows * q_dim);
                for ((qi, ref_row), (_, q8_row)) in cpu_rows.iter().zip(cpu_q8_rows.iter()) {
                    let row_slice = &gpu_f16[qi * q_dim..(qi + 1) * q_dim];
                    let _ = check_relpos_parity(
                        row_slice,
                        ref_row,
                        q8_row,
                        TOLERANCE_ABS_F16,
                        TOLERANCE_REL,
                        Q8_TOLERANCE_ABS_F16,
                        Q8_TOLERANCE_REL,
                        &format!("matrix F16 KV={start_pos} Q={num_queries} qi={qi}"),
                    );
                }
                for (idx, &tail_v) in gpu_f16[num_queries * q_dim..].iter().enumerate() {
                    assert_eq!(
                        tail_v, 0.0,
                        "F16 tail zero-padding failed at KV={start_pos} Q={num_queries} tail_idx={idx}"
                    );
                }

                let out_gqa64_f16 = upload_bytes(&dev, &poison);
                let enc64 = dev.encode().unwrap();
                encode_relpos_paged_int8_tensor_gqa64_split_f16_out(
                    &enc64,
                    launch,
                    &q_packed_buf,
                    scratch,
                    &out_gqa64_f16,
                    padded_rows,
                )
                .unwrap();
                enc64.finish().unwrap();

                let gpu_gqa64_f16 = read_f16_as_f32(&out_gqa64_f16, padded_rows * q_dim);
                for ((qi, ref_row), (_, q8_row)) in cpu_rows.iter().zip(cpu_q8_rows.iter()) {
                    let row_slice = &gpu_gqa64_f16[qi * q_dim..(qi + 1) * q_dim];
                    let _ = check_relpos_parity(
                        row_slice,
                        ref_row,
                        q8_row,
                        TOLERANCE_ABS_F16,
                        TOLERANCE_REL,
                        Q8_TOLERANCE_ABS_F16,
                        Q8_TOLERANCE_REL,
                        &format!("matrix gqa64 F16 KV={start_pos} Q={num_queries} qi={qi}"),
                    );
                }
                for (idx, &tail_v) in gpu_gqa64_f16[num_queries * q_dim..].iter().enumerate() {
                    assert_eq!(
                        tail_v, 0.0,
                        "gqa64 F16 tail zero-padding failed at KV={start_pos} Q={num_queries} tail_idx={idx}"
                    );
                }
            } else {
                let out_gqa64 = dev.buffer(q.len() * 4).unwrap();
                let launch64 = RelPosPagedAttentionLaunch {
                    out: &out_gqa64,
                    ..launch
                };
                let enc64 = dev.encode().unwrap();
                encode_relpos_paged_int8_tensor_gqa64_split(
                    &enc64,
                    launch64,
                    &q_packed_buf,
                    scratch,
                )
                .unwrap();
                enc64.finish().unwrap();
                let gpu64 = read_f32(&out_gqa64, q.len());
                for ((qi, ref_row), (_, q8_row)) in cpu_rows.iter().zip(cpu_q8_rows.iter()) {
                    let row_slice = &gpu64[qi * q_dim..(qi + 1) * q_dim];
                    let _ = check_relpos_parity(
                        row_slice,
                        ref_row,
                        q8_row,
                        TOLERANCE_ABS,
                        TOLERANCE_REL,
                        Q8_TOLERANCE_ABS,
                        Q8_TOLERANCE_REL,
                        &format!("matrix gqa64 F32 KV={start_pos} Q={num_queries} qi={qi}"),
                    );
                }
            }
            eprintln!(
                "  PASS matrix KV={start_pos} Q={num_queries} win={window_size:?}: fp64_abs={max_abs_f32:.6e}, q8_abs={max_q8_f32:.6e}"
            );
        }

        // Negative controls for `_f16_out` validation gates:
        let q16 = upload_bytes(&dev, &f32_bytes(&vec![0.1f32; 16 * q_dim]));
        let rq16 = upload_bytes(&dev, &f32_bytes(&vec![0.1f32; 16 * num_q_heads * d_rel]));
        let out16 = dev.buffer(16 * q_dim * 4).unwrap();
        let ok_f16 = dev.buffer(16 * q_dim * 2).unwrap();
        let short_f16 = dev.buffer(16 * q_dim * 2 - 2).unwrap();
        let base_launch = RelPosPagedAttentionLaunch {
            num_queries: 16,
            num_q_heads,
            num_kv_heads,
            head_dim,
            start_pos: 32,
            window_size: None,
            layout,
            attn_layer: 0,
            pool: &pool_buf,
            page_table: &pt_all_buf,
            max_pages: 2,
            q: &q16,
            f32_batch_kv: None,
            qk_clip: Some((qk_clip_th, Some(&q_scale_buf), false)),
            value_rms_norm_eps: None,
            rel_pos: Some(RelPosBiasLaunch {
                r_queries: &rq16,
                rel_proj: &rel_proj_buf,
                rel_dim: d_rel,
                rel_extent,
                clip_threshold: Some(rel_clip_th),
                clip_scale: Some(&r_scale_buf),
            }),
            sinks: None,
            attn_gate: None,
            log_scale: None,
            out: &out16,
        };
        let enc_bad1 = dev.encode().unwrap();
        assert!(
            encode_relpos_paged_int8_tensor_gqa_split_f16_out(
                &enc_bad1,
                base_launch,
                scratch,
                None,
                &ok_f16,
                15, // padded_rows < num_queries -> must reject!
            )
            .is_err(),
            "padded_rows < num_queries must be rejected"
        );
        let _ = enc_bad1.finish();

        let enc_bad2 = dev.encode().unwrap();
        assert!(
            encode_relpos_paged_int8_tensor_gqa_split_f16_out(
                &enc_bad2,
                base_launch,
                scratch,
                None,
                &short_f16,
                16,
            )
            .is_err(),
            "undersized out_f16 buffer must be rejected"
        );
        let _ = enc_bad2.finish();
    }

    #[test]
    fn choose_relpos_int8_tensor_split_plan_routes_prefix_tail_and_fallback() {
        // Exact boundary math for `relpos_safe_prefix_end_pages`:
        assert_eq!(relpos_safe_prefix_end_pages(1023, Some(1024), 64), 0);
        assert_eq!(relpos_safe_prefix_end_pages(1054, Some(1024), 64), 0);
        assert_eq!(relpos_safe_prefix_end_pages(1055, Some(1024), 64), 1);
        assert_eq!(relpos_safe_prefix_end_pages(16_384, Some(1024), 600), 480);
        assert_eq!(relpos_safe_prefix_end_pages(16_384, None, 600), 512);

        // 2-warp `BQ = 32` (`q_blocks = 1`, `num_queries = 8`): targets 320 TGs (40 prefix splits) + 9 tail splits (72 TGs).
        let p_narrow =
            choose_relpos_int8_tensor_split_plan(8, 1, 1, 2344, 2311, 33, 8, 768, false, true);
        assert_eq!(
            p_narrow,
            RelPosInt8SplitPlan::PrefixTail {
                prefix_splits: 40,
                prefix_pps: 58,
                tail_splits: 9,
                tail_pps: 4,
            }
        );

        // 4-warp `BQ = 64` (`q_blocks = 1`, `num_queries = 16`): targets 160 TGs (20 prefix splits) + 9 tail splits (72 TGs).
        let p_wide =
            choose_relpos_int8_tensor_split_plan(8, 1, 1, 2344, 2311, 33, 16, 768, true, true);
        assert_eq!(
            p_wide,
            RelPosInt8SplitPlan::PrefixTail {
                prefix_splits: 20,
                prefix_pps: 116,
                tail_splits: 9,
                tail_pps: 4,
            }
        );

        // 2-lane `BQ = 64` (`max_q_blocks = 1`, `total_queries = 32`): 10 prefix splits (160 TGs) + 5 tail splits (80 TGs).
        let p_b2 =
            choose_relpos_int8_tensor_split_plan(8, 2, 1, 2344, 2311, 33, 32, 768, true, true);
        assert_eq!(
            p_b2,
            RelPosInt8SplitPlan::PrefixTail {
                prefix_splits: 10,
                prefix_pps: 232,
                tail_splits: 5,
                tail_pps: 7,
            }
        );

        // Short context (`prefix_pages < PREFIX_SPLIT_MIN_PAGES`) and SWA (`allow_prefix_split = false`) stay Unified.
        let p_short =
            choose_relpos_int8_tensor_split_plan(8, 1, 1, 144, 112, 32, 16, 768, true, true);
        assert!(matches!(p_short, RelPosInt8SplitPlan::Unified { .. }));

        let p_swa = choose_relpos_int8_tensor_split_plan(8, 1, 1, 33, 0, 33, 8, 768, false, false);
        assert!(matches!(p_swa, RelPosInt8SplitPlan::Unified { .. }));

        // Tight scratch (`max_slots_per_head / total_queries <= tail_want`) safely falls back to Unified.
        let p_tight =
            choose_relpos_int8_tensor_split_plan(8, 1, 1, 2344, 2311, 33, 16, 64, true, true);
        assert!(matches!(p_tight, RelPosInt8SplitPlan::Unified { .. }));
    }

    #[test]
    fn relpos_paged_int8_tensor_gqa_split_prefix_tail_parity_and_heterogeneous_b8() {
        // Exercises the prefix+tail split path (`prefix_pages >= 256`, `window_size = None`)
        // across `BQ = 32` (`num_queries = 8`), `BQ = 64` (`num_queries = 16`), and
        // heterogeneous 2-lane `b8` (`start_pos = 16_384` paired with `start_pos = 512`).
        const TOLERANCE_ABS: f32 = 3.0e-2;
        const TOLERANCE_ABS_F16: f32 = 3.2e-2;
        const TOLERANCE_REL: f32 = 2.5e-2;
        const Q8_TOLERANCE_ABS: f32 = 1.5e-2;
        const Q8_TOLERANCE_ABS_F16: f32 = 1.8e-2;
        const Q8_TOLERANCE_REL: f32 = 1.2e-2;

        let mut kernels = required_loop_ops_kernels();
        for &k in RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS {
            if !kernels.contains(&k) {
                kernels.push(k);
            }
        }
        let Ok(dev) = Device::open(&kernels) else {
            return;
        };
        if !dev.supports_relpos_paged_int8_tensor_gqa_split_hd128() {
            return;
        }

        let num_q_heads = 24usize;
        let num_kv_heads = 8usize;
        let head_dim = 128usize;
        let q_dim = num_q_heads * head_dim;
        let d_rel = 16usize;
        let rel_extent = 1024usize;
        let page_size = 32usize;
        let qk_clip_th = 22.627417f32;
        let rel_clip_th = 8.0f32;
        let log_scale = Some((8192usize, 0.1f32));
        let layout = KvPoolLayout::new(KvFormat::Int8, 1, page_size, num_kv_heads, head_dim)
            .expect("valid int8 pool layout");

        let long_kv = 16_384usize;
        let short_kv = 512usize;
        let total_tokens = long_kv + 32;
        let total_pages = total_tokens.div_ceil(page_size);
        let page_table: Vec<u32> = (0..total_pages).rev().map(|i| i as u32).collect();
        let pool_bytes = populate_int8_pool(
            layout,
            0,
            total_pages,
            &page_table,
            total_tokens,
            0x51A7_BEEF,
        );
        let pool_buf = upload_bytes(&dev, &pool_bytes);
        let pt_buf = upload_bytes(&dev, &u32_bytes(&page_table));

        let q_scale = prng_f32(q_dim, 0x4101, 0.5)
            .into_iter()
            .map(|x| x.abs() + 0.5)
            .collect::<Vec<_>>();
        let r_scale = prng_f32(num_q_heads * d_rel, 0x4102, 0.5)
            .into_iter()
            .map(|x| x.abs() + 0.5)
            .collect::<Vec<_>>();
        let rel_proj = prng_f32(d_rel * rel_extent, 0x4103, 0.35);
        let q_scale_buf = upload_bytes(&dev, &f32_bytes(&q_scale));
        let r_scale_buf = upload_bytes(&dev, &f32_bytes(&r_scale));
        let rel_proj_buf = upload_bytes(&dev, &f32_bytes(&rel_proj));

        let max_slots = 1_024usize;
        let partial_v = dev.buffer(max_slots * q_dim * 4).unwrap();
        let partial_ml = dev.buffer(max_slots * num_q_heads * 2 * 4).unwrap();
        let scratch = RelPosAttnSplitScratch {
            partial_v: &partial_v,
            partial_ml: &partial_ml,
            max_slots_per_head: max_slots,
        };

        // Single-lane tree parity at `start_pos = 16_384` for `W = 8` (`BQ = 32`, 40+5 splits)
        // and `W = 16` (`BQ = 64`, 20+5 splits), including `out_f16` tail zero-padding.
        for &w in &[8usize, 16usize] {
            let q = prng_f32(w * q_dim, 0x5100 ^ (w as u64), 0.8);
            let r_q = prng_f32(w * num_q_heads * d_rel, 0x5200 ^ (w as u64), 0.6);
            let sinks = prng_f32(w * num_q_heads, 0x5300 ^ (w as u64), 0.5);
            let attn_gate = prng_f32(w * q_dim, 0x5400 ^ (w as u64), 1.2);
            let tm = build_branching_tree_meta(w);
            let mut tm_u32 = Vec::with_capacity(w * 2);
            for &(d, m) in &tm {
                tm_u32.push(d);
                tm_u32.push(m);
            }

            let q_buf = upload_bytes(&dev, &f32_bytes(&q));
            let r_q_buf = upload_bytes(&dev, &f32_bytes(&r_q));
            let sinks_buf = upload_bytes(&dev, &f32_bytes(&sinks));
            let gate_buf = upload_bytes(&dev, &f32_bytes(&attn_gate));
            let tm_buf = upload_bytes(&dev, &u32_bytes(&tm_u32));
            let out_buf = dev.buffer(w * q_dim * 4).unwrap();
            let padded_rows = w + 8;
            let poison = [0x00u8, 0x3Cu8].repeat(padded_rows * q_dim);
            let out_f16 = upload_bytes(&dev, &poison);

            let launch = RelPosPagedAttentionLaunch {
                num_queries: w,
                num_q_heads,
                num_kv_heads,
                head_dim,
                start_pos: long_kv,
                window_size: None,
                layout,
                attn_layer: 0,
                pool: &pool_buf,
                page_table: &pt_buf,
                max_pages: (long_kv + w).div_ceil(page_size),
                q: &q_buf,
                f32_batch_kv: None,
                qk_clip: Some((qk_clip_th, Some(&q_scale_buf), false)),
                value_rms_norm_eps: None,
                rel_pos: Some(RelPosBiasLaunch {
                    r_queries: &r_q_buf,
                    rel_proj: &rel_proj_buf,
                    rel_dim: d_rel,
                    rel_extent,
                    clip_threshold: Some(rel_clip_th),
                    clip_scale: Some(&r_scale_buf),
                }),
                sinks: Some(&sinks_buf),
                attn_gate: Some(&gate_buf),
                log_scale,
                out: &out_buf,
            };

            let enc = dev.encode().unwrap();
            encode_relpos_paged_int8_tensor_gqa_split(&enc, launch, scratch, Some(&tm_buf))
                .unwrap();
            encode_relpos_paged_int8_tensor_gqa_split_f16_out(
                &enc,
                launch,
                scratch,
                Some(&tm_buf),
                &out_f16,
                padded_rows,
            )
            .unwrap();
            enc.finish().unwrap();

            let fp64_ref = cpu_relpos_paged_int8_ref(
                &q,
                &pool_bytes,
                layout,
                0,
                &page_table,
                &r_q,
                &rel_proj,
                &q_scale,
                &r_scale,
                &sinks,
                &attn_gate,
                w,
                num_q_heads,
                num_kv_heads,
                long_kv,
                None,
                d_rel,
                rel_extent,
                qk_clip_th,
                rel_clip_th,
                log_scale,
                Some(&tm),
                false,
            );
            let q8_ref = cpu_relpos_paged_int8_ref(
                &q,
                &pool_bytes,
                layout,
                0,
                &page_table,
                &r_q,
                &rel_proj,
                &q_scale,
                &r_scale,
                &sinks,
                &attn_gate,
                w,
                num_q_heads,
                num_kv_heads,
                long_kv,
                None,
                d_rel,
                rel_extent,
                qk_clip_th,
                rel_clip_th,
                log_scale,
                Some(&tm),
                true,
            );

            let gpu_f32 = read_f32(&out_buf, q.len());
            let _ = check_relpos_parity(
                &gpu_f32,
                &fp64_ref,
                &q8_ref,
                TOLERANCE_ABS,
                TOLERANCE_REL,
                Q8_TOLERANCE_ABS,
                Q8_TOLERANCE_REL,
                &format!("prefix+tail tree F32 W={w}"),
            );
            let gpu_f16 = read_f16_as_f32(&out_f16, padded_rows * q_dim);
            let _ = check_relpos_parity(
                &gpu_f16[..q.len()],
                &fp64_ref,
                &q8_ref,
                TOLERANCE_ABS_F16,
                TOLERANCE_REL,
                Q8_TOLERANCE_ABS_F16,
                Q8_TOLERANCE_REL,
                &format!("prefix+tail tree F16 W={w}"),
            );
            for (idx, &tail_v) in gpu_f16[q.len()..].iter().enumerate() {
                assert_eq!(tail_v, 0.0, "prefix+tail F16 tail zero-pad failed at {idx}");
            }
        }

        // Heterogeneous 2-lane `b8` tree parity: lane 0 at `long_kv` (`prefix_pages = 480`)
        // and lane 1 at `short_kv` (`prefix_pages = 0`, 100% handled by tail splits).
        let w0 = 16usize;
        let w1 = 8usize;
        let batch = w0 + w1;
        let q = prng_f32(batch * q_dim, 0x6100, 0.8);
        let r_q = prng_f32(batch * num_q_heads * d_rel, 0x6200, 0.6);
        let sinks = prng_f32(batch * num_q_heads, 0x6300, 0.5);
        let attn_gate = prng_f32(batch * q_dim, 0x6400, 1.2);
        let tm0 = build_branching_tree_meta(w0);
        let tm1 = build_branching_tree_meta(w1);
        let mut tm_b8 = vec![0u32; 2 * 32 * 2];
        for (i, &(d, m)) in tm0.iter().enumerate() {
            tm_b8[i * 2] = d;
            tm_b8[i * 2 + 1] = m;
        }
        for (i, &(d, m)) in tm1.iter().enumerate() {
            tm_b8[64 + i * 2] = d;
            tm_b8[64 + i * 2 + 1] = m;
        }

        let q_buf = upload_bytes(&dev, &f32_bytes(&q));
        let r_q_buf = upload_bytes(&dev, &f32_bytes(&r_q));
        let sinks_buf = upload_bytes(&dev, &f32_bytes(&sinks));
        let gate_buf = upload_bytes(&dev, &f32_bytes(&attn_gate));
        let tm_b8_buf = upload_bytes(&dev, &u32_bytes(&tm_b8));
        let out_b8 = dev.buffer(batch * q_dim * 4).unwrap();

        let base_cfg = RelPosPagedAttentionLaunch {
            num_queries: batch,
            num_q_heads,
            num_kv_heads,
            head_dim,
            start_pos: 0,
            window_size: None,
            layout,
            attn_layer: 0,
            pool: &pool_buf,
            page_table: &pt_buf,
            max_pages: total_pages,
            q: &q_buf,
            f32_batch_kv: None,
            qk_clip: Some((qk_clip_th, Some(&q_scale_buf), false)),
            value_rms_norm_eps: None,
            rel_pos: Some(RelPosBiasLaunch {
                r_queries: &r_q_buf,
                rel_proj: &rel_proj_buf,
                rel_dim: d_rel,
                rel_extent,
                clip_threshold: Some(rel_clip_th),
                clip_scale: Some(&r_scale_buf),
            }),
            sinks: Some(&sinks_buf),
            attn_gate: Some(&gate_buf),
            log_scale,
            out: &out_b8,
        };
        let lanes = [
            RelPosPagedLaneSlice {
                row_offset: 0,
                rows: w0,
                start_pos: long_kv,
                window_size: None,
                page_table: &pt_buf,
                max_pages: (long_kv + w0).div_ceil(page_size),
            },
            RelPosPagedLaneSlice {
                row_offset: w0,
                rows: w1,
                start_pos: short_kv,
                window_size: None,
                page_table: &pt_buf,
                max_pages: (short_kv + w1).div_ceil(page_size),
            },
        ];

        let enc = dev.encode().unwrap();
        encode_relpos_paged_int8_tensor_gqa_split_batched(
            &enc,
            base_cfg,
            &lanes,
            scratch,
            Some(&tm_b8_buf),
        )
        .unwrap();
        enc.finish().unwrap();

        let gpu_b8 = read_f32(&out_b8, batch * q_dim);
        for (lane_idx, &(row_off, w, sp, ref tm)) in
            [(0usize, w0, long_kv, tm0), (w0, w1, short_kv, tm1)]
                .iter()
                .enumerate()
        {
            let fp64_ref = cpu_relpos_paged_int8_ref(
                &q[row_off * q_dim..(row_off + w) * q_dim],
                &pool_bytes,
                layout,
                0,
                &page_table,
                &r_q[row_off * num_q_heads * d_rel..(row_off + w) * num_q_heads * d_rel],
                &rel_proj,
                &q_scale,
                &r_scale,
                &sinks[row_off * num_q_heads..(row_off + w) * num_q_heads],
                &attn_gate[row_off * q_dim..(row_off + w) * q_dim],
                w,
                num_q_heads,
                num_kv_heads,
                sp,
                None,
                d_rel,
                rel_extent,
                qk_clip_th,
                rel_clip_th,
                log_scale,
                Some(tm),
                false,
            );
            let q8_ref = cpu_relpos_paged_int8_ref(
                &q[row_off * q_dim..(row_off + w) * q_dim],
                &pool_bytes,
                layout,
                0,
                &page_table,
                &r_q[row_off * num_q_heads * d_rel..(row_off + w) * num_q_heads * d_rel],
                &rel_proj,
                &q_scale,
                &r_scale,
                &sinks[row_off * num_q_heads..(row_off + w) * num_q_heads],
                &attn_gate[row_off * q_dim..(row_off + w) * q_dim],
                w,
                num_q_heads,
                num_kv_heads,
                sp,
                None,
                d_rel,
                rel_extent,
                qk_clip_th,
                rel_clip_th,
                log_scale,
                Some(tm),
                true,
            );
            let _ = check_relpos_parity(
                &gpu_b8[row_off * q_dim..(row_off + w) * q_dim],
                &fp64_ref,
                &q8_ref,
                TOLERANCE_ABS,
                TOLERANCE_REL,
                Q8_TOLERANCE_ABS,
                Q8_TOLERANCE_REL,
                &format!("heterogeneous b8 lane {lane_idx} (kv={sp}, W={w})"),
            );
        }

        // Negative control: corrupting a prefix page in `pool` must move lane 0 output (> 1e-2)
        // while leaving lane 1 (`short_kv` using pages 0..16, unaffected by page 200) bit-identical!
        let mut bad_pool = pool_bytes;
        let bad_phys = page_table[200] as usize;
        let bad_off = bad_phys * layout.slot_bytes() + layout.k_scale_offset(0) as usize;
        for t in 0..32 {
            for kvh in 0..num_kv_heads {
                let sc_idx = bad_off + (t * num_kv_heads + kvh) * 4;
                bad_pool[sc_idx..sc_idx + 4].copy_from_slice(&0.5f32.to_le_bytes());
            }
        }
        let bad_pool_buf = upload_bytes(&dev, &bad_pool);
        let out_bad = dev.buffer(batch * q_dim * 4).unwrap();
        let bad_cfg = RelPosPagedAttentionLaunch {
            pool: &bad_pool_buf,
            out: &out_bad,
            ..base_cfg
        };
        let enc_bad = dev.encode().unwrap();
        encode_relpos_paged_int8_tensor_gqa_split_batched(
            &enc_bad,
            bad_cfg,
            &lanes,
            scratch,
            Some(&tm_b8_buf),
        )
        .unwrap();
        enc_bad.finish().unwrap();
        let gpu_bad = read_f32(&out_bad, batch * q_dim);
        let lane0_diff = gpu_b8[..w0 * q_dim]
            .iter()
            .zip(&gpu_bad[..w0 * q_dim])
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        let lane1_diff = gpu_b8[w0 * q_dim..]
            .iter()
            .zip(&gpu_bad[w0 * q_dim..])
            .fold(0.0f32, |m, (&a, &b)| m.max((a - b).abs()));
        assert!(
            lane0_diff > 1.0e-2,
            "negative control failed: corrupting prefix page 200 produced only {lane0_diff:.6} drift on lane 0"
        );
        assert_eq!(
            lane1_diff, 0.0,
            "lane 1 (short KV) must remain unaffected by prefix page 200 mutation, got {lane1_diff:.6}"
        );
    }

    fn ref_tree_lag_slot(
        row: usize,
        lag: usize,
        parent: &[i32],
        start_step: usize,
        ring_slots: usize,
    ) -> u32 {
        let mut cur = row as isize;
        let mut rem = lag;
        while rem > 0 && cur >= 0 {
            cur = parent[cur as usize] as isize;
            rem -= 1;
        }
        if cur >= 0 {
            ((start_step + cur as usize) % ring_slots) as u32
        } else {
            let hist_back = rem + 1;
            if start_step >= hist_back {
                ((start_step - hist_back) % ring_slots) as u32
            } else {
                u32::MAX
            }
        }
    }

    #[test]
    fn gpu_pack_relpos_tree_inputs_matches_cpu_bit_for_bit_including_padded_tails() {
        let dev = match Device::open(&[PACK_RELPOS_GPU_TREE_INPUTS_KERNEL]) {
            Ok(d) if d.supports_pack_relpos_gpu_tree_inputs() => d,
            _ => return,
        };

        // 4 heterogeneous lanes covering:
        //  - lane 0: full branching W=16, actual_w=16, start_step=127, ring_slots=20
        //  - lane 1: padded tail fixed_w=16, actual_w=6, start_step=2 (history boundary!), ring_slots=20
        //  - lane 2: degenerate root-only actual_w=1, fixed_w=8, start_step=0 (all history u32::MAX!), ring_slots=12
        //  - lane 3: exact width fixed_w=5, actual_w=5, start_step=1, ring_slots=9
        type PackLaneCase<'a> = (&'a [u32], &'a [i32], usize, usize, usize);
        let lane_specs: &[PackLaneCase<'_>] = &[
            (
                &[
                    100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115,
                ],
                &[-1, 0, 1, 2, 0, 4, 1, 6, 2, 0, 9, 4, 5, 7, 10, 12],
                16,
                127,
                20,
            ),
            (
                &[200, 201, 202, 203, 204, 205],
                &[-1, 0, 1, 0, 3, 1],
                16,
                2,
                20,
            ),
            (&[300], &[-1], 8, 0, 12),
            (&[400, 401, 402, 403, 404], &[-1, 0, 0, 1, 2], 5, 1, 9),
        ];

        let num_lanes = lane_specs.len();
        let mut verify_tokens = vec![0xDEAD_BEEFu32; num_lanes * DRAFT_SELECT_MAX_WIDTH];
        let mut verify_parent = vec![99i32; num_lanes * DRAFT_SELECT_MAX_WIDTH];
        let mut verify_depths = vec![77u32; num_lanes * DRAFT_SELECT_MAX_WIDTH];
        let mut verify_anc_masks = vec![0xFFFFu32; num_lanes * DRAFT_SELECT_MAX_WIDTH];
        let mut verify_width = vec![0u32; num_lanes];

        let mut pack_lanes = Vec::with_capacity(num_lanes);
        let mut row_off = 0usize;
        let mut exp_tokens = Vec::new();
        let mut exp_attn_meta = vec![0u32; num_lanes * MAX_SHORTCONV_BATCHED_ROWS * 2];
        let mut exp_sconv_slots = vec![0u32; num_lanes * MAX_SHORTCONV_BATCHED_ROWS * 4];

        for (li, &(toks, parents, fixed_w, start_step, ring_slots)) in lane_specs.iter().enumerate()
        {
            let actual_w = toks.len();
            verify_width[li] = actual_w as u32;
            let mut depths = vec![0u32; actual_w];
            let mut masks = vec![0u32; actual_w];
            depths[0] = 0;
            masks[0] = 1;
            for r in 1..actual_w {
                let p = parents[r] as usize;
                depths[r] = depths[p] + 1;
                masks[r] = masks[p] | (1u32 << r);
            }
            for r in 0..actual_w {
                let base = li * DRAFT_SELECT_MAX_WIDTH + r;
                verify_tokens[base] = toks[r];
                verify_parent[base] = parents[r];
                verify_depths[base] = depths[r];
                verify_anc_masks[base] = masks[r];
            }

            let mut padded_parents = vec![-1i32; fixed_w];
            padded_parents[..actual_w].copy_from_slice(parents);
            for r in 0..fixed_w {
                let active = r < actual_w;
                exp_tokens.push(if active { toks[r] } else { toks[0] });
                let am_base = (li * MAX_SHORTCONV_BATCHED_ROWS + r) * 2;
                exp_attn_meta[am_base] = if active { depths[r] } else { 1 };
                exp_attn_meta[am_base + 1] = if active { masks[r] } else { 1 };

                let sc_base = (li * MAX_SHORTCONV_BATCHED_ROWS + r) * 4;
                exp_sconv_slots[sc_base] =
                    ref_tree_lag_slot(r, 1, &padded_parents, start_step, ring_slots);
                exp_sconv_slots[sc_base + 1] =
                    ref_tree_lag_slot(r, 2, &padded_parents, start_step, ring_slots);
                exp_sconv_slots[sc_base + 2] =
                    ref_tree_lag_slot(r, 3, &padded_parents, start_step, ring_slots);
                exp_sconv_slots[sc_base + 3] = ((start_step + r) % ring_slots) as u32;
            }
            pack_lanes.push(RelPosGpuTreePackLane {
                fixed_width: fixed_w,
                row_offset: row_off,
                start_step,
                ring_slots,
            });
            row_off += fixed_w;
        }

        let total_rows = row_off;
        let mut vt_buf = dev.buffer(verify_tokens.len() * 4).unwrap();
        let mut vp_buf = dev.buffer(verify_parent.len() * 4).unwrap();
        let mut vd_buf = dev.buffer(verify_depths.len() * 4).unwrap();
        let mut vm_buf = dev.buffer(verify_anc_masks.len() * 4).unwrap();
        let mut vw_buf = dev.buffer(verify_width.len() * 4).unwrap();
        vt_buf.write_u32(&verify_tokens).unwrap();
        let vp_u32: Vec<u32> = verify_parent.iter().map(|&v| v as u32).collect();
        vp_buf.write_u32(&vp_u32).unwrap();
        vd_buf.write_u32(&verify_depths).unwrap();
        vm_buf.write_u32(&verify_anc_masks).unwrap();
        vw_buf.write_u32(&verify_width).unwrap();

        // Pre-fill outputs with sentinel values to prove the kernel writes both active and tail zero slots.
        let mut tok_out = dev.buffer(total_rows * 4).unwrap();
        let mut attn_out = dev
            .buffer(num_lanes * MAX_SHORTCONV_BATCHED_ROWS * 8)
            .unwrap();
        let mut sconv_out = dev
            .buffer(num_lanes * MAX_SHORTCONV_BATCHED_ROWS * 16)
            .unwrap();
        tok_out.write_u32(&vec![0xBAD0_0001; total_rows]).unwrap();
        attn_out
            .write_u32(&vec![
                0xBAD0_0002;
                num_lanes * MAX_SHORTCONV_BATCHED_ROWS * 2
            ])
            .unwrap();
        sconv_out
            .write_u32(&vec![
                0xBAD0_0003;
                num_lanes * MAX_SHORTCONV_BATCHED_ROWS * 4
            ])
            .unwrap();

        let enc = dev.encode().unwrap();
        assert!(enc.supports_pack_relpos_gpu_tree_inputs());
        encode_pack_relpos_gpu_tree_inputs(
            &enc,
            &pack_lanes,
            RelPosGpuTreePackBuffers {
                verify_tokens: &vt_buf,
                verify_parent: &vp_buf,
                verify_depths: &vd_buf,
                verify_anc_masks: &vm_buf,
                verify_width: &vw_buf,
                token_ids: &tok_out,
                tree_attn_meta: &attn_out,
                tree_sconv_slots: &sconv_out,
            },
        )
        .unwrap();
        enc.finish().unwrap();

        assert_eq!(tok_out.read_u32().unwrap(), exp_tokens);
        assert_eq!(attn_out.read_u32().unwrap(), exp_attn_meta);
        assert_eq!(sconv_out.read_u32().unwrap(), exp_sconv_slots);

        // Negative controls: reject empty lanes, zero/oversized fixed_width, and zero ring_slots.
        let enc_neg = dev.encode().unwrap();
        let bufs = RelPosGpuTreePackBuffers {
            verify_tokens: &vt_buf,
            verify_parent: &vp_buf,
            verify_depths: &vd_buf,
            verify_anc_masks: &vm_buf,
            verify_width: &vw_buf,
            token_ids: &tok_out,
            tree_attn_meta: &attn_out,
            tree_sconv_slots: &sconv_out,
        };
        assert!(encode_pack_relpos_gpu_tree_inputs(&enc_neg, &[], bufs).is_err());
        assert!(encode_pack_relpos_gpu_tree_inputs(
            &enc_neg,
            &[RelPosGpuTreePackLane {
                fixed_width: 0,
                row_offset: 0,
                start_step: 0,
                ring_slots: 16,
            }],
            bufs,
        )
        .is_err());
        assert!(encode_pack_relpos_gpu_tree_inputs(
            &enc_neg,
            &[RelPosGpuTreePackLane {
                fixed_width: DRAFT_SELECT_MAX_WIDTH + 1,
                row_offset: 0,
                start_step: 0,
                ring_slots: 16,
            }],
            bufs,
        )
        .is_err());
        assert!(encode_pack_relpos_gpu_tree_inputs(
            &enc_neg,
            &[RelPosGpuTreePackLane {
                fixed_width: 4,
                row_offset: 0,
                start_step: 0,
                ring_slots: 0,
            }],
            bufs,
        )
        .is_err());
        enc_neg.finish().unwrap();
    }

    #[test]
    fn gpu_relpos_int8_tensor_gqa_split_t16_parity_and_speedup() {
        let dev = Device::open(RELPOS_ATTENTION_SPLIT_TENSOR_KERNELS).unwrap();
        if dev
            .max_threads_per_threadgroup(
                ATTN_RELPOS_PAGED_TREE_INT8_TENSOR_GQA_SPLIT_T16_HD128_KERNEL,
            )
            .is_none()
        {
            eprintln!("skipping REL_T16 test on non-Apple10 device");
            return;
        }
        let head_dim = 128usize;
        let num_kv_heads = 8usize;
        let num_q_heads = 24usize;
        let page_size = 32usize;
        let d_rel = 16usize;
        let rel_extent = 1024usize;
        let qk_clip_th = 4.0f32;
        let rel_clip_th = 3.0f32;
        let log_scale = Some((1024usize, 0.05f32));

        let rel_proj_raw = prng_f32(d_rel * rel_extent, 0x1111, 0.25);
        let mut rel_proj = vec![0.0f32; rel_proj_raw.len()];
        let mut rel_proj_t_bf16 = vec![0u8; rel_proj_raw.len() * 2];
        for dist in 0..rel_extent {
            for d in 0..d_rel {
                let v = rel_proj_raw[d * rel_extent + dist];
                let bits = v.to_bits();
                let rounded = ((bits.wrapping_add(0x7FFFu32 + ((bits >> 16) & 1u32))) >> 16) as u16;
                rel_proj[d * rel_extent + dist] = f32::from_bits(u32::from(rounded) << 16);
                let off = (dist * d_rel + d) * 2;
                rel_proj_t_bf16[off..off + 2].copy_from_slice(&rounded.to_le_bytes());
            }
        }
        let q_scale = prng_f32(num_q_heads * head_dim, 0x2222, 1.0);
        let r_scale = prng_f32(num_q_heads * d_rel, 0x3333, 1.0);
        let rel_proj_buf = upload_bytes(&dev, &f32_bytes(&rel_proj));
        let rel_proj_t_buf = upload_bytes(&dev, &rel_proj_t_bf16);
        let q_scale_buf = upload_bytes(&dev, &f32_bytes(&q_scale));
        let r_scale_buf = upload_bytes(&dev, &f32_bytes(&r_scale));

        let max_slots = 2048usize;
        let partial_v = dev.buffer(num_q_heads * max_slots * head_dim * 4).unwrap();
        let partial_ml = dev.buffer(num_q_heads * max_slots * 2 * 4).unwrap();
        let scratch = RelPosAttnSplitScratch {
            partial_v: &partial_v,
            partial_ml: &partial_ml,
            max_slots_per_head: max_slots,
        };

        // 1. Single-lane parity across causal/tree, BQ32/BQ64, short/SWA/long-with-prefix-split.
        for &(num_queries, start_pos, window_size, is_tree) in &[
            (8usize, 64usize, None, false),
            (8, 64, Some(1024), true),
            (16, 96, Some(1024), true),
            (16, 1500, Some(1024), true),
            (16, 2048, None, true),
            (32, 2048, None, false),
        ] {
            let total_tokens = start_pos + num_queries;
            let num_pages = total_tokens.div_ceil(page_size);
            let layout =
                KvPoolLayout::new(KvFormat::Int8, 1, page_size, num_kv_heads, head_dim).unwrap();
            let page_table: Vec<u32> = (0..num_pages as u32).rev().collect();
            let pool_bytes =
                populate_int8_pool(layout, 0, num_pages, &page_table, total_tokens, 0x4444);

            let q = prng_f32(num_queries * num_q_heads * head_dim, 0x5555, 0.8);
            let r_q = prng_f32(num_queries * num_q_heads * d_rel, 0x6666, 0.8);
            let sinks = prng_f32(num_queries * num_q_heads, 0x7777, 0.5);
            let attn_gate = prng_f32(num_queries * num_q_heads * head_dim, 0x8888, 1.2);
            let tree_vec = is_tree.then(|| build_branching_tree_meta(num_queries));
            let tm_buf = tree_vec.as_ref().map(|tm| {
                let mut flat = Vec::with_capacity(tm.len() * 2);
                for &(d, m) in tm {
                    flat.push(d);
                    flat.push(m);
                }
                upload_bytes(&dev, &u32_bytes(&flat))
            });

            let pool_buf = upload_bytes(&dev, &pool_bytes);
            let pt_buf = upload_bytes(&dev, &u32_bytes(&page_table));
            let q_buf = upload_bytes(&dev, &f32_bytes(&q));
            let r_q_buf = upload_bytes(&dev, &f32_bytes(&r_q));
            let sinks_buf = upload_bytes(&dev, &f32_bytes(&sinks));
            let gate_buf = upload_bytes(&dev, &f32_bytes(&attn_gate));
            let out_base = dev.buffer(q.len() * 4).unwrap();
            let out_t16 = dev.buffer(q.len() * 4).unwrap();

            let launch_base = RelPosPagedAttentionLaunch {
                num_queries,
                num_q_heads,
                num_kv_heads,
                head_dim,
                start_pos,
                window_size,
                layout,
                attn_layer: 0,
                pool: &pool_buf,
                page_table: &pt_buf,
                max_pages: num_pages,
                q: &q_buf,
                f32_batch_kv: None,
                qk_clip: Some((qk_clip_th, Some(&q_scale_buf), false)),
                value_rms_norm_eps: None,
                rel_pos: Some(RelPosBiasLaunch {
                    r_queries: &r_q_buf,
                    rel_proj: &rel_proj_buf,
                    rel_dim: d_rel,
                    rel_extent,
                    clip_threshold: Some(rel_clip_th),
                    clip_scale: Some(&r_scale_buf),
                }),
                sinks: Some(&sinks_buf),
                attn_gate: Some(&gate_buf),
                log_scale,
                out: &out_base,
            };
            let launch_t16 = RelPosPagedAttentionLaunch {
                out: &out_t16,
                ..launch_base
            };

            let enc = dev.encode().unwrap();
            encode_relpos_paged_int8_tensor_gqa_split_t16_opt(
                &enc,
                launch_base,
                scratch,
                tm_buf.as_ref(),
                None,
                None,
            )
            .unwrap();
            encode_relpos_paged_int8_tensor_gqa_split_t16_opt(
                &enc,
                launch_t16,
                scratch,
                tm_buf.as_ref(),
                None,
                Some(&rel_proj_t_buf),
            )
            .unwrap();
            enc.finish().unwrap();

            let a = read_f32(&out_base, q.len());
            let b = read_f32(&out_t16, q.len());
            let max_diff = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "single REL_T16 mismatch (q={num_queries}, sp={start_pos}, swa={window_size:?}, tree={is_tree}): max_diff={max_diff}"
            );
        }

        // 2. Multi-lane b8 batched tree parity (2 lanes x 16 rows, SWA-1024 + long full).
        for &(sp0, sp1, swa) in &[(96usize, 128usize, Some(1024usize)), (1800, 1400, None)] {
            let l_rows = 16usize;
            let total_q = l_rows * 2;
            let n0 = (sp0 + l_rows).div_ceil(page_size);
            let n1 = (sp1 + l_rows).div_ceil(page_size);
            let total_pages = n0 + n1;
            let layout =
                KvPoolLayout::new(KvFormat::Int8, 1, page_size, num_kv_heads, head_dim).unwrap();
            let pt0: Vec<u32> = (0..n0 as u32).collect();
            let pt1: Vec<u32> = (n0 as u32..total_pages as u32).collect();
            let all_pt: Vec<u32> = (0..total_pages as u32).collect();
            let pool_bytes = populate_int8_pool(
                layout,
                0,
                total_pages,
                &all_pt,
                total_pages * page_size,
                0x9999,
            );

            let q = prng_f32(total_q * num_q_heads * head_dim, 0xBBBB, 0.8);
            let r_q = prng_f32(total_q * num_q_heads * d_rel, 0xCCCC, 0.8);
            let sinks = prng_f32(total_q * num_q_heads, 0xDDDD, 0.5);
            let attn_gate = prng_f32(total_q * num_q_heads * head_dim, 0xEEEE, 1.2);
            let tm0 = build_branching_tree_meta(l_rows);
            let tm1 = build_branching_tree_meta(l_rows);
            let mut tm_flat = vec![0u32; 2 * 32 * 2];
            for (li, tm) in [&tm0, &tm1].iter().enumerate() {
                for (i, &(d, m)) in tm.iter().enumerate() {
                    tm_flat[(li * 32 + i) * 2] = d;
                    tm_flat[(li * 32 + i) * 2 + 1] = m;
                }
            }
            let pool_buf = upload_bytes(&dev, &pool_bytes);
            let pt0_buf = upload_bytes(&dev, &u32_bytes(&pt0));
            let pt1_buf = upload_bytes(&dev, &u32_bytes(&pt1));
            let q_buf = upload_bytes(&dev, &f32_bytes(&q));
            let r_q_buf = upload_bytes(&dev, &f32_bytes(&r_q));
            let sinks_buf = upload_bytes(&dev, &f32_bytes(&sinks));
            let gate_buf = upload_bytes(&dev, &f32_bytes(&attn_gate));
            let tm_buf = upload_bytes(&dev, &u32_bytes(&tm_flat));
            let out_base = dev.buffer(q.len() * 4).unwrap();
            let out_t16 = dev.buffer(q.len() * 4).unwrap();

            let lanes = [
                RelPosPagedLaneSlice {
                    row_offset: 0,
                    rows: l_rows,
                    start_pos: sp0,
                    window_size: swa,
                    page_table: &pt0_buf,
                    max_pages: n0,
                },
                RelPosPagedLaneSlice {
                    row_offset: l_rows,
                    rows: l_rows,
                    start_pos: sp1,
                    window_size: swa,
                    page_table: &pt1_buf,
                    max_pages: n1,
                },
            ];
            let cfg_base = RelPosPagedAttentionLaunch {
                num_queries: total_q,
                num_q_heads,
                num_kv_heads,
                head_dim,
                start_pos: 0,
                window_size: swa,
                layout,
                attn_layer: 0,
                pool: &pool_buf,
                page_table: &pt0_buf,
                max_pages: n0,
                q: &q_buf,
                f32_batch_kv: None,
                qk_clip: Some((qk_clip_th, Some(&q_scale_buf), false)),
                value_rms_norm_eps: None,
                rel_pos: Some(RelPosBiasLaunch {
                    r_queries: &r_q_buf,
                    rel_proj: &rel_proj_buf,
                    rel_dim: d_rel,
                    rel_extent,
                    clip_threshold: Some(rel_clip_th),
                    clip_scale: Some(&r_scale_buf),
                }),
                sinks: Some(&sinks_buf),
                attn_gate: Some(&gate_buf),
                log_scale,
                out: &out_base,
            };
            let cfg_t16 = RelPosPagedAttentionLaunch {
                out: &out_t16,
                ..cfg_base
            };

            let enc = dev.encode().unwrap();
            encode_relpos_paged_int8_tensor_gqa_split_batched_t16_opt(
                &enc,
                cfg_base,
                &lanes,
                scratch,
                Some(&tm_buf),
                None,
                None,
            )
            .unwrap();
            encode_relpos_paged_int8_tensor_gqa_split_batched_t16_opt(
                &enc,
                cfg_t16,
                &lanes,
                scratch,
                Some(&tm_buf),
                None,
                Some(&rel_proj_t_buf),
            )
            .unwrap();
            enc.finish().unwrap();

            let a = read_f32(&out_base, q.len());
            let b = read_f32(&out_t16, q.len());
            let max_diff = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "batched REL_T16 mismatch (sp0={sp0}, sp1={sp1}, swa={swa:?}): max_diff={max_diff}"
            );
        }

        // 3. Microbenchmark: 48 layers x (q=8, sp=96, SWA-1024, tree) old vs REL_T16.
        let num_queries = 8usize;
        let start_pos = 96usize;
        let total_tokens = start_pos + num_queries;
        let num_pages = total_tokens.div_ceil(page_size);
        let layout =
            KvPoolLayout::new(KvFormat::Int8, 1, page_size, num_kv_heads, head_dim).unwrap();
        let page_table: Vec<u32> = (0..num_pages as u32).collect();
        let pool_bytes =
            populate_int8_pool(layout, 0, num_pages, &page_table, total_tokens, 0x1234);
        let q = prng_f32(num_queries * num_q_heads * head_dim, 0x2345, 0.8);
        let r_q = prng_f32(num_queries * num_q_heads * d_rel, 0x3456, 0.8);
        let sinks = prng_f32(num_queries * num_q_heads, 0x4567, 0.5);
        let attn_gate = prng_f32(num_queries * num_q_heads * head_dim, 0x5678, 1.2);
        let tm_vec = build_branching_tree_meta(num_queries);
        let mut tm_flat = Vec::with_capacity(tm_vec.len() * 2);
        for &(d, m) in &tm_vec {
            tm_flat.push(d);
            tm_flat.push(m);
        }
        let pool_buf = upload_bytes(&dev, &pool_bytes);
        let pt_buf = upload_bytes(&dev, &u32_bytes(&page_table));
        let q_buf = upload_bytes(&dev, &f32_bytes(&q));
        let r_q_buf = upload_bytes(&dev, &f32_bytes(&r_q));
        let sinks_buf = upload_bytes(&dev, &f32_bytes(&sinks));
        let gate_buf = upload_bytes(&dev, &f32_bytes(&attn_gate));
        let tm_buf = upload_bytes(&dev, &u32_bytes(&tm_flat));
        let out_buf = dev.buffer(q.len() * 4).unwrap();
        let launch = RelPosPagedAttentionLaunch {
            num_queries,
            num_q_heads,
            num_kv_heads,
            head_dim,
            start_pos,
            window_size: Some(1024),
            layout,
            attn_layer: 0,
            pool: &pool_buf,
            page_table: &pt_buf,
            max_pages: num_pages,
            q: &q_buf,
            f32_batch_kv: None,
            qk_clip: Some((qk_clip_th, Some(&q_scale_buf), false)),
            value_rms_norm_eps: None,
            rel_pos: Some(RelPosBiasLaunch {
                r_queries: &r_q_buf,
                rel_proj: &rel_proj_buf,
                rel_dim: d_rel,
                rel_extent,
                clip_threshold: Some(rel_clip_th),
                clip_scale: Some(&r_scale_buf),
            }),
            sinks: Some(&sinks_buf),
            attn_gate: Some(&gate_buf),
            log_scale,
            out: &out_buf,
        };
        let time_48 = |rp_t: Option<&Buffer>| -> f64 {
            for _ in 0..3 {
                let enc = dev.encode().unwrap();
                for _ in 0..48 {
                    encode_relpos_paged_int8_tensor_gqa_split_t16_opt(
                        &enc,
                        launch,
                        scratch,
                        Some(&tm_buf),
                        None,
                        rp_t,
                    )
                    .unwrap();
                }
                enc.finish().unwrap();
            }
            let t0 = std::time::Instant::now();
            let iters = 10usize;
            for _ in 0..iters {
                let enc = dev.encode().unwrap();
                for _ in 0..48 {
                    encode_relpos_paged_int8_tensor_gqa_split_t16_opt(
                        &enc,
                        launch,
                        scratch,
                        Some(&tm_buf),
                        None,
                        rp_t,
                    )
                    .unwrap();
                }
                enc.finish().unwrap();
            }
            t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64)
        };
        let old_ms = time_48(None);
        let t16_ms = time_48(Some(&rel_proj_t_buf));
        eprintln!(
            "REL_T16 48-layer microbench (q=8, sp=96, SWA-1024, tree): old={old_ms:.3} ms, t16={t16_ms:.3} ms ({:.2}x)",
            old_ms / t16_ms.max(1e-6)
        );
    }
}
