//! Model-agnostic host dispatch wrappers for Compressed IndexPool / Dynamic
//! Sparse Attention (DSA) kernels (`nn_dsa_indexer.metal`).

#![forbid(unsafe_code)]

use std::mem::size_of;

use super::loop_ops::{check_buf_align16, check_buf_bytes};
use super::mla::{MlaTreeSpec, MAX_MLA_TREE_NODES};
use super::{Buffer, Encoder, GpuError};

/// Library stem for Compressed IndexPool DSA kernels (`genie.metallib`).
pub const DSA_INDEXER_KERNEL_STEM: &str = "nn_dsa_indexer";

/// Canonical DSA indexer channel width per head (`128`).
pub const DSA_IDX_DIM: usize = 128;

/// Canonical DSA `ivg` cache row width (`128` `iv` + `128` `ig` = `256` FP16 elements).
pub const DSA_IVG_ROW_DIM: usize = 256;

/// Canonical DSA compression group size (`4` consecutive tokens per pooled key).
pub const DSA_POOL_RATIO: usize = 4;

/// Canonical DSA query head count (`16`).
pub const DEFAULT_DSA_NUM_HEADS: usize = 16;

/// Canonical DSA top-k pooled groups (`511`, yielding `<= 511 * 4 + 4 = 2048` keys).
pub const DEFAULT_DSA_TOP_POOLS: usize = 511;

/// Canonical DSA maximum selected key slots per token (`2048`).
pub const DEFAULT_DSA_MAX_KEYS: usize = 2048;

pub const DSA_IDX_STORE_KERNEL: &str = "dsa_idx_store_f16";
pub const DSA_IDX_POOL_KERNEL: &str = "dsa_idx_pool_f16";
pub const DSA_IDX_POOL_MROPE_KERNEL: &str = "dsa_idx_pool_mrope_f16";
pub const DSA_IDX_POOL_TREE_KERNEL: &str = "dsa_idx_pool_tree_f16";
pub const DSA_IDX_Q_ROPE_KERNEL: &str = "dsa_idx_q_rope_f16";
pub const DSA_IDX_Q_ROPE_TREE_KERNEL: &str = "dsa_idx_q_rope_tree_f16";
pub const DSA_IDX_Q_MROPE_KERNEL: &str = "dsa_idx_q_mrope_f16";
pub const DSA_IDX_SCORE_KERNEL: &str = "dsa_idx_score_f32";
pub const DSA_IDX_SCORE_TREE_KERNEL: &str = "dsa_idx_score_tree_f32";
pub const DSA_IDX_SELECT_KERNEL: &str = "dsa_idx_select_i32";
pub const DSA_IDX_SELECT_TREE_KERNEL: &str = "dsa_idx_select_tree_i32";
pub const DSA_IDX_COMPACT_KV_IVG_KERNEL: &str = "dsa_idx_compact_kv_ivg_f16";

/// Default finite pin added to the newest visible candidate block (`+1e30f`).
pub const DEFAULT_DSA_CAND_PIN: f32 = 1.0e30;

pub const DSA_TWOLEVEL_SCORE_F16K_KERNEL: &str = "dsa_twolevel_score_f16k_f32";
pub const DSA_TWOLEVEL_SCORE_F32K_KERNEL: &str = "dsa_twolevel_score_f32k_f32";
pub const DSA_TWOLEVEL_BLOCK_TOPK_KERNEL: &str = "dsa_twolevel_block_topk_i32";
pub const DSA_TWOLEVEL_FINE_TOPK_KERNEL: &str = "dsa_twolevel_fine_topk_i32";
pub const DSA_TWOLEVEL_SCORE_CANDIDATES_F16K_KERNEL: &str =
    "dsa_twolevel_score_candidates_f16k_f32";
pub const DSA_TWOLEVEL_SCORE_CANDIDATES_F32K_KERNEL: &str =
    "dsa_twolevel_score_candidates_f32k_f32";
pub const DSA_TWOLEVEL_SELECT_CANDIDATES_KERNEL: &str = "dsa_twolevel_select_candidates_i32";
pub const DSA_TOK_LAYERNORM_F32_KERNEL: &str = "dsa_tok_layernorm_f32";
pub const DSA_TOK_K_NORM_STORE_F16_KERNEL: &str = "dsa_tok_k_norm_store_f16";
pub const DSA_TOK_NOPE_SCORE_F32_KERNEL: &str = "dsa_tok_nope_score_f32";
pub const DSA_TOK_SELECT_TOPK_I32_KERNEL: &str = "dsa_tok_select_topk_i32";

/// `page_table`-aware NoPE Sparse MQA (`head_dim = 256`, `kheads = 1`, `KV_FMT_BF16`).
pub const DSA_MQA_PAGED_HD256_BF16_KERNEL: &str = "dsa_mqa_paged_hd256_bf16";
/// `page_table`-aware NoPE Sparse MQA (`head_dim = 256`, `kheads = 1`, `KV_FMT_INT8`).
pub const DSA_MQA_PAGED_HD256_INT8_KERNEL: &str = "dsa_mqa_paged_hd256_int8";

/// Library stem for Apple10+ Metal 4 paged GQA/MQA sparse+dense causal attention
/// (`genie-tensor.metallib`).
pub const PAGED_GQA_SPARSE_TENSOR_KERNEL_STEM: &str = "nn_paged_gqa_sparse_tensor";
pub const ATTN_PAGED_GQA_SPARSE_TENSOR_HD128_BF16_KERNEL: &str =
    "attn_paged_gqa_sparse_tensor_hd128_bf16";
pub const ATTN_PAGED_GQA_SPARSE_TENSOR_HD128_INT8_KERNEL: &str =
    "attn_paged_gqa_sparse_tensor_hd128_int8";
pub const ATTN_PAGED_GQA_SPARSE_TENSOR_HD256_BF16_KERNEL: &str =
    "attn_paged_gqa_sparse_tensor_hd256_bf16";
pub const ATTN_PAGED_GQA_SPARSE_TENSOR_HD256_INT8_KERNEL: &str =
    "attn_paged_gqa_sparse_tensor_hd256_int8";
pub const ATTN_PAGED_GQA_SPARSE_SPLIT_COMBINE_HD128_F32_KERNEL: &str =
    "attn_paged_gqa_sparse_split_combine_hd128_f32";
pub const ATTN_PAGED_GQA_SPARSE_SPLIT_COMBINE_HD256_F32_KERNEL: &str =
    "attn_paged_gqa_sparse_split_combine_hd256_f32";

/// Every MSL entry point compiled from `nn_paged_gqa_sparse_tensor.metal`.
pub const PAGED_GQA_SPARSE_TENSOR_KERNELS: &[&str] = &[
    ATTN_PAGED_GQA_SPARSE_TENSOR_HD128_BF16_KERNEL,
    ATTN_PAGED_GQA_SPARSE_TENSOR_HD128_INT8_KERNEL,
    ATTN_PAGED_GQA_SPARSE_TENSOR_HD256_BF16_KERNEL,
    ATTN_PAGED_GQA_SPARSE_TENSOR_HD256_INT8_KERNEL,
    ATTN_PAGED_GQA_SPARSE_SPLIT_COMBINE_HD128_F32_KERNEL,
    ATTN_PAGED_GQA_SPARSE_SPLIT_COMBINE_HD256_F32_KERNEL,
];

/// Minimum / default / maximum query micro-batch rows for token-level NoPE DSA scoring
/// so 1M-context scoring stays bounded in scratch memory (never multi-GiB).
pub const MIN_DSA_TOK_MICRO_BATCH: usize = 16;
pub const DEFAULT_DSA_TOK_MICRO_BATCH: usize = 32;
pub const MAX_DSA_TOK_MICRO_BATCH: usize = 64;

/// Every MSL entry point compiled from `nn_dsa_indexer.metal`.
pub const DSA_INDEXER_KERNELS: &[&str] = &[
    DSA_IDX_STORE_KERNEL,
    DSA_IDX_POOL_KERNEL,
    DSA_IDX_POOL_MROPE_KERNEL,
    DSA_IDX_POOL_TREE_KERNEL,
    DSA_IDX_Q_ROPE_KERNEL,
    DSA_IDX_Q_ROPE_TREE_KERNEL,
    DSA_IDX_Q_MROPE_KERNEL,
    DSA_IDX_SCORE_KERNEL,
    DSA_IDX_SCORE_TREE_KERNEL,
    DSA_IDX_SELECT_KERNEL,
    DSA_IDX_SELECT_TREE_KERNEL,
    DSA_IDX_COMPACT_KV_IVG_KERNEL,
    DSA_TWOLEVEL_SCORE_F16K_KERNEL,
    DSA_TWOLEVEL_SCORE_F32K_KERNEL,
    DSA_TWOLEVEL_BLOCK_TOPK_KERNEL,
    DSA_TWOLEVEL_FINE_TOPK_KERNEL,
    DSA_TWOLEVEL_SCORE_CANDIDATES_F16K_KERNEL,
    DSA_TWOLEVEL_SCORE_CANDIDATES_F32K_KERNEL,
    DSA_TWOLEVEL_SELECT_CANDIDATES_KERNEL,
    DSA_TOK_LAYERNORM_F32_KERNEL,
    DSA_TOK_K_NORM_STORE_F16_KERNEL,
    DSA_TOK_NOPE_SCORE_F32_KERNEL,
    DSA_TOK_SELECT_TOPK_I32_KERNEL,
];

/// Paged NoPE Sparse MQA kernels in `nn_attn_paged.metal`.
pub const DSA_MQA_PAGED_KERNELS: &[&str] = &[
    DSA_MQA_PAGED_HD256_BF16_KERNEL,
    DSA_MQA_PAGED_HD256_INT8_KERNEL,
];

/// Zero-CPU-sync two-level direct GPU DSA indexer entry points in `nn_dsa_indexer.metal`.
pub const TWOLEVEL_DSA_KERNELS: &[&str] = &[
    DSA_TWOLEVEL_SCORE_F16K_KERNEL,
    DSA_TWOLEVEL_SCORE_F32K_KERNEL,
    DSA_TWOLEVEL_BLOCK_TOPK_KERNEL,
    DSA_TWOLEVEL_FINE_TOPK_KERNEL,
    DSA_TWOLEVEL_SCORE_CANDIDATES_F16K_KERNEL,
    DSA_TWOLEVEL_SCORE_CANDIDATES_F32K_KERNEL,
    DSA_TWOLEVEL_SELECT_CANDIDATES_KERNEL,
];

/// Collect all DSA IndexPool kernels for [`super::Device::open`].
pub fn required_dsa_kernels() -> Vec<&'static str> {
    DSA_INDEXER_KERNELS.to_vec()
}

fn check_min_bytes(buf: &Buffer, min_bytes: usize, label: &str) -> Result<(), GpuError> {
    if buf.len() < min_bytes {
        return Err(GpuError::Encode(format!(
            "{label} buffer holds {} bytes, need at least {min_bytes}",
            buf.len()
        )));
    }
    Ok(())
}

/// Shape descriptor for `dsa_idx_store_f16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsaStoreShape {
    pub tokens: usize,
    pub p0: usize,
    pub ring_capacity: usize,
    pub iv_stride: usize,
    pub ig_stride: usize,
}

metal_params! {
    /// Mirrors `struct DsaStoreParams` in `crates/metal/kernels/nn_dsa_indexer.metal`.
    struct DsaStoreParams {
        tokens: u32,
        p0: u32,
        ring_capacity: u32,
        iv_stride: u32,
        ig_stride: u32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

metal_params! {
    /// Mirrors `struct DsaPoolParams` in `crates/metal/kernels/nn_dsa_indexer.metal`.
    struct DsaPoolParams {
        group_start: u32,
        group_count: u32,
        p0: u32,
        ring_capacity: u32,
        pos_base_token: u32,
        theta: f32,
        eps: f32,
        pad0: u32,
    }
}

metal_params! {
    /// Mirrors `struct DsaQRopeParams` in `crates/metal/kernels/nn_dsa_indexer.metal`.
    struct DsaQRopeParams {
        tokens: u32,
        num_heads: u32,
        p0: u32,
        pos_row_offset: u32,
        theta: f32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

metal_params! {
    /// Mirrors `struct DsaScoreParams` in `crates/metal/kernels/nn_dsa_indexer.metal`.
    struct DsaScoreParams {
        tokens: u32,
        num_heads: u32,
        p0: u32,
        total_groups: u32,
        score_stride: u32,
        head_scale: f32,
        pad0: u32,
        pad1: u32,
    }
}

metal_params! {
    /// Mirrors `struct DsaSelectParams` in `crates/metal/kernels/nn_dsa_indexer.metal`.
    struct DsaSelectParams {
        tokens: u32,
        p0: u32,
        top_pools: u32,
        max_keys: u32,
        score_stride: u32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

metal_params! {
    /// Mirrors `struct DsaCompactKvIvgParams` in `crates/metal/kernels/nn_dsa_indexer.metal`.
    struct DsaCompactKvIvgParams {
        p0: u32,
        kv_ring_capacity: u32,
        ivg_ring_capacity: u32,
        kv_row_dim: u32,
        accepted_len: u32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
        accepted_nodes: [u32; 8],
    }
}

impl DsaStoreShape {
    pub fn contiguous(tokens: usize, p0: usize, ring_capacity: usize) -> Result<Self, GpuError> {
        if tokens == 0 {
            return Err(GpuError::Encode(
                "DsaStoreShape requires non-zero tokens".to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            p0,
            ring_capacity,
            iv_stride: DSA_IDX_DIM,
            ig_stride: DSA_IDX_DIM,
        })
    }

    fn to_params(self) -> DsaStoreParams {
        DsaStoreParams {
            tokens: self.tokens as u32,
            p0: self.p0 as u32,
            ring_capacity: self.ring_capacity as u32,
            iv_stride: self.iv_stride as u32,
            ig_stride: self.ig_stride as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        }
    }
}

/// Shape descriptor for `dsa_idx_pool*`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DsaPoolShape {
    pub group_start: usize,
    pub group_count: usize,
    pub p0: usize,
    pub ring_capacity: usize,
    pub pos_base_token: usize,
    pub theta: f32,
    pub eps: f32,
}

impl DsaPoolShape {
    /// Compute the range `[group_start, group_start + group_count)` of 4-token groups
    /// newly completed when advancing context from `p0` to `p0 + tokens`.
    ///
    /// Note: `group_count` may be `0` when `tokens < 4` does not cross a 4-token boundary;
    /// `encode_dsa_idx_pool` treats `group_count == 0` as a validated no-op.
    pub fn for_token_span(
        p0: usize,
        tokens: usize,
        ring_capacity: usize,
        theta: f32,
        eps: f32,
    ) -> Result<Self, GpuError> {
        if !theta.is_finite() || theta <= 0.0 || !eps.is_finite() || eps <= 0.0 {
            return Err(GpuError::Encode(
                "DsaPoolShape requires positive finite theta and eps".to_owned(),
            ));
        }
        let group_start = p0 / DSA_POOL_RATIO;
        let group_end = (p0 + tokens) / DSA_POOL_RATIO;
        Ok(Self {
            group_start,
            group_count: group_end.saturating_sub(group_start),
            p0,
            ring_capacity,
            pos_base_token: 0,
            theta,
            eps,
        })
    }

    pub const fn with_pos_base_token(mut self, pos_base_token: usize) -> Self {
        self.pos_base_token = pos_base_token;
        self
    }

    fn to_params(self) -> DsaPoolParams {
        DsaPoolParams {
            group_start: self.group_start as u32,
            group_count: self.group_count as u32,
            p0: self.p0 as u32,
            ring_capacity: self.ring_capacity as u32,
            pos_base_token: self.pos_base_token as u32,
            theta: self.theta,
            eps: self.eps,
            pad0: 0,
        }
    }
}

/// Shape descriptor for `dsa_idx_q_rope*` (`[tokens, num_heads, 128]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DsaQRopeShape {
    pub tokens: usize,
    pub num_heads: usize,
    pub p0: usize,
    pub pos_row_offset: usize,
    pub theta: f32,
}

impl DsaQRopeShape {
    pub fn new(tokens: usize, num_heads: usize, p0: usize, theta: f32) -> Result<Self, GpuError> {
        if tokens == 0 || num_heads == 0 || !theta.is_finite() || theta <= 0.0 {
            return Err(GpuError::Encode(
                "DsaQRopeShape requires non-zero tokens/num_heads and positive finite theta"
                    .to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            num_heads,
            p0,
            pos_row_offset: 0,
            theta,
        })
    }

    pub const fn with_pos_row_offset(mut self, pos_row_offset: usize) -> Self {
        self.pos_row_offset = pos_row_offset;
        self
    }

    fn to_params(self) -> DsaQRopeParams {
        DsaQRopeParams {
            tokens: self.tokens as u32,
            num_heads: self.num_heads as u32,
            p0: self.p0 as u32,
            pos_row_offset: self.pos_row_offset as u32,
            theta: self.theta,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        }
    }
}

/// Shape descriptor for `dsa_idx_score*`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DsaScoreShape {
    pub tokens: usize,
    pub num_heads: usize,
    pub p0: usize,
    pub total_groups: usize,
    pub score_stride: usize,
    pub head_scale: f32,
}

impl DsaScoreShape {
    pub fn new(
        tokens: usize,
        num_heads: usize,
        p0: usize,
        total_groups: usize,
        score_stride: usize,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || num_heads == 0 {
            return Err(GpuError::Encode(
                "DsaScoreShape requires non-zero tokens and num_heads".to_owned(),
            ));
        }
        if score_stride < total_groups {
            return Err(GpuError::Encode(format!(
                "DsaScoreShape score_stride ({score_stride}) < total_groups ({total_groups})"
            )));
        }
        let head_scale = 1.0f32 / ((DSA_IDX_DIM * num_heads) as f32).sqrt();
        Ok(Self {
            tokens,
            num_heads,
            p0,
            total_groups,
            score_stride,
            head_scale,
        })
    }

    fn to_params(self) -> DsaScoreParams {
        DsaScoreParams {
            tokens: self.tokens as u32,
            num_heads: self.num_heads as u32,
            p0: self.p0 as u32,
            total_groups: self.total_groups as u32,
            score_stride: self.score_stride as u32,
            head_scale: self.head_scale,
            pad0: 0,
            pad1: 0,
        }
    }
}

/// Shape descriptor for `dsa_idx_select*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsaSelectShape {
    pub tokens: usize,
    pub p0: usize,
    pub top_pools: usize,
    pub max_keys: usize,
    pub score_stride: usize,
}

impl DsaSelectShape {
    pub fn new(
        tokens: usize,
        p0: usize,
        top_pools: usize,
        max_keys: usize,
        score_stride: usize,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || top_pools == 0 {
            return Err(GpuError::Encode(
                "DsaSelectShape requires non-zero tokens and top_pools".to_owned(),
            ));
        }
        let needed_keys = top_pools * DSA_POOL_RATIO + DSA_POOL_RATIO;
        if max_keys < needed_keys {
            return Err(GpuError::Encode(format!(
                "DsaSelectShape max_keys ({max_keys}) must be >= 4 * top_pools + 4 ({needed_keys})"
            )));
        }
        Ok(Self {
            tokens,
            p0,
            top_pools,
            max_keys,
            score_stride,
        })
    }

    fn to_params(self) -> DsaSelectParams {
        DsaSelectParams {
            tokens: self.tokens as u32,
            p0: self.p0 as u32,
            top_pools: self.top_pools as u32,
            max_keys: self.max_keys as u32,
            score_stride: self.score_stride as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        }
    }
}

// ============================================================================
// Host Dispatch Wrappers
// ============================================================================

/// Store FP32 `iv [T, 128]` and `ig [T, 128]` into FP16 `ivg [max_ctx, 256]`.
pub fn encode_dsa_idx_store(
    encoder: &Encoder<'_>,
    shape: DsaStoreShape,
    iv: &Buffer,
    iv_offset_bytes: usize,
    ig: &Buffer,
    ig_offset_bytes: usize,
    ivg_cache: &Buffer,
) -> Result<(), GpuError> {
    if shape.tokens == 0 || shape.iv_stride < DSA_IDX_DIM || shape.ig_stride < DSA_IDX_DIM {
        return Err(GpuError::Encode(
            "encode_dsa_idx_store invalid shape".to_owned(),
        ));
    }
    let iv_elems = (shape.tokens - 1) * shape.iv_stride + DSA_IDX_DIM;
    let ig_elems = (shape.tokens - 1) * shape.ig_stride + DSA_IDX_DIM;
    check_min_bytes(
        iv,
        iv_offset_bytes + iv_elems * size_of::<f32>(),
        "dsa_idx_store iv",
    )?;
    check_min_bytes(
        ig,
        ig_offset_bytes + ig_elems * size_of::<f32>(),
        "dsa_idx_store ig",
    )?;
    let min_slots = if shape.ring_capacity > 0 {
        shape.ring_capacity
    } else {
        shape.p0 + shape.tokens
    };
    check_min_bytes(
        ivg_cache,
        min_slots * DSA_IVG_ROW_DIM * size_of::<u16>(),
        "dsa_idx_store ivg_cache",
    )?;

    encoder.bind_at(0, iv, iv_offset_bytes);
    encoder.bind_at(1, ig, ig_offset_bytes);
    encoder.bind(2, ivg_cache);
    encoder.set_bytes(3, shape.to_params().as_bytes());
    encoder.dispatch_threadgroups(DSA_IDX_STORE_KERNEL, shape.tokens, 1, DSA_IDX_DIM)
}

/// Pool completed 4-token groups `[group_start, group_start + group_count)` into `pooled [max_groups, 128]` FP16.
pub fn encode_dsa_idx_pool(
    encoder: &Encoder<'_>,
    shape: DsaPoolShape,
    ivg_cache: &Buffer,
    intra_group_ape: &Buffer,
    key_norm: &Buffer,
    pooled_cache: &Buffer,
) -> Result<(), GpuError> {
    check_min_bytes(
        intra_group_ape,
        DSA_POOL_RATIO * DSA_IDX_DIM * size_of::<f32>(),
        "dsa_idx_pool intra_group_ape",
    )?;
    check_min_bytes(
        key_norm,
        DSA_IDX_DIM * size_of::<f32>(),
        "dsa_idx_pool key_norm",
    )?;
    if shape.group_count == 0 {
        return Ok(());
    }
    let max_g = shape.group_start + shape.group_count;
    let min_slots = if shape.ring_capacity > 0 {
        shape.ring_capacity
    } else {
        max_g * DSA_POOL_RATIO
    };
    check_min_bytes(
        ivg_cache,
        min_slots * DSA_IVG_ROW_DIM * size_of::<u16>(),
        "dsa_idx_pool ivg_cache",
    )?;
    check_min_bytes(
        pooled_cache,
        max_g * DSA_IDX_DIM * size_of::<u16>(),
        "dsa_idx_pool pooled_cache",
    )?;

    encoder.bind(0, ivg_cache);
    encoder.bind(1, intra_group_ape);
    encoder.bind(2, key_norm);
    encoder.bind(3, pooled_cache);
    encoder.set_bytes(4, shape.to_params().as_bytes());
    encoder.dispatch_threadgroups(DSA_IDX_POOL_KERNEL, shape.group_count, 1, DSA_IDX_DIM)
}

/// 3D `(t, h, w)` MRoPE variant of [`encode_dsa_idx_pool`].
#[allow(clippy::too_many_arguments)]
pub fn encode_dsa_idx_pool_mrope(
    encoder: &Encoder<'_>,
    shape: DsaPoolShape,
    ivg_cache: &Buffer,
    intra_group_ape: &Buffer,
    key_norm: &Buffer,
    positions: &Buffer,
    selector: &Buffer,
    pooled_cache: &Buffer,
) -> Result<(), GpuError> {
    check_min_bytes(
        intra_group_ape,
        DSA_POOL_RATIO * DSA_IDX_DIM * size_of::<f32>(),
        "dsa_idx_pool_mrope intra_group_ape",
    )?;
    check_min_bytes(
        key_norm,
        DSA_IDX_DIM * size_of::<f32>(),
        "dsa_idx_pool_mrope key_norm",
    )?;
    check_min_bytes(selector, 32, "dsa_idx_pool_mrope selector")?;
    if shape.group_count == 0 {
        return Ok(());
    }
    let first_tok = 4 * shape.group_start;
    if first_tok < shape.pos_base_token {
        return Err(GpuError::Encode(format!(
            "dsa_idx_pool_mrope first group token ({first_tok}) < pos_base_token ({})",
            shape.pos_base_token
        )));
    }
    let last_tok_row = 4 * (shape.group_start + shape.group_count - 1) - shape.pos_base_token;
    check_min_bytes(
        positions,
        (last_tok_row + 1) * 3 * size_of::<i32>(),
        "dsa_idx_pool_mrope positions",
    )?;
    let max_g = shape.group_start + shape.group_count;
    let min_slots = if shape.ring_capacity > 0 {
        shape.ring_capacity
    } else {
        max_g * DSA_POOL_RATIO
    };
    check_min_bytes(
        ivg_cache,
        min_slots * DSA_IVG_ROW_DIM * size_of::<u16>(),
        "dsa_idx_pool_mrope ivg_cache",
    )?;
    check_min_bytes(
        pooled_cache,
        max_g * DSA_IDX_DIM * size_of::<u16>(),
        "dsa_idx_pool_mrope pooled_cache",
    )?;

    encoder.bind(0, ivg_cache);
    encoder.bind(1, intra_group_ape);
    encoder.bind(2, key_norm);
    encoder.bind(3, positions);
    encoder.bind(4, selector);
    encoder.bind(5, pooled_cache);
    encoder.set_bytes(6, shape.to_params().as_bytes());
    encoder.dispatch_threadgroups(DSA_IDX_POOL_MROPE_KERNEL, shape.group_count, 1, DSA_IDX_DIM)
}

/// Tree-8 scratch variant of `dsa_idx_pool`: stages up to 2 completed groups per candidate node
/// into `tmp_pooled [tree.num_nodes * 2, 128]` FP16 without mutating committed `pooled_cache`.
pub fn encode_dsa_idx_pool_tree(
    encoder: &Encoder<'_>,
    shape: DsaPoolShape,
    tree: MlaTreeSpec,
    ivg_cache: &Buffer,
    intra_group_ape: &Buffer,
    key_norm: &Buffer,
    tmp_pooled: &Buffer,
) -> Result<(), GpuError> {
    check_min_bytes(
        intra_group_ape,
        DSA_POOL_RATIO * DSA_IDX_DIM * size_of::<f32>(),
        "dsa_idx_pool_tree intra_group_ape",
    )?;
    check_min_bytes(
        key_norm,
        DSA_IDX_DIM * size_of::<f32>(),
        "dsa_idx_pool_tree key_norm",
    )?;
    check_min_bytes(
        tmp_pooled,
        tree.num_nodes() * 2 * DSA_IDX_DIM * size_of::<u16>(),
        "dsa_idx_pool_tree tmp_pooled",
    )?;
    let min_slots = if shape.ring_capacity > 0 {
        shape.ring_capacity
    } else {
        shape.p0 + tree.num_nodes()
    };
    check_min_bytes(
        ivg_cache,
        min_slots * DSA_IVG_ROW_DIM * size_of::<u16>(),
        "dsa_idx_pool_tree ivg_cache",
    )?;

    encoder.bind(0, ivg_cache);
    encoder.bind(1, intra_group_ape);
    encoder.bind(2, key_norm);
    encoder.bind(3, tmp_pooled);
    encoder.set_bytes(4, shape.to_params().as_bytes());
    encoder.set_bytes(5, tree.to_params().as_bytes());
    encoder.dispatch_threadgroups(DSA_IDX_POOL_TREE_KERNEL, tree.num_nodes(), 2, DSA_IDX_DIM)
}

/// Apply trailing interleaved RoPE (`64..127`) to `iq [T, num_heads, 128]` FP32 -> `iq_out` FP16.
pub fn encode_dsa_idx_q_rope(
    encoder: &Encoder<'_>,
    shape: DsaQRopeShape,
    iq_f32: &Buffer,
    iq_out_f16: &Buffer,
) -> Result<(), GpuError> {
    let elems = shape.tokens * shape.num_heads * DSA_IDX_DIM;
    check_min_bytes(iq_f32, elems * size_of::<f32>(), "dsa_idx_q_rope iq_f32")?;
    check_min_bytes(
        iq_out_f16,
        elems * size_of::<u16>(),
        "dsa_idx_q_rope iq_out_f16",
    )?;
    encoder.bind(0, iq_f32);
    encoder.bind(1, iq_out_f16);
    encoder.set_bytes(2, shape.to_params().as_bytes());
    encoder.dispatch_threadgroups(
        DSA_IDX_Q_ROPE_KERNEL,
        shape.tokens,
        shape.num_heads,
        DSA_IDX_DIM,
    )
}

/// Tree-8 variant of `dsa_idx_q_rope` rotating node `t` at `p0 + tree.depth[t]`.
pub fn encode_dsa_idx_q_rope_tree(
    encoder: &Encoder<'_>,
    shape: DsaQRopeShape,
    tree: MlaTreeSpec,
    iq_f32: &Buffer,
    iq_out_f16: &Buffer,
) -> Result<(), GpuError> {
    if shape.tokens != tree.num_nodes() {
        return Err(GpuError::Encode(format!(
            "dsa_idx_q_rope_tree shape.tokens ({}) != tree.num_nodes ({})",
            shape.tokens,
            tree.num_nodes()
        )));
    }
    let elems = shape.tokens * shape.num_heads * DSA_IDX_DIM;
    check_min_bytes(
        iq_f32,
        elems * size_of::<f32>(),
        "dsa_idx_q_rope_tree iq_f32",
    )?;
    check_min_bytes(
        iq_out_f16,
        elems * size_of::<u16>(),
        "dsa_idx_q_rope_tree iq_out_f16",
    )?;
    encoder.bind(0, iq_f32);
    encoder.bind(1, iq_out_f16);
    encoder.set_bytes(2, shape.to_params().as_bytes());
    encoder.set_bytes(3, tree.to_params().as_bytes());
    encoder.dispatch_threadgroups(
        DSA_IDX_Q_ROPE_TREE_KERNEL,
        shape.tokens,
        shape.num_heads,
        DSA_IDX_DIM,
    )
}

/// 3D `(t, h, w)` MRoPE variant of `dsa_idx_q_rope`.
pub fn encode_dsa_idx_q_mrope(
    encoder: &Encoder<'_>,
    shape: DsaQRopeShape,
    iq_f32: &Buffer,
    positions: &Buffer,
    selector: &Buffer,
    iq_out_f16: &Buffer,
) -> Result<(), GpuError> {
    let elems = shape.tokens * shape.num_heads * DSA_IDX_DIM;
    check_min_bytes(iq_f32, elems * size_of::<f32>(), "dsa_idx_q_mrope iq_f32")?;
    check_min_bytes(
        iq_out_f16,
        elems * size_of::<u16>(),
        "dsa_idx_q_mrope iq_out_f16",
    )?;
    check_min_bytes(
        positions,
        (shape.pos_row_offset + shape.tokens) * 3 * size_of::<i32>(),
        "dsa_idx_q_mrope positions",
    )?;
    check_min_bytes(selector, 32, "dsa_idx_q_mrope selector")?;
    encoder.bind(0, iq_f32);
    encoder.bind(1, positions);
    encoder.bind(2, selector);
    encoder.bind(3, iq_out_f16);
    encoder.set_bytes(4, shape.to_params().as_bytes());
    encoder.dispatch_threadgroups(
        DSA_IDX_Q_MROPE_KERNEL,
        shape.tokens,
        shape.num_heads,
        DSA_IDX_DIM,
    )
}

/// Score pooled 4-token groups via `sum_h relu(dot(iq[t,h], pooled[g])) * hw[t,h] / sqrt(128 * num_heads)`.
pub fn encode_dsa_idx_score(
    encoder: &Encoder<'_>,
    shape: DsaScoreShape,
    iq_f16: &Buffer,
    head_weights_f32: &Buffer,
    pooled_cache: &Buffer,
    scores_out: &Buffer,
) -> Result<(), GpuError> {
    if shape.total_groups == 0 {
        return Ok(());
    }
    check_min_bytes(
        iq_f16,
        shape.tokens * shape.num_heads * DSA_IDX_DIM * size_of::<u16>(),
        "dsa_idx_score iq_f16",
    )?;
    check_min_bytes(
        head_weights_f32,
        shape.tokens * shape.num_heads * size_of::<f32>(),
        "dsa_idx_score head_weights_f32",
    )?;
    let max_grp = (shape.p0 + shape.tokens - 1) / DSA_POOL_RATIO;
    if max_grp > 0 {
        check_min_bytes(
            pooled_cache,
            max_grp.min(shape.total_groups) * DSA_IDX_DIM * size_of::<u16>(),
            "dsa_idx_score pooled_cache",
        )?;
    }
    let score_elems = (shape.tokens - 1) * shape.score_stride + shape.total_groups;
    check_min_bytes(
        scores_out,
        score_elems * size_of::<f32>(),
        "dsa_idx_score scores_out",
    )?;

    encoder.bind(0, iq_f16);
    encoder.bind(1, head_weights_f32);
    encoder.bind(2, pooled_cache);
    encoder.bind(3, scores_out);
    encoder.set_bytes(4, shape.to_params().as_bytes());
    encoder.dispatch_threadgroups(
        DSA_IDX_SCORE_KERNEL,
        shape.total_groups.div_ceil(64),
        shape.tokens,
        128,
    )
}

/// Tree-8 variant of `dsa_idx_score` reading committed `pooled_cache` for `g < p0 / 4`
/// and per-node `tmp_pooled` for `g >= p0 / 4`.
#[allow(clippy::too_many_arguments)]
pub fn encode_dsa_idx_score_tree(
    encoder: &Encoder<'_>,
    shape: DsaScoreShape,
    tree: MlaTreeSpec,
    iq_f16: &Buffer,
    head_weights_f32: &Buffer,
    pooled_cache: &Buffer,
    tmp_pooled: &Buffer,
    scores_out: &Buffer,
) -> Result<(), GpuError> {
    if shape.tokens != tree.num_nodes() {
        return Err(GpuError::Encode(format!(
            "dsa_idx_score_tree shape.tokens ({}) != tree.num_nodes ({})",
            shape.tokens,
            tree.num_nodes()
        )));
    }
    if shape.total_groups == 0 {
        return Ok(());
    }
    check_min_bytes(
        iq_f16,
        shape.tokens * shape.num_heads * DSA_IDX_DIM * size_of::<u16>(),
        "dsa_idx_score_tree iq_f16",
    )?;
    check_min_bytes(
        head_weights_f32,
        shape.tokens * shape.num_heads * size_of::<f32>(),
        "dsa_idx_score_tree head_weights_f32",
    )?;
    let committed_groups = shape.p0 / DSA_POOL_RATIO;
    if committed_groups > 0 {
        check_min_bytes(
            pooled_cache,
            committed_groups.min(shape.total_groups) * DSA_IDX_DIM * size_of::<u16>(),
            "dsa_idx_score_tree pooled_cache",
        )?;
    }
    check_min_bytes(
        tmp_pooled,
        tree.num_nodes() * 2 * DSA_IDX_DIM * size_of::<u16>(),
        "dsa_idx_score_tree tmp_pooled",
    )?;
    let score_elems = (shape.tokens - 1) * shape.score_stride + shape.total_groups;
    check_min_bytes(
        scores_out,
        score_elems * size_of::<f32>(),
        "dsa_idx_score_tree scores_out",
    )?;

    encoder.bind(0, iq_f16);
    encoder.bind(1, head_weights_f32);
    encoder.bind(2, pooled_cache);
    encoder.bind(3, tmp_pooled);
    encoder.bind(4, scores_out);
    encoder.set_bytes(5, shape.to_params().as_bytes());
    encoder.set_bytes(6, tree.to_params().as_bytes());
    encoder.dispatch_threadgroups(
        DSA_IDX_SCORE_TREE_KERNEL,
        shape.total_groups.div_ceil(64),
        shape.tokens,
        128,
    )
}

/// Select top `top_pools` 4-token groups via 4-pass 8-bit radix top-k plus own-group causal tail,
/// writing strictly sorted ascending slot IDs to `key_indices [tokens, max_keys]` and counts to `key_counts [tokens]`.
pub fn encode_dsa_idx_select(
    encoder: &Encoder<'_>,
    shape: DsaSelectShape,
    scores: &Buffer,
    key_indices: &Buffer,
    key_counts: &Buffer,
) -> Result<(), GpuError> {
    let max_grp = (shape.p0 + shape.tokens - 1) / DSA_POOL_RATIO;
    if max_grp > shape.top_pools {
        if shape.score_stride < max_grp {
            return Err(GpuError::Encode(format!(
                "dsa_idx_select score_stride ({}) < max_grp ({max_grp})",
                shape.score_stride
            )));
        }
        let needed_scores = (shape.tokens - 1) * shape.score_stride + max_grp;
        check_min_bytes(
            scores,
            needed_scores * size_of::<f32>(),
            "dsa_idx_select scores",
        )?;
    }
    check_min_bytes(
        key_indices,
        shape.tokens * shape.max_keys * size_of::<i32>(),
        "dsa_idx_select key_indices",
    )?;
    check_min_bytes(
        key_counts,
        shape.tokens * size_of::<i32>(),
        "dsa_idx_select key_counts",
    )?;

    encoder.bind(0, scores);
    encoder.bind(1, key_indices);
    encoder.bind(2, key_counts);
    encoder.set_bytes(3, shape.to_params().as_bytes());
    encoder.dispatch_threadgroups(DSA_IDX_SELECT_KERNEL, shape.tokens, 1, 256)
}

/// Tree-8 variant of `dsa_idx_select` emitting logical positions `<= p0 + tree.depth[t]` in strictly ascending order.
pub fn encode_dsa_idx_select_tree(
    encoder: &Encoder<'_>,
    shape: DsaSelectShape,
    tree: MlaTreeSpec,
    scores: &Buffer,
    key_indices: &Buffer,
    key_counts: &Buffer,
) -> Result<(), GpuError> {
    if shape.tokens != tree.num_nodes() {
        return Err(GpuError::Encode(format!(
            "dsa_idx_select_tree shape.tokens ({}) != tree.num_nodes ({})",
            shape.tokens,
            tree.num_nodes()
        )));
    }
    let max_grp = (shape.p0 + tree.max_depth()) / DSA_POOL_RATIO;
    if max_grp > shape.top_pools {
        if shape.score_stride < max_grp {
            return Err(GpuError::Encode(format!(
                "dsa_idx_select_tree score_stride ({}) < max_grp ({max_grp})",
                shape.score_stride
            )));
        }
        let needed_scores = (shape.tokens - 1) * shape.score_stride + max_grp;
        check_min_bytes(
            scores,
            needed_scores * size_of::<f32>(),
            "dsa_idx_select_tree scores",
        )?;
    }
    check_min_bytes(
        key_indices,
        shape.tokens * shape.max_keys * size_of::<i32>(),
        "dsa_idx_select_tree key_indices",
    )?;
    check_min_bytes(
        key_counts,
        shape.tokens * size_of::<i32>(),
        "dsa_idx_select_tree key_counts",
    )?;

    encoder.bind(0, scores);
    encoder.bind(1, key_indices);
    encoder.bind(2, key_counts);
    encoder.set_bytes(3, shape.to_params().as_bytes());
    encoder.set_bytes(4, tree.to_params().as_bytes());
    encoder.dispatch_threadgroups(DSA_IDX_SELECT_TREE_KERNEL, shape.tokens, 1, 256)
}

/// Compact accepted Tree-8 branch rows across both MLA `kv_cache` (`[slots, kv_row_dim]`)
/// and DSA `ivg_cache` (`[slots, 256]`).
#[allow(clippy::too_many_arguments)]
pub fn encode_dsa_idx_compact_kv_ivg(
    encoder: &Encoder<'_>,
    kv_cache: &Buffer,
    ivg_cache: &Buffer,
    p0: usize,
    kv_ring_capacity: usize,
    ivg_ring_capacity: usize,
    kv_row_dim: usize,
    accepted_nodes: &[u8],
) -> Result<(), GpuError> {
    if accepted_nodes.is_empty() || accepted_nodes.len() > MAX_MLA_TREE_NODES {
        return Err(GpuError::Encode(format!(
            "dsa_idx_compact_kv_ivg requires 1..={MAX_MLA_TREE_NODES} accepted_nodes, got {}",
            accepted_nodes.len()
        )));
    }
    if kv_row_dim == 0 {
        return Err(GpuError::Encode(
            "dsa_idx_compact_kv_ivg requires non-zero kv_row_dim".to_owned(),
        ));
    }
    let max_node = accepted_nodes.iter().copied().max().unwrap_or(0) as usize;
    let span = max_node.max(accepted_nodes.len() - 1) + 1;
    let min_kv_slots = if kv_ring_capacity > 0 {
        kv_ring_capacity
    } else {
        p0 + span
    };
    let min_ivg_slots = if ivg_ring_capacity > 0 {
        ivg_ring_capacity
    } else {
        p0 + span
    };
    check_min_bytes(
        kv_cache,
        min_kv_slots * kv_row_dim * size_of::<u16>(),
        "dsa_idx_compact_kv_ivg kv_cache",
    )?;
    check_min_bytes(
        ivg_cache,
        min_ivg_slots * DSA_IVG_ROW_DIM * size_of::<u16>(),
        "dsa_idx_compact_kv_ivg ivg_cache",
    )?;

    let mut accepted_nodes_arr = [0u32; 8];
    for (k, &node) in accepted_nodes.iter().enumerate() {
        accepted_nodes_arr[k] = u32::from(node);
    }
    let params = DsaCompactKvIvgParams {
        p0: p0 as u32,
        kv_ring_capacity: kv_ring_capacity as u32,
        ivg_ring_capacity: ivg_ring_capacity as u32,
        kv_row_dim: kv_row_dim as u32,
        accepted_len: accepted_nodes.len() as u32,
        pad0: 0,
        pad1: 0,
        pad2: 0,
        accepted_nodes: accepted_nodes_arr,
    };
    encoder.bind(0, kv_cache);
    encoder.bind(1, ivg_cache);
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch_threadgroups(DSA_IDX_COMPACT_KV_IVG_KERNEL, 1, 1, 256)
}

// ============================================================================
// Two-Level Zero-CPU-Sync Direct GPU DSA Indexer (No Hadamard)
// ============================================================================

/// Indexer key (`ik`) cache storage precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DsaKeyDtype {
    F16,
    F32,
}

impl DsaKeyDtype {
    const fn elem_bytes(self) -> usize {
        match self {
            Self::F16 => size_of::<u16>(),
            Self::F32 => size_of::<f32>(),
        }
    }
}

/// Shape descriptor for Level-1 full-range direct indexer scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsaTwoLevelScoreShape {
    pub tokens: usize,
    pub num_heads: usize,
    pub key_dim: usize,
    pub p0: usize,
    pub compress_ratio: usize,
    pub n_comp: usize,
    pub ik_row_stride: usize,
    pub ik_col_offset: usize,
    pub score_stride: usize,
}

impl DsaTwoLevelScoreShape {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tokens: usize,
        num_heads: usize,
        key_dim: usize,
        p0: usize,
        compress_ratio: usize,
        n_comp: usize,
        ik_row_stride: usize,
        ik_col_offset: usize,
        score_stride: usize,
    ) -> Result<Self, GpuError> {
        let s = Self {
            tokens,
            num_heads,
            key_dim,
            p0,
            compress_ratio,
            n_comp,
            ik_row_stride,
            ik_col_offset,
            score_stride,
        };
        s.validate()?;
        Ok(s)
    }

    fn validate(&self) -> Result<(), GpuError> {
        if self.tokens == 0 || self.num_heads == 0 || self.key_dim == 0 || self.compress_ratio == 0
        {
            return Err(GpuError::Encode(
                "DsaTwoLevelScoreShape requires non-zero tokens, num_heads, key_dim, compress_ratio"
                    .to_owned(),
            ));
        }
        if self.ik_col_offset + self.key_dim > self.ik_row_stride {
            return Err(GpuError::Encode(format!(
                "DsaTwoLevelScoreShape ik_col_offset ({}) + key_dim ({}) > ik_row_stride ({})",
                self.ik_col_offset, self.key_dim, self.ik_row_stride
            )));
        }
        if self.score_stride < self.n_comp {
            return Err(GpuError::Encode(format!(
                "DsaTwoLevelScoreShape score_stride ({}) < n_comp ({})",
                self.score_stride, self.n_comp
            )));
        }
        Ok(())
    }
}

/// Shape descriptor for Level-1 block max-pooling + `cand_pin` + GPU top-K blocks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DsaTwoLevelBlockTopkShape {
    pub tokens: usize,
    pub p0: usize,
    pub compress_ratio: usize,
    pub n_comp: usize,
    pub score_stride: usize,
    pub block_size: usize,
    pub top_k_blocks: usize,
    pub block_score_stride: usize,
    pub cand_blocks_stride: usize,
    pub apply_cand_pin: bool,
    pub cand_pin_value: f32,
}

impl DsaTwoLevelBlockTopkShape {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tokens: usize,
        p0: usize,
        compress_ratio: usize,
        n_comp: usize,
        score_stride: usize,
        block_size: usize,
        top_k_blocks: usize,
        block_score_stride: usize,
        cand_blocks_stride: usize,
    ) -> Result<Self, GpuError> {
        let s = Self {
            tokens,
            p0,
            compress_ratio,
            n_comp,
            score_stride,
            block_size,
            top_k_blocks,
            block_score_stride,
            cand_blocks_stride,
            apply_cand_pin: true,
            cand_pin_value: DEFAULT_DSA_CAND_PIN,
        };
        s.validate()?;
        Ok(s)
    }

    fn validate(&self) -> Result<(), GpuError> {
        if self.tokens == 0
            || self.compress_ratio == 0
            || self.block_size == 0
            || self.top_k_blocks == 0
        {
            return Err(GpuError::Encode(
                "DsaTwoLevelBlockTopkShape requires non-zero tokens, compress_ratio, block_size, top_k_blocks"
                    .to_owned(),
            ));
        }
        let max_blocks = self.n_comp.div_ceil(self.block_size);
        if self.score_stride < self.n_comp
            || self.block_score_stride < max_blocks
            || self.cand_blocks_stride < self.top_k_blocks.min(max_blocks)
        {
            return Err(GpuError::Encode(
                "DsaTwoLevelBlockTopkShape strides are smaller than logical extents".to_owned(),
            ));
        }
        if !self.cand_pin_value.is_finite() {
            return Err(GpuError::Encode(
                "DsaTwoLevelBlockTopkShape cand_pin_value must be finite".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Shape descriptor for Level-1 fine token top-K selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsaTwoLevelFineTopkShape {
    pub tokens: usize,
    pub p0: usize,
    pub compress_ratio: usize,
    pub n_comp: usize,
    pub score_stride: usize,
    pub top_k: usize,
    pub sel_stride: usize,
}

impl DsaTwoLevelFineTopkShape {
    pub fn new(
        tokens: usize,
        p0: usize,
        compress_ratio: usize,
        n_comp: usize,
        score_stride: usize,
        top_k: usize,
        sel_stride: usize,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || compress_ratio == 0 || top_k == 0 {
            return Err(GpuError::Encode(
                "DsaTwoLevelFineTopkShape requires non-zero tokens, compress_ratio, top_k"
                    .to_owned(),
            ));
        }
        if score_stride < n_comp || sel_stride < top_k.min(n_comp) {
            return Err(GpuError::Encode(
                "DsaTwoLevelFineTopkShape strides are smaller than logical extents".to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            p0,
            compress_ratio,
            n_comp,
            score_stride,
            top_k,
            sel_stride,
        })
    }
}

/// Shape descriptor for Level-2 candidate-block-restricted indexer scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsaTwoLevelScoreCandShape {
    pub tokens: usize,
    pub num_heads: usize,
    pub key_dim: usize,
    pub p0: usize,
    pub compress_ratio: usize,
    pub n_comp: usize,
    pub ik_row_stride: usize,
    pub ik_col_offset: usize,
    pub block_size: usize,
    pub max_cand_blocks: usize,
    pub cand_blocks_stride: usize,
    pub cand_stride: usize,
}

impl DsaTwoLevelScoreCandShape {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tokens: usize,
        num_heads: usize,
        key_dim: usize,
        p0: usize,
        compress_ratio: usize,
        n_comp: usize,
        ik_row_stride: usize,
        ik_col_offset: usize,
        block_size: usize,
        max_cand_blocks: usize,
        cand_blocks_stride: usize,
        cand_stride: usize,
    ) -> Result<Self, GpuError> {
        let s = Self {
            tokens,
            num_heads,
            key_dim,
            p0,
            compress_ratio,
            n_comp,
            ik_row_stride,
            ik_col_offset,
            block_size,
            max_cand_blocks,
            cand_blocks_stride,
            cand_stride,
        };
        s.validate()?;
        Ok(s)
    }

    fn validate(&self) -> Result<(), GpuError> {
        if self.tokens == 0
            || self.num_heads == 0
            || self.key_dim == 0
            || self.compress_ratio == 0
            || self.block_size == 0
            || self.max_cand_blocks == 0
        {
            return Err(GpuError::Encode(
                "DsaTwoLevelScoreCandShape requires non-zero dims".to_owned(),
            ));
        }
        if self.ik_col_offset + self.key_dim > self.ik_row_stride {
            return Err(GpuError::Encode(
                "DsaTwoLevelScoreCandShape ik_col_offset + key_dim > ik_row_stride".to_owned(),
            ));
        }
        if self.cand_blocks_stride < self.max_cand_blocks
            || self.cand_stride < self.max_cand_blocks * self.block_size
        {
            return Err(GpuError::Encode(
                "DsaTwoLevelScoreCandShape candidate strides too small".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Shape descriptor for Level-2 candidate-restricted fine top-K selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsaTwoLevelSelectCandShape {
    pub tokens: usize,
    pub block_size: usize,
    pub cand_stride: usize,
    pub top_k: usize,
    pub sel_stride: usize,
}

impl DsaTwoLevelSelectCandShape {
    pub fn new(
        tokens: usize,
        block_size: usize,
        cand_stride: usize,
        top_k: usize,
        sel_stride: usize,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || block_size == 0 || cand_stride == 0 || top_k == 0 || sel_stride < top_k {
            return Err(GpuError::Encode(
                "DsaTwoLevelSelectCandShape invalid dims or sel_stride < top_k".to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            block_size,
            cand_stride,
            top_k,
            sel_stride,
        })
    }
}

metal_params! {
    /// Mirrors `struct DsaTwoLevelScoreParams` in `crates/metal/kernels/nn_dsa_indexer.metal`.
    struct DsaTwoLevelScoreParams {
        tokens: u32,
        num_heads: u32,
        key_dim: u32,
        p0: u32,
        compress_ratio: u32,
        n_comp: u32,
        ik_row_stride: u32,
        ik_col_offset: u32,
        score_stride: u32,
        flags: u32,
        pad0: u32,
        pad1: u32,
    }
}

metal_params! {
    /// Mirrors `struct DsaTwoLevelBlockTopkParams` in `crates/metal/kernels/nn_dsa_indexer.metal`.
    struct DsaTwoLevelBlockTopkParams {
        tokens: u32,
        p0: u32,
        compress_ratio: u32,
        n_comp: u32,
        score_stride: u32,
        block_size: u32,
        top_k_blocks: u32,
        block_score_stride: u32,
        cand_blocks_stride: u32,
        flags: u32,
        cand_pin_value: f32,
        pad0: u32,
    }
}

metal_params! {
    /// Mirrors `struct DsaTwoLevelFineTopkParams` in `crates/metal/kernels/nn_dsa_indexer.metal`.
    struct DsaTwoLevelFineTopkParams {
        tokens: u32,
        p0: u32,
        compress_ratio: u32,
        n_comp: u32,
        score_stride: u32,
        top_k: u32,
        sel_stride: u32,
        flags: u32,
    }
}

metal_params! {
    /// Mirrors `struct DsaTwoLevelScoreCandParams` in `crates/metal/kernels/nn_dsa_indexer.metal`.
    struct DsaTwoLevelScoreCandParams {
        tokens: u32,
        num_heads: u32,
        key_dim: u32,
        p0: u32,
        compress_ratio: u32,
        n_comp: u32,
        ik_row_stride: u32,
        ik_col_offset: u32,
        block_size: u32,
        max_cand_blocks: u32,
        cand_blocks_stride: u32,
        cand_stride: u32,
        flags: u32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

metal_params! {
    /// Mirrors `struct DsaTwoLevelSelectCandParams` in `crates/metal/kernels/nn_dsa_indexer.metal`.
    struct DsaTwoLevelSelectCandParams {
        tokens: u32,
        block_size: u32,
        cand_stride: u32,
        top_k: u32,
        sel_stride: u32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

const _: () = {
    assert!(size_of::<DsaTwoLevelScoreParams>() == 48);
    assert!(size_of::<DsaTwoLevelBlockTopkParams>() == 48);
    assert!(size_of::<DsaTwoLevelFineTopkParams>() == 32);
    assert!(size_of::<DsaTwoLevelScoreCandParams>() == 64);
    assert!(size_of::<DsaTwoLevelSelectCandParams>() == 32);
};

/// Level-1 full-range direct indexer scoring (no Hadamard):
/// `score[t, j] = sum_h iw[t, h] * max(0, dot(iq[t, h], ik[j]))` for `j < n_visible[t]`, else `-inf`.
#[allow(clippy::too_many_arguments)]
pub fn encode_dsa_twolevel_score(
    encoder: &Encoder<'_>,
    shape: DsaTwoLevelScoreShape,
    key_dtype: DsaKeyDtype,
    iq_f32: &Buffer,
    iw_f32: &Buffer,
    ik_cache: &Buffer,
    positions: Option<&Buffer>,
    scores_out: &Buffer,
) -> Result<(), GpuError> {
    shape.validate()?;
    if shape.n_comp == 0 {
        return Ok(());
    }
    check_min_bytes(
        iq_f32,
        shape.tokens * shape.num_heads * shape.key_dim * size_of::<f32>(),
        "dsa_twolevel_score iq_f32",
    )?;
    check_min_bytes(
        iw_f32,
        shape.tokens * shape.num_heads * size_of::<f32>(),
        "dsa_twolevel_score iw_f32",
    )?;
    check_min_bytes(
        ik_cache,
        shape.n_comp * shape.ik_row_stride * key_dtype.elem_bytes(),
        "dsa_twolevel_score ik_cache",
    )?;
    if let Some(pos) = positions {
        check_min_bytes(
            pos,
            shape.tokens * size_of::<i32>(),
            "dsa_twolevel_score positions",
        )?;
    }
    let score_elems = (shape.tokens - 1) * shape.score_stride + shape.n_comp;
    check_min_bytes(
        scores_out,
        score_elems * size_of::<f32>(),
        "dsa_twolevel_score scores_out",
    )?;

    let pos_buf = positions.unwrap_or(iw_f32);
    let params = DsaTwoLevelScoreParams {
        tokens: shape.tokens as u32,
        num_heads: shape.num_heads as u32,
        key_dim: shape.key_dim as u32,
        p0: shape.p0 as u32,
        compress_ratio: shape.compress_ratio as u32,
        n_comp: shape.n_comp as u32,
        ik_row_stride: shape.ik_row_stride as u32,
        ik_col_offset: shape.ik_col_offset as u32,
        score_stride: shape.score_stride as u32,
        flags: u32::from(positions.is_some()),
        pad0: 0,
        pad1: 0,
    };
    encoder.bind(0, iq_f32);
    encoder.bind(1, iw_f32);
    encoder.bind(2, ik_cache);
    encoder.bind(3, pos_buf);
    encoder.bind(4, scores_out);
    encoder.set_bytes(5, params.as_bytes());
    let kernel = match key_dtype {
        DsaKeyDtype::F16 => DSA_TWOLEVEL_SCORE_F16K_KERNEL,
        DsaKeyDtype::F32 => DSA_TWOLEVEL_SCORE_F32K_KERNEL,
    };
    encoder.dispatch_threadgroups(kernel, shape.n_comp.div_ceil(4), shape.tokens, 128)
}

/// Level-1 block max-pooling + `cand_pin = +1e30f` on newest partial block + GPU radix top-K blocks.
#[allow(clippy::too_many_arguments)]
pub fn encode_dsa_twolevel_block_topk(
    encoder: &Encoder<'_>,
    shape: DsaTwoLevelBlockTopkShape,
    scores_f32: &Buffer,
    positions: Option<&Buffer>,
    block_scores_scratch: &Buffer,
    cand_blocks_out: &Buffer,
    cand_counts_out: &Buffer,
) -> Result<(), GpuError> {
    shape.validate()?;
    let max_blocks = shape.n_comp.div_ceil(shape.block_size);
    if shape.n_comp > 0 {
        check_min_bytes(
            scores_f32,
            ((shape.tokens - 1) * shape.score_stride + shape.n_comp) * size_of::<f32>(),
            "dsa_twolevel_block_topk scores_f32",
        )?;
        check_min_bytes(
            block_scores_scratch,
            ((shape.tokens - 1) * shape.block_score_stride + max_blocks) * size_of::<f32>(),
            "dsa_twolevel_block_topk block_scores_scratch",
        )?;
    }
    if let Some(pos) = positions {
        check_min_bytes(
            pos,
            shape.tokens * size_of::<i32>(),
            "dsa_twolevel_block_topk positions",
        )?;
    }
    check_min_bytes(
        cand_blocks_out,
        shape.tokens * shape.cand_blocks_stride * size_of::<i32>(),
        "dsa_twolevel_block_topk cand_blocks_out",
    )?;
    check_min_bytes(
        cand_counts_out,
        shape.tokens * size_of::<i32>(),
        "dsa_twolevel_block_topk cand_counts_out",
    )?;

    let pos_buf = positions.unwrap_or(scores_f32);
    let flags = u32::from(positions.is_some()) | (u32::from(shape.apply_cand_pin) << 1);
    let params = DsaTwoLevelBlockTopkParams {
        tokens: shape.tokens as u32,
        p0: shape.p0 as u32,
        compress_ratio: shape.compress_ratio as u32,
        n_comp: shape.n_comp as u32,
        score_stride: shape.score_stride as u32,
        block_size: shape.block_size as u32,
        top_k_blocks: shape.top_k_blocks as u32,
        block_score_stride: shape.block_score_stride as u32,
        cand_blocks_stride: shape.cand_blocks_stride as u32,
        flags,
        cand_pin_value: shape.cand_pin_value,
        pad0: 0,
    };
    encoder.bind(0, scores_f32);
    encoder.bind(1, pos_buf);
    encoder.bind(2, block_scores_scratch);
    encoder.bind(3, cand_blocks_out);
    encoder.bind(4, cand_counts_out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(DSA_TWOLEVEL_BLOCK_TOPK_KERNEL, shape.tokens, 1, 256)
}

/// Level-1 fine token GPU radix top-K over visible compressed indices (`0..n_visible[t]`).
pub fn encode_dsa_twolevel_fine_topk(
    encoder: &Encoder<'_>,
    shape: DsaTwoLevelFineTopkShape,
    scores_f32: &Buffer,
    positions: Option<&Buffer>,
    sel_indices_out: &Buffer,
    sel_counts_out: &Buffer,
) -> Result<(), GpuError> {
    if shape.n_comp > 0 {
        check_min_bytes(
            scores_f32,
            ((shape.tokens - 1) * shape.score_stride + shape.n_comp) * size_of::<f32>(),
            "dsa_twolevel_fine_topk scores_f32",
        )?;
    }
    if let Some(pos) = positions {
        check_min_bytes(
            pos,
            shape.tokens * size_of::<i32>(),
            "dsa_twolevel_fine_topk positions",
        )?;
    }
    check_min_bytes(
        sel_indices_out,
        shape.tokens * shape.sel_stride * size_of::<i32>(),
        "dsa_twolevel_fine_topk sel_indices_out",
    )?;
    check_min_bytes(
        sel_counts_out,
        shape.tokens * size_of::<i32>(),
        "dsa_twolevel_fine_topk sel_counts_out",
    )?;

    let pos_buf = positions.unwrap_or(scores_f32);
    let params = DsaTwoLevelFineTopkParams {
        tokens: shape.tokens as u32,
        p0: shape.p0 as u32,
        compress_ratio: shape.compress_ratio as u32,
        n_comp: shape.n_comp as u32,
        score_stride: shape.score_stride as u32,
        top_k: shape.top_k as u32,
        sel_stride: shape.sel_stride as u32,
        flags: u32::from(positions.is_some()),
    };
    encoder.bind(0, scores_f32);
    encoder.bind(1, pos_buf);
    encoder.bind(2, sel_indices_out);
    encoder.bind(3, sel_counts_out);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(DSA_TWOLEVEL_FINE_TOPK_KERNEL, shape.tokens, 1, 256)
}

/// Level-2 candidate-block-restricted direct indexer scoring (`<= max_cand_blocks * block_size` tokens).
#[allow(clippy::too_many_arguments)]
pub fn encode_dsa_twolevel_score_candidates(
    encoder: &Encoder<'_>,
    shape: DsaTwoLevelScoreCandShape,
    key_dtype: DsaKeyDtype,
    iq_f32: &Buffer,
    iw_f32: &Buffer,
    ik_cache: &Buffer,
    cand_blocks: &Buffer,
    cand_counts: &Buffer,
    positions: Option<&Buffer>,
    cand_scores_out: &Buffer,
    cand_tok_ids_out: &Buffer,
) -> Result<(), GpuError> {
    shape.validate()?;
    check_min_bytes(
        iq_f32,
        shape.tokens * shape.num_heads * shape.key_dim * size_of::<f32>(),
        "dsa_twolevel_score_candidates iq_f32",
    )?;
    check_min_bytes(
        iw_f32,
        shape.tokens * shape.num_heads * size_of::<f32>(),
        "dsa_twolevel_score_candidates iw_f32",
    )?;
    if shape.n_comp > 0 {
        check_min_bytes(
            ik_cache,
            shape.n_comp * shape.ik_row_stride * key_dtype.elem_bytes(),
            "dsa_twolevel_score_candidates ik_cache",
        )?;
    }
    check_min_bytes(
        cand_blocks,
        shape.tokens * shape.cand_blocks_stride * size_of::<i32>(),
        "dsa_twolevel_score_candidates cand_blocks",
    )?;
    check_min_bytes(
        cand_counts,
        shape.tokens * size_of::<i32>(),
        "dsa_twolevel_score_candidates cand_counts",
    )?;
    if let Some(pos) = positions {
        check_min_bytes(
            pos,
            shape.tokens * size_of::<i32>(),
            "dsa_twolevel_score_candidates positions",
        )?;
    }
    let max_cand_tokens = shape.max_cand_blocks * shape.block_size;
    let cand_elems = (shape.tokens - 1) * shape.cand_stride + max_cand_tokens;
    check_min_bytes(
        cand_scores_out,
        cand_elems * size_of::<f32>(),
        "dsa_twolevel_score_candidates cand_scores_out",
    )?;
    check_min_bytes(
        cand_tok_ids_out,
        cand_elems * size_of::<i32>(),
        "dsa_twolevel_score_candidates cand_tok_ids_out",
    )?;

    let pos_buf = positions.unwrap_or(iw_f32);
    let params = DsaTwoLevelScoreCandParams {
        tokens: shape.tokens as u32,
        num_heads: shape.num_heads as u32,
        key_dim: shape.key_dim as u32,
        p0: shape.p0 as u32,
        compress_ratio: shape.compress_ratio as u32,
        n_comp: shape.n_comp as u32,
        ik_row_stride: shape.ik_row_stride as u32,
        ik_col_offset: shape.ik_col_offset as u32,
        block_size: shape.block_size as u32,
        max_cand_blocks: shape.max_cand_blocks as u32,
        cand_blocks_stride: shape.cand_blocks_stride as u32,
        cand_stride: shape.cand_stride as u32,
        flags: u32::from(positions.is_some()),
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    encoder.bind(0, iq_f32);
    encoder.bind(1, iw_f32);
    encoder.bind(2, ik_cache);
    encoder.bind(3, cand_blocks);
    encoder.bind(4, cand_counts);
    encoder.bind(5, pos_buf);
    encoder.bind(6, cand_scores_out);
    encoder.bind(7, cand_tok_ids_out);
    encoder.set_bytes(8, params.as_bytes());
    let kernel = match key_dtype {
        DsaKeyDtype::F16 => DSA_TWOLEVEL_SCORE_CANDIDATES_F16K_KERNEL,
        DsaKeyDtype::F32 => DSA_TWOLEVEL_SCORE_CANDIDATES_F32K_KERNEL,
    };
    encoder.dispatch_threadgroups(kernel, max_cand_tokens.div_ceil(4), shape.tokens, 128)
}

/// Level-2 candidate-restricted GPU radix top-K fine selection emitting strictly ascending token IDs.
pub fn encode_dsa_twolevel_select_candidates(
    encoder: &Encoder<'_>,
    shape: DsaTwoLevelSelectCandShape,
    cand_scores: &Buffer,
    cand_tok_ids: &Buffer,
    cand_counts: &Buffer,
    sel_indices_out: &Buffer,
    sel_counts_out: &Buffer,
) -> Result<(), GpuError> {
    check_min_bytes(
        cand_scores,
        shape.tokens * shape.cand_stride * size_of::<f32>(),
        "dsa_twolevel_select_candidates cand_scores",
    )?;
    check_min_bytes(
        cand_tok_ids,
        shape.tokens * shape.cand_stride * size_of::<i32>(),
        "dsa_twolevel_select_candidates cand_tok_ids",
    )?;
    check_min_bytes(
        cand_counts,
        shape.tokens * size_of::<i32>(),
        "dsa_twolevel_select_candidates cand_counts",
    )?;
    check_min_bytes(
        sel_indices_out,
        shape.tokens * shape.sel_stride * size_of::<i32>(),
        "dsa_twolevel_select_candidates sel_indices_out",
    )?;
    check_min_bytes(
        sel_counts_out,
        shape.tokens * size_of::<i32>(),
        "dsa_twolevel_select_candidates sel_counts_out",
    )?;

    let params = DsaTwoLevelSelectCandParams {
        tokens: shape.tokens as u32,
        block_size: shape.block_size as u32,
        cand_stride: shape.cand_stride as u32,
        top_k: shape.top_k as u32,
        sel_stride: shape.sel_stride as u32,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    encoder.bind(0, cand_scores);
    encoder.bind(1, cand_tok_ids);
    encoder.bind(2, cand_counts);
    encoder.bind(3, sel_indices_out);
    encoder.bind(4, sel_counts_out);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(DSA_TWOLEVEL_SELECT_CANDIDATES_KERNEL, shape.tokens, 1, 256)
}

// ============================================================================
// Token-Level Unpooled (`block_size = 1`) NoPE DSA Indexer & Paged MQA
// ============================================================================

metal_params! {
    /// Mirrors `struct DsaTokLayerNormParams` in `crates/metal/kernels/nn_dsa_indexer.metal`.
    struct DsaTokLayerNormParams {
        tokens: u32,
        width: u32,
        eps: f32,
        pad0: u32,
    }
}

metal_params! {
    /// Mirrors `struct DsaTokKStoreParams` in `crates/metal/kernels/nn_dsa_indexer.metal`.
    struct DsaTokKStoreParams {
        tokens: u32,
        p0: u32,
        ring_capacity: u32,
        eps: f32,
    }
}

metal_params! {
    /// Mirrors `struct DsaTokScoreParams` in `crates/metal/kernels/nn_dsa_indexer.metal`.
    struct DsaTokScoreParams {
        batch_rows: u32,
        token_offset: u32,
        num_heads: u32,
        head_dim: u32,
        p0: u32,
        ring_capacity: u32,
        score_stride: u32,
        topk: u32,
    }
}

metal_params! {
    /// Mirrors `struct DsaTokSelectParams` in `crates/metal/kernels/nn_dsa_indexer.metal`.
    struct DsaTokSelectParams {
        batch_rows: u32,
        token_offset: u32,
        p0: u32,
        topk: u32,
        score_stride: u32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

metal_params! {
    /// Mirrors `struct DsaMqaPagedParams` in `crates/metal/kernels/nn_attn_paged.metal`.
    struct DsaMqaPagedParams {
        slot_bytes: u64,
        k_offset: u32,
        v_offset: u32,
        k_scale_offset: u32,
        v_scale_offset: u32,
        page_size: u32,
        qheads: u32,
        tokens: u32,
        q_stride: u32,
        out_stride: u32,
        p0: u32,
        topk: u32,
        use_indices: u32,
        scale: f32,
        pad0: u32,
    }
}

/// Encode token-level indexer LayerNorm `(x - mean) * rsqrt(var + eps) * w + b`.
#[allow(clippy::too_many_arguments)]
pub fn encode_dsa_tok_layernorm(
    encoder: &Encoder<'_>,
    x: &Buffer,
    weight: &Buffer,
    bias: &Buffer,
    out: &Buffer,
    tokens: usize,
    width: usize,
    eps: f32,
) -> Result<(), GpuError> {
    if tokens == 0 || width == 0 || !eps.is_finite() || eps <= 0.0 {
        return Err(GpuError::Encode(
            "dsa_tok_layernorm requires non-zero tokens/width and positive finite eps".into(),
        ));
    }
    let f32b = size_of::<f32>();
    check_buf_bytes(x, tokens * width * f32b, "dsa_tok_layernorm x")?;
    check_buf_bytes(weight, width * f32b, "dsa_tok_layernorm weight")?;
    check_buf_bytes(bias, width * f32b, "dsa_tok_layernorm bias")?;
    check_buf_bytes(out, tokens * width * f32b, "dsa_tok_layernorm out")?;
    let params = DsaTokLayerNormParams {
        tokens: tokens as u32,
        width: width as u32,
        eps,
        pad0: 0,
    };
    encoder.bind(0, x);
    encoder.bind(1, weight);
    encoder.bind(2, bias);
    encoder.bind(3, out);
    encoder.set_bytes(4, params.as_bytes());
    encoder.dispatch_threadgroups(DSA_TOK_LAYERNORM_F32_KERNEL, tokens, 1, 256)
}

/// Encode fused token-level K LayerNorm (`head_dim = 128`, NoPE) + store to `half` key cache.
#[allow(clippy::too_many_arguments)]
pub fn encode_dsa_tok_k_norm_store(
    encoder: &Encoder<'_>,
    k_in: &Buffer,
    weight: &Buffer,
    bias: &Buffer,
    k_cache: &Buffer,
    tokens: usize,
    p0: usize,
    ring_capacity: usize,
    eps: f32,
) -> Result<(), GpuError> {
    encode_dsa_tok_k_norm_store_predicated(
        encoder,
        k_in,
        weight,
        bias,
        k_cache,
        tokens,
        p0,
        ring_capacity,
        eps,
        None,
    )
}

/// Encode abort-predicated fused token-level K LayerNorm (`head_dim = 128`, NoPE) + store to
/// `half` key cache (`abort_flag != 0` skips all writes).
#[allow(clippy::too_many_arguments)]
pub fn encode_dsa_tok_k_norm_store_predicated(
    encoder: &Encoder<'_>,
    k_in: &Buffer,
    weight: &Buffer,
    bias: &Buffer,
    k_cache: &Buffer,
    tokens: usize,
    p0: usize,
    ring_capacity: usize,
    eps: f32,
    abort_flag: Option<&Buffer>,
) -> Result<(), GpuError> {
    if tokens == 0 || !eps.is_finite() || eps <= 0.0 {
        return Err(GpuError::Encode(
            "dsa_tok_k_norm_store requires non-zero tokens and positive finite eps".into(),
        ));
    }
    let f32b = size_of::<f32>();
    check_buf_bytes(k_in, tokens * DSA_IDX_DIM * f32b, "dsa_tok_k_store k_in")?;
    check_buf_bytes(weight, DSA_IDX_DIM * f32b, "dsa_tok_k_store weight")?;
    check_buf_bytes(bias, DSA_IDX_DIM * f32b, "dsa_tok_k_store bias")?;
    let min_slots = if ring_capacity > 0 {
        ring_capacity
    } else {
        p0 + tokens
    };
    check_buf_bytes(
        k_cache,
        min_slots * DSA_IDX_DIM * size_of::<u16>(),
        "dsa_tok_k_store k_cache",
    )?;
    let abort_buf = if let Some(af) = abort_flag {
        check_buf_bytes(af, size_of::<u32>(), "dsa_tok_k_store abort_flag")?;
        af
    } else {
        encoder.device().zero_u32_buffer()
    };
    let params = DsaTokKStoreParams {
        tokens: tokens as u32,
        p0: p0 as u32,
        ring_capacity: ring_capacity as u32,
        eps,
    };
    check_buf_align16(k_in, "dsa_tok_k_store k_in")?;
    check_buf_align16(weight, "dsa_tok_k_store weight")?;
    check_buf_align16(bias, "dsa_tok_k_store bias")?;
    check_buf_align16(k_cache, "dsa_tok_k_store k_cache")?;
    encoder.bind(0, k_in);
    encoder.bind(1, weight);
    encoder.bind(2, bias);
    encoder.bind(3, k_cache);
    encoder.set_bytes(4, params.as_bytes());
    encoder.bind(5, abort_buf);
    encoder.dispatch_threadgroups(DSA_TOK_K_NORM_STORE_F16_KERNEL, tokens, 1, 32)
}

/// Shape descriptor for micro-batched token-level (`block_size = 1`) NoPE DSA scoring & top-k selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DsaTokNopeShape {
    pub tokens: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub p0: usize,
    pub ring_capacity: usize,
    pub topk: usize,
    pub micro_batch_rows: usize,
}

impl DsaTokNopeShape {
    pub fn new(
        tokens: usize,
        num_heads: usize,
        p0: usize,
        ring_capacity: usize,
        topk: usize,
        micro_batch_rows: usize,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || num_heads == 0 || topk == 0 {
            return Err(GpuError::Encode(
                "DsaTokNopeShape requires non-zero tokens, num_heads, and topk".into(),
            ));
        }
        let clamped_batch =
            micro_batch_rows.clamp(MIN_DSA_TOK_MICRO_BATCH, MAX_DSA_TOK_MICRO_BATCH);
        Ok(Self {
            tokens,
            num_heads,
            head_dim: DSA_IDX_DIM,
            p0,
            ring_capacity,
            topk,
            micro_batch_rows: clamped_batch,
        })
    }

    /// Rounded score stride (`4`-aligned) covering `p0 + tokens`.
    pub const fn score_stride(self) -> usize {
        (self.p0 + self.tokens).div_ceil(4) * 4
    }

    /// Bounded score scratch bytes (`min(tokens, micro_batch_rows) * score_stride * 4`).
    pub fn scratch_bytes(self) -> usize {
        self.tokens.min(self.micro_batch_rows) * self.score_stride() * size_of::<f32>()
    }
}

/// Encode micro-batched (`16..=64` query rows per wave) token-level NoPE DSA scoring
/// and exact 4-pass radix top-`k` selection, reusing `score_scratch` across waves so
/// 1M-context scoring never allocates multi-GiB scratch.
#[allow(clippy::too_many_arguments)]
pub fn encode_dsa_tok_nope_score_and_select(
    encoder: &Encoder<'_>,
    shape: DsaTokNopeShape,
    q_all: &Buffer,
    w_all: &Buffer,
    k_cache: &Buffer,
    score_scratch: &Buffer,
    key_indices: &Buffer,
    key_counts: &Buffer,
) -> Result<(), GpuError> {
    if shape.head_dim != DSA_IDX_DIM {
        return Err(GpuError::Encode(format!(
            "dsa_tok_nope requires head_dim == {DSA_IDX_DIM}, got {}",
            shape.head_dim
        )));
    }
    let f32b = size_of::<f32>();
    let score_stride = shape.score_stride();
    let max_batch = shape.tokens.min(shape.micro_batch_rows);
    check_buf_align16(q_all, "dsa_tok_nope q_all")?;
    check_buf_align16(k_cache, "dsa_tok_nope k_cache")?;
    check_buf_bytes(
        q_all,
        shape.tokens * shape.num_heads * shape.head_dim * f32b,
        "dsa_tok_nope q_all",
    )?;
    check_buf_bytes(
        w_all,
        shape.tokens * shape.num_heads * f32b,
        "dsa_tok_nope w_all",
    )?;
    let min_k_slots = if shape.ring_capacity > 0 {
        shape.ring_capacity
    } else {
        shape.p0 + shape.tokens
    };
    check_buf_bytes(
        k_cache,
        min_k_slots * shape.head_dim * size_of::<u16>(),
        "dsa_tok_nope k_cache",
    )?;
    check_buf_bytes(
        score_scratch,
        max_batch * score_stride * f32b,
        "dsa_tok_nope score_scratch",
    )?;
    check_buf_bytes(
        key_indices,
        shape.tokens * shape.topk * size_of::<i32>(),
        "dsa_tok_nope key_indices",
    )?;
    check_buf_bytes(
        key_counts,
        shape.tokens * size_of::<u32>(),
        "dsa_tok_nope key_counts",
    )?;

    let mut offset = 0usize;
    while offset < shape.tokens {
        let batch_rows = (shape.tokens - offset).min(shape.micro_batch_rows);
        let score_params = DsaTokScoreParams {
            batch_rows: batch_rows as u32,
            token_offset: offset as u32,
            num_heads: shape.num_heads as u32,
            head_dim: shape.head_dim as u32,
            p0: shape.p0 as u32,
            ring_capacity: shape.ring_capacity as u32,
            score_stride: score_stride as u32,
            topk: shape.topk as u32,
        };
        encoder.bind(0, q_all);
        encoder.bind(1, w_all);
        encoder.bind(2, k_cache);
        encoder.bind(3, score_scratch);
        encoder.set_bytes(4, score_params.as_bytes());
        let groups_x = score_stride.div_ceil(4);
        encoder.dispatch_threadgroups(DSA_TOK_NOPE_SCORE_F32_KERNEL, groups_x, batch_rows, 128)?;
        encoder.memory_barrier_buffers();

        let sel_params = DsaTokSelectParams {
            batch_rows: batch_rows as u32,
            token_offset: offset as u32,
            p0: shape.p0 as u32,
            topk: shape.topk as u32,
            score_stride: score_stride as u32,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        encoder.bind(0, score_scratch);
        encoder.bind(1, key_indices);
        encoder.bind(2, key_counts);
        encoder.set_bytes(3, sel_params.as_bytes());
        encoder.dispatch_threadgroups(DSA_TOK_SELECT_TOPK_I32_KERNEL, batch_rows, 1, 256)?;
        offset += batch_rows;
        if offset < shape.tokens {
            encoder.memory_barrier_buffers();
        }
    }
    Ok(())
}

// ============================================================================
// Tier-1 General Apple10+ Metal 4 Paged GQA/MQA Sparse+Dense Attention
// ============================================================================

/// Per-row descriptor for multi-lane ragged paged GQA/MQA attention
/// (`nn_paged_gqa_sparse_tensor.metal`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedGqaSparseRowDesc {
    /// Causal sequence length (`pos + 1`) for this query token row.
    pub seq_len: u32,
    /// Element (`u32`) offset into `page_table` for this row's sequence lane.
    pub page_table_offset: u32,
    /// Row index into `topk_indices` (`(topk_row * index_kv_heads + idx_kv_head) * topk`).
    pub topk_row: u32,
    pub pad0: u32,
}

const _: () = assert!(size_of::<PagedGqaSparseRowDesc>() == 4 * size_of::<u32>());

impl PagedGqaSparseRowDesc {
    /// Serialize this descriptor to exact little-endian Metal buffer bytes.
    pub const fn to_bytes(self) -> [u8; 16] {
        let a = self.seq_len.to_le_bytes();
        let b = self.page_table_offset.to_le_bytes();
        let c = self.topk_row.to_le_bytes();
        let d = self.pad0.to_le_bytes();
        [
            a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3], c[0], c[1], c[2], c[3], d[0], d[1],
            d[2], d[3],
        ]
    }
}

metal_params! {
    /// Mirrors `struct PagedGqaSparseTensorParams` in
    /// `crates/metal/kernels/nn_paged_gqa_sparse_tensor.metal`.
    struct PagedGqaSparseTensorParams {
        slot_bytes: u64,
        k_offset: u32,
        v_offset: u32,
        k_scale_offset: u32,
        v_scale_offset: u32,
        q_heads: u32,
        kv_heads: u32,
        group_size: u32,
        groups_per_kv: u32,
        q_stride: u32,
        out_stride: u32,
        page_size: u32,
        p0: u32,
        scale: f32,
        topk: u32,
        tokens: u32,
        use_indices: u32,
        use_key_counts: u32,
        index_kv_stride: u32,
        num_splits: u32,
        split_keys: u32,
        use_row_descs: u32,
        pad0: u32,
    }
}

const _: () = assert!(size_of::<PagedGqaSparseTensorParams>() == 24 * size_of::<u32>());

metal_params! {
    /// Mirrors `struct PagedGqaSparseCombineParams` in
    /// `crates/metal/kernels/nn_paged_gqa_sparse_tensor.metal`.
    struct PagedGqaSparseCombineParams {
        q_heads: u32,
        tokens: u32,
        num_splits: u32,
        out_stride: u32,
    }
}

const _: () = assert!(size_of::<PagedGqaSparseCombineParams>() == 4 * size_of::<u32>());

/// Maximum Split-KV partitions emitted by [`paged_gqa_sparse_split_plan`].
///
/// The combine kernel (`attn_paged_gqa_sparse_split_combine_*`) supports up to
/// `64` splits (`sh_w[64]`), while the host planner caps at `32` to keep
/// partial scratch and combine overhead bounded.
pub const MAX_PAGED_GQA_SPARSE_SPLITS: usize = 32;

/// Compute geometry-derived `(num_splits, split_keys)` targeting `120` TGs/wave
/// (`40` Apple10 cores × `3` TGs/core at `<= 10.00 KiB` TG SRAM).
///
/// `split_keys` is always a positive multiple of `64` (divisible by both
/// `BK = 32` at `HD = 128` and `BK = 16` at `HD = 256`).
pub fn paged_gqa_sparse_split_plan(
    tokens: usize,
    kv_heads: usize,
    group_size: usize,
    attend_cap: usize,
) -> (usize, usize) {
    const WAVE_TGS: usize = 120;
    const SPLIT_BASE_TG_CUTOFF: usize = 64;
    const SPLIT_KEY_ALIGN: usize = 64;

    let groups_per_kv = group_size.max(1).div_ceil(16);
    let base_tgs = tokens
        .saturating_mul(kv_heads)
        .saturating_mul(groups_per_kv);
    if base_tgs > 0 && base_tgs < SPLIT_BASE_TG_CUTOFF && attend_cap > SPLIT_KEY_ALIGN {
        let max_useful = attend_cap.div_ceil(SPLIT_KEY_ALIGN);
        let want_splits = WAVE_TGS
            .div_ceil(base_tgs)
            .min(MAX_PAGED_GQA_SPARSE_SPLITS)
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

/// Required `(partial_out_bytes, partial_stats_bytes)` for Split-KV execution (`num_splits > 1`).
pub fn paged_gqa_sparse_split_scratch_bytes(
    tokens: usize,
    q_heads: usize,
    head_dim: usize,
    num_splits: usize,
) -> Result<(usize, usize), GpuError> {
    let slots = tokens
        .checked_mul(num_splits)
        .and_then(|v| v.checked_mul(q_heads))
        .ok_or_else(|| GpuError::Encode("paged_gqa_sparse split scratch slots overflow".into()))?;
    let partial_out_bytes = slots
        .checked_mul(head_dim)
        .and_then(|v| v.checked_mul(size_of::<f32>()))
        .ok_or_else(|| GpuError::Encode("paged_gqa_sparse partial_out bytes overflow".into()))?;
    let partial_stats_bytes = slots
        .checked_mul(size_of::<[f32; 2]>())
        .ok_or_else(|| GpuError::Encode("paged_gqa_sparse partial_stats bytes overflow".into()))?;
    Ok((partial_out_bytes, partial_stats_bytes))
}

/// Launch descriptor for Tier-1 Apple10+ Metal 4 paged GQA/MQA sparse+dense causal attention
/// (`attn_paged_gqa_sparse_tensor_hd{128,256}_{bf16,int8}`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PagedGqaSparseTensorLaunch {
    /// Full-attention layer ordinal inside [`crate::kv_pool::KvPoolLayout`].
    pub layer: usize,
    /// Total query heads (`H_q`, divisible by `kv_heads`).
    pub q_heads: usize,
    /// Total KV heads (`H_kv >= 1`).
    pub kv_heads: usize,
    /// Head dimension (`128` or `256`).
    pub head_dim: usize,
    /// Query token row count (`M >= 1`).
    pub tokens: usize,
    /// Element stride (`f32`) between consecutive query rows (`>= q_heads * head_dim`, multiple of `4`).
    pub q_stride: usize,
    /// Element stride (`f32`) between consecutive output rows (`>= q_heads * head_dim`, multiple of `4`).
    pub out_stride: usize,
    /// Starting causal position of token `0` when `row_descs` is `None`.
    pub p0: usize,
    /// Maximum causal sequence length (`pos + 1`) across the launched rows.
    pub max_seq_len: usize,
    /// Sparse top-K width (`topk_indices` inner stride when `use_indices` is `true`).
    pub topk: usize,
    /// Whether sparse `topk_indices` gather is enabled for rows with `seq_len > topk`.
    pub use_indices: bool,
    /// Whether `key_counts` caps attended sparse entries per row (`min(topk, key_counts[row])`).
    pub use_key_counts: bool,
    /// Number of KV heads indexed in `topk_indices` (`1` = shared across KV heads, `kv_heads` = per-KV-head).
    pub index_kv_heads: usize,
    /// Softmax scaling factor (typically `1.0 / sqrt(head_dim)`).
    pub scale: f32,
}

/// Encode Tier-1 Metal 4 paged GQA/MQA sparse+dense causal attention with optional
/// caller-supplied Split-KV scratch `(partial_out, partial_stats)`.
///
/// When `num_splits > 1` and `split_scratch` is `None`, reuses the grow-only cached
/// scratch pair on [`super::Device`] (zero allocations after warmup). Because the
/// cached scratch uses Metal default hazard tracking (`STORAGE_MODE_SHARED`),
/// separate command buffers on the same queue (including [`Encoder::flush_checkpoint`])
/// are automatically serialized by Metal. Inside [`Encoder::with_concurrent`], callers
/// must supply explicit `split_scratch` buffers (`split_scratch: None` is rejected).
#[allow(clippy::too_many_arguments)]
pub fn encode_paged_gqa_sparse_tensor_with_scratch(
    encoder: &Encoder<'_>,
    layout: &crate::kv_pool::KvPoolLayout,
    launch: PagedGqaSparseTensorLaunch,
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    topk_indices: Option<&Buffer>,
    key_counts: Option<&Buffer>,
    row_descs: Option<&Buffer>,
    out: &Buffer,
    split_scratch: Option<(&Buffer, &Buffer)>,
) -> Result<&'static str, GpuError> {
    if !encoder.supports_paged_gqa_sparse_tensor() {
        return Err(GpuError::Encode(
            "paged_gqa_sparse_tensor requires Apple10+ Metal 4 pipelines".into(),
        ));
    }
    if launch.head_dim != 128 && launch.head_dim != 256 {
        return Err(GpuError::Encode(format!(
            "paged_gqa_sparse_tensor supports head_dim in {{128, 256}}, got {}",
            launch.head_dim
        )));
    }
    if launch.kv_heads == 0
        || launch.q_heads == 0
        || !launch.q_heads.is_multiple_of(launch.kv_heads)
        || launch.tokens == 0
        || !launch.scale.is_finite()
    {
        return Err(GpuError::Encode(format!(
            "paged_gqa_sparse_tensor invalid geometry (q_heads={}, kv_heads={}, tokens={}, scale={})",
            launch.q_heads, launch.kv_heads, launch.tokens, launch.scale
        )));
    }
    if layout.head_dim != launch.head_dim || layout.kv_heads != launch.kv_heads {
        return Err(GpuError::Encode(format!(
            "paged_gqa_sparse_tensor layout ({}, {}) != launch ({}, {})",
            layout.kv_heads, layout.head_dim, launch.kv_heads, launch.head_dim
        )));
    }
    if launch.layer >= layout.num_attn_layers {
        return Err(GpuError::Encode(format!(
            "paged_gqa_sparse_tensor layer ({}) >= layout.num_attn_layers ({})",
            launch.layer, layout.num_attn_layers
        )));
    }
    let row_elems = launch.q_heads * launch.head_dim;
    if launch.q_stride < row_elems
        || launch.out_stride < row_elems
        || !launch.q_stride.is_multiple_of(4)
        || !launch.out_stride.is_multiple_of(4)
    {
        return Err(GpuError::Encode(format!(
            "paged_gqa_sparse_tensor invalid q_stride ({}) or out_stride ({}) for row_elems ({row_elems})",
            launch.q_stride, launch.out_stride
        )));
    }
    let index_kv_stride = if launch.use_indices {
        if launch.topk == 0 {
            return Err(GpuError::Encode(
                "paged_gqa_sparse_tensor requires topk > 0 when use_indices is true".into(),
            ));
        }
        if launch.index_kv_heads == 1 {
            0u32
        } else if launch.index_kv_heads == launch.kv_heads {
            launch.topk as u32
        } else {
            return Err(GpuError::Encode(format!(
                "paged_gqa_sparse_tensor index_kv_heads ({}) must be 1 or kv_heads ({})",
                launch.index_kv_heads, launch.kv_heads
            )));
        }
    } else {
        0u32
    };

    let (kernel, combine_kernel) = match (launch.head_dim, layout.format) {
        (128, crate::kv_pool::KvFormat::Bf16) => (
            ATTN_PAGED_GQA_SPARSE_TENSOR_HD128_BF16_KERNEL,
            ATTN_PAGED_GQA_SPARSE_SPLIT_COMBINE_HD128_F32_KERNEL,
        ),
        (128, crate::kv_pool::KvFormat::Int8) => (
            ATTN_PAGED_GQA_SPARSE_TENSOR_HD128_INT8_KERNEL,
            ATTN_PAGED_GQA_SPARSE_SPLIT_COMBINE_HD128_F32_KERNEL,
        ),
        (256, crate::kv_pool::KvFormat::Bf16) => (
            ATTN_PAGED_GQA_SPARSE_TENSOR_HD256_BF16_KERNEL,
            ATTN_PAGED_GQA_SPARSE_SPLIT_COMBINE_HD256_F32_KERNEL,
        ),
        (256, crate::kv_pool::KvFormat::Int8) => (
            ATTN_PAGED_GQA_SPARSE_TENSOR_HD256_INT8_KERNEL,
            ATTN_PAGED_GQA_SPARSE_SPLIT_COMBINE_HD256_F32_KERNEL,
        ),
        (_, crate::kv_pool::KvFormat::Fp32) => {
            return Err(GpuError::Encode(
                "paged_gqa_sparse_tensor supports KvFormat::Bf16 and KvFormat::Int8".into(),
            ));
        }
        _ => unreachable!(),
    };

    // Universal Metal Runtime Contract #1: enforce 16-byte buffer-offset alignment.
    check_buf_align16(q, "paged_gqa_sparse q")?;
    check_buf_align16(pool, "paged_gqa_sparse pool")?;
    check_buf_align16(out, "paged_gqa_sparse out")?;
    check_buf_bytes(pool, layout.slot_bytes(), "paged_gqa_sparse pool")?;

    let f32b = size_of::<f32>();
    check_buf_bytes(
        q,
        ((launch.tokens - 1) * launch.q_stride + row_elems) * f32b,
        "paged_gqa_sparse q",
    )?;
    check_buf_bytes(
        out,
        ((launch.tokens - 1) * launch.out_stride + row_elems) * f32b,
        "paged_gqa_sparse out",
    )?;

    let use_row_descs = row_descs.is_some();
    if let Some(rd_buf) = row_descs {
        check_buf_align16(rd_buf, "paged_gqa_sparse row_descs")?;
        check_buf_bytes(
            rd_buf,
            launch.tokens * size_of::<PagedGqaSparseRowDesc>(),
            "paged_gqa_sparse row_descs",
        )?;
        let min_pages = launch.max_seq_len.max(1).div_ceil(layout.page_size);
        check_buf_bytes(
            page_table,
            min_pages * size_of::<u32>(),
            "paged_gqa_sparse page_table",
        )?;
    } else {
        let num_pages = (launch.p0 + launch.tokens).div_ceil(layout.page_size);
        check_buf_bytes(
            page_table,
            num_pages * size_of::<u32>(),
            "paged_gqa_sparse page_table",
        )?;
    }

    let idx_buf = if launch.use_indices {
        let buf = topk_indices.ok_or_else(|| {
            GpuError::Encode("paged_gqa_sparse_tensor requires topk_indices buffer".into())
        })?;
        check_buf_bytes(
            buf,
            launch.tokens * launch.index_kv_heads * launch.topk * size_of::<i32>(),
            "paged_gqa_sparse topk_indices",
        )?;
        buf
    } else {
        q
    };
    let use_key_counts = launch.use_indices && launch.use_key_counts;
    let cnt_buf = if use_key_counts {
        let buf = key_counts.ok_or_else(|| {
            GpuError::Encode(
                "paged_gqa_sparse_tensor requires key_counts when use_key_counts is true".into(),
            )
        })?;
        check_buf_bytes(
            buf,
            launch.tokens * launch.index_kv_heads * size_of::<u32>(),
            "paged_gqa_sparse key_counts",
        )?;
        buf
    } else {
        q
    };
    let rd_buf = row_descs.unwrap_or(q);

    let group_size = launch.q_heads / launch.kv_heads;
    let groups_per_kv = group_size.div_ceil(16);
    let max_seq_len = if use_row_descs {
        launch.max_seq_len.max(1)
    } else {
        launch.max_seq_len.max(launch.p0 + launch.tokens)
    };
    let attend_cap = if launch.use_indices && launch.topk > 0 {
        max_seq_len.min(launch.topk)
    } else {
        max_seq_len
    };
    let (num_splits, split_keys) =
        paged_gqa_sparse_split_plan(launch.tokens, launch.kv_heads, group_size, attend_cap);

    let params = PagedGqaSparseTensorParams {
        slot_bytes: layout.slot_bytes() as u64,
        k_offset: layout.k_offset(launch.layer),
        v_offset: layout.v_offset(launch.layer),
        k_scale_offset: layout.k_scale_offset(launch.layer),
        v_scale_offset: layout.v_scale_offset(launch.layer),
        q_heads: launch.q_heads as u32,
        kv_heads: launch.kv_heads as u32,
        group_size: group_size as u32,
        groups_per_kv: groups_per_kv as u32,
        q_stride: launch.q_stride as u32,
        out_stride: launch.out_stride as u32,
        page_size: layout.page_size as u32,
        p0: launch.p0 as u32,
        scale: launch.scale,
        topk: launch.topk as u32,
        tokens: launch.tokens as u32,
        use_indices: u32::from(launch.use_indices),
        use_key_counts: u32::from(use_key_counts),
        index_kv_stride,
        num_splits: num_splits as u32,
        split_keys: split_keys as u32,
        use_row_descs: u32::from(use_row_descs),
        pad0: 0,
    };

    let grid_x = launch.kv_heads * groups_per_kv;
    if num_splits == 1 {
        encoder.bind(0, q);
        encoder.bind(1, pool);
        encoder.bind(2, page_table);
        encoder.bind(3, idx_buf);
        encoder.bind(4, cnt_buf);
        encoder.bind(5, out);
        encoder.bind(6, out);
        encoder.set_bytes(7, params.as_bytes());
        encoder.bind(8, rd_buf);
        encoder.dispatch_threadgroups_3d(kernel, grid_x, launch.tokens, 1, 128)?;
        return Ok(kernel);
    }

    let (po_bytes, ps_bytes) = paged_gqa_sparse_split_scratch_bytes(
        launch.tokens,
        launch.q_heads,
        launch.head_dim,
        num_splits,
    )?;
    let cached_scratch;
    let (partial_out, partial_stats) = if let Some((po, ps)) = split_scratch {
        check_buf_align16(po, "paged_gqa_sparse partial_out")?;
        check_buf_align16(ps, "paged_gqa_sparse partial_stats")?;
        check_buf_bytes(po, po_bytes, "paged_gqa_sparse partial_out")?;
        check_buf_bytes(ps, ps_bytes, "paged_gqa_sparse partial_stats")?;
        (po, ps)
    } else {
        if encoder.is_concurrent() {
            return Err(GpuError::Encode(
                "paged_gqa_sparse_tensor inside Encoder::with_concurrent requires explicit split_scratch buffers".into(),
            ));
        }
        cached_scratch = encoder
            .device()
            .paged_gqa_split_scratch(po_bytes, ps_bytes)?;
        (&cached_scratch.0, &cached_scratch.1)
    };

    encoder.bind(0, q);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, idx_buf);
    encoder.bind(4, cnt_buf);
    encoder.bind(5, partial_out);
    encoder.bind(6, partial_stats);
    encoder.set_bytes(7, params.as_bytes());
    encoder.bind(8, rd_buf);
    encoder.dispatch_threadgroups_3d(kernel, grid_x, launch.tokens, num_splits, 128)?;
    encoder.memory_barrier_buffers();

    let combine_params = PagedGqaSparseCombineParams {
        q_heads: launch.q_heads as u32,
        tokens: launch.tokens as u32,
        num_splits: num_splits as u32,
        out_stride: launch.out_stride as u32,
    };
    encoder.bind(0, partial_out);
    encoder.bind(1, partial_stats);
    encoder.bind(2, out);
    encoder.set_bytes(3, combine_params.as_bytes());
    encoder.dispatch_threadgroups(combine_kernel, launch.q_heads, launch.tokens, 128)?;
    Ok(kernel)
}

/// Convenience wrapper for [`encode_paged_gqa_sparse_tensor_with_scratch`] using the
/// grow-only cached Split-KV scratch on [`super::Device`].
#[allow(clippy::too_many_arguments)]
pub fn encode_paged_gqa_sparse_tensor(
    encoder: &Encoder<'_>,
    layout: &crate::kv_pool::KvPoolLayout,
    launch: PagedGqaSparseTensorLaunch,
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    topk_indices: Option<&Buffer>,
    key_counts: Option<&Buffer>,
    row_descs: Option<&Buffer>,
    out: &Buffer,
) -> Result<&'static str, GpuError> {
    encode_paged_gqa_sparse_tensor_with_scratch(
        encoder,
        layout,
        launch,
        q,
        pool,
        page_table,
        topk_indices,
        key_counts,
        row_descs,
        out,
        None,
    )
}

/// Launch descriptor for `page_table`-aware NoPE Sparse MQA (`head_dim = 256`, `kheads = 1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DsaMqaPagedLaunch {
    pub layer: usize,
    pub qheads: usize,
    pub tokens: usize,
    pub q_stride: usize,
    pub out_stride: usize,
    pub p0: usize,
    pub topk: usize,
    pub use_indices: bool,
    pub scale: f32,
}

/// Encode `page_table`-aware NoPE Sparse MQA over [`crate::kv_pool::KvPagePool`].
///
/// On Apple10+ Metal 4 devices (`encoder.supports_paged_gqa_sparse_tensor()`),
/// additively routes to Tier-1 `attn_paged_gqa_sparse_tensor_hd256_{bf16,int8}`
/// (16x KV gather reduction, cached Split-KV scratch). On Metal 3 (`Apple7`–`Apple9`),
/// keeps scalar `dsa_mqa_paged_hd256_{bf16,int8}` intact.
#[allow(clippy::too_many_arguments)]
pub fn encode_dsa_mqa_paged_hd256(
    encoder: &Encoder<'_>,
    layout: &crate::kv_pool::KvPoolLayout,
    launch: DsaMqaPagedLaunch,
    q: &Buffer,
    pool: &Buffer,
    page_table: &Buffer,
    topk_indices: &Buffer,
    key_counts: &Buffer,
    out: &Buffer,
) -> Result<&'static str, GpuError> {
    if layout.head_dim != 256 || layout.kv_heads != 1 {
        return Err(GpuError::Encode(format!(
            "dsa_mqa_paged_hd256 requires head_dim == 256 and kv_heads == 1 (got {}, {})",
            layout.head_dim, layout.kv_heads
        )));
    }
    if encoder.supports_paged_gqa_sparse_tensor() {
        return encode_paged_gqa_sparse_tensor(
            encoder,
            layout,
            PagedGqaSparseTensorLaunch {
                layer: launch.layer,
                q_heads: launch.qheads,
                kv_heads: 1,
                head_dim: 256,
                tokens: launch.tokens,
                q_stride: launch.q_stride,
                out_stride: launch.out_stride,
                p0: launch.p0,
                max_seq_len: launch.p0 + launch.tokens,
                topk: launch.topk,
                use_indices: launch.use_indices,
                use_key_counts: launch.use_indices,
                index_kv_heads: 1,
                scale: launch.scale,
            },
            q,
            pool,
            page_table,
            launch.use_indices.then_some(topk_indices),
            launch.use_indices.then_some(key_counts),
            None,
            out,
        );
    }
    if launch.qheads == 0 || launch.tokens == 0 || !launch.scale.is_finite() {
        return Err(GpuError::Encode(
            "dsa_mqa_paged_hd256 requires non-zero qheads/tokens and finite scale".into(),
        ));
    }
    if launch.layer >= layout.num_attn_layers {
        return Err(GpuError::Encode(format!(
            "dsa_mqa_paged_hd256 layer ({}) >= layout.num_attn_layers ({})",
            launch.layer, layout.num_attn_layers
        )));
    }
    if !launch.q_stride.is_multiple_of(4) || !launch.out_stride.is_multiple_of(4) {
        return Err(GpuError::Encode(format!(
            "dsa_mqa_paged_hd256 requires 4-float aligned q_stride ({}) and out_stride ({})",
            launch.q_stride, launch.out_stride
        )));
    }
    check_buf_bytes(pool, layout.slot_bytes(), "dsa_mqa_paged pool")?;
    check_buf_align16(pool, "dsa_mqa_paged pool")?;
    check_buf_align16(q, "dsa_mqa_paged q")?;
    check_buf_align16(out, "dsa_mqa_paged out")?;
    let kernel = match layout.format {
        crate::kv_pool::KvFormat::Bf16 => DSA_MQA_PAGED_HD256_BF16_KERNEL,
        crate::kv_pool::KvFormat::Int8 => DSA_MQA_PAGED_HD256_INT8_KERNEL,
        crate::kv_pool::KvFormat::Fp32 | crate::kv_pool::KvFormat::HqK4V3 => {
            return Err(GpuError::Encode(
                "dsa_mqa_paged_hd256 supports KvFormat::Bf16 and KvFormat::Int8".into(),
            ));
        }
    };
    let f32b = size_of::<f32>();
    check_buf_bytes(
        q,
        ((launch.tokens - 1) * launch.q_stride + launch.qheads * 256) * f32b,
        "dsa_mqa_paged q",
    )?;
    check_buf_bytes(
        out,
        ((launch.tokens - 1) * launch.out_stride + launch.qheads * 256) * f32b,
        "dsa_mqa_paged out",
    )?;
    let num_pages = (launch.p0 + launch.tokens).div_ceil(layout.page_size);
    check_buf_bytes(
        page_table,
        num_pages * size_of::<u32>(),
        "dsa_mqa_paged page_table",
    )?;
    if launch.use_indices {
        check_buf_bytes(
            topk_indices,
            launch.tokens * launch.topk * size_of::<i32>(),
            "dsa_mqa_paged topk_indices",
        )?;
        check_buf_bytes(
            key_counts,
            launch.tokens * size_of::<u32>(),
            "dsa_mqa_paged key_counts",
        )?;
    }

    let params = DsaMqaPagedParams {
        slot_bytes: layout.slot_bytes() as u64,
        k_offset: layout.k_offset(launch.layer),
        v_offset: layout.v_offset(launch.layer),
        k_scale_offset: layout.k_scale_offset(launch.layer),
        v_scale_offset: layout.v_scale_offset(launch.layer),
        page_size: layout.page_size as u32,
        qheads: launch.qheads as u32,
        tokens: launch.tokens as u32,
        q_stride: launch.q_stride as u32,
        out_stride: launch.out_stride as u32,
        p0: launch.p0 as u32,
        topk: launch.topk as u32,
        use_indices: u32::from(launch.use_indices),
        scale: launch.scale,
        pad0: 0,
    };
    encoder.bind(0, q);
    encoder.bind(1, pool);
    encoder.bind(2, page_table);
    encoder.bind(3, topk_indices);
    encoder.bind(4, key_counts);
    encoder.bind(5, out);
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups(kernel, launch.qheads, launch.tokens, 256)?;
    Ok(kernel)
}

#[cfg(test)]
mod h1_predicated_tests {
    use super::*;
    use crate::nn::Device;

    #[test]
    fn dsa_tok_k_norm_store_predicated_skips_when_abort_nonzero() {
        let Ok(dev) = Device::open(&[DSA_TOK_K_NORM_STORE_F16_KERNEL]) else {
            return;
        };
        let tokens = 2usize;
        let ring = 4usize;
        let to_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let k_in = dev
            .buffer_from_bytes(&to_bytes(&vec![0.75f32; tokens * DSA_IDX_DIM]))
            .unwrap();
        let weight = dev
            .buffer_from_bytes(&to_bytes(&vec![1.0f32; DSA_IDX_DIM]))
            .unwrap();
        let bias = dev
            .buffer_from_bytes(&to_bytes(&vec![0.0f32; DSA_IDX_DIM]))
            .unwrap();
        let sentinel_bits = vec![0x1234u16; ring * DSA_IDX_DIM];
        let sentinel_bytes: Vec<u8> = sentinel_bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let k_cache = dev.buffer_from_bytes(&sentinel_bytes).unwrap();
        let abort_on = dev.buffer_from_bytes(&3u32.to_le_bytes()).unwrap();

        let enc = dev.encode().unwrap();
        encode_dsa_tok_k_norm_store_predicated(
            &enc,
            &k_in,
            &weight,
            &bias,
            &k_cache,
            tokens,
            0,
            ring,
            1e-5,
            Some(&abort_on),
        )
        .unwrap();
        enc.finish().unwrap();
        assert_eq!(k_cache.read_bytes(), sentinel_bytes);

        let abort_off = dev.zero_u32_buffer().clone();
        let enc2 = dev.encode().unwrap();
        encode_dsa_tok_k_norm_store_predicated(
            &enc2,
            &k_in,
            &weight,
            &bias,
            &k_cache,
            tokens,
            0,
            ring,
            1e-5,
            Some(&abort_off),
        )
        .unwrap();
        enc2.finish().unwrap();
        assert_ne!(k_cache.read_bytes(), sentinel_bytes);
    }
}

#[cfg(test)]
mod paged_gqa_sparse_tests {
    use super::*;
    use crate::kv_pool::{KvFormat, KvPagePool, KvPoolLayout};
    use crate::nn::Device;

    #[test]
    fn split_plan_and_row_desc_invariants() {
        // M=1, 16 Q / 1 KV, attend=2048 -> base_tgs=1 -> 32 splits x 64 keys
        assert_eq!(paged_gqa_sparse_split_plan(1, 1, 16, 2048), (32, 64));
        // M=8, 16 Q / 1 KV, attend=2048 -> base_tgs=8 -> want_splits=15 -> split_keys=192 -> 11 splits
        assert_eq!(paged_gqa_sparse_split_plan(8, 1, 16, 2048), (11, 192));
        // Prefill M=64, 16 Q / 1 KV, attend=2048 -> base_tgs=64 -> unsplit (1, 2048)
        assert_eq!(paged_gqa_sparse_split_plan(64, 1, 16, 2048), (1, 2048));
        // Small context <= 64 -> unsplit (1, 64)
        assert_eq!(paged_gqa_sparse_split_plan(1, 1, 16, 37), (1, 64));
        // RowDesc serialization
        let rd = PagedGqaSparseRowDesc {
            seq_len: 123,
            page_table_offset: 7,
            topk_row: 3,
            pad0: 0,
        };
        let bytes = rd.to_bytes();
        assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), 123);
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 7);
        assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 3);
        assert_eq!(u32::from_le_bytes(bytes[12..16].try_into().unwrap()), 0);
    }

    #[test]
    fn paged_gqa_sparse_rejects_misaligned_buffers_and_matches_in_concurrent_pass() {
        let mut kernels: Vec<&'static str> = Vec::new();
        kernels.extend_from_slice(DSA_MQA_PAGED_KERNELS);
        kernels.extend_from_slice(PAGED_GQA_SPARSE_TENSOR_KERNELS);
        let Ok(dev) = Device::open(&kernels) else {
            return;
        };
        if !dev.supports_paged_gqa_sparse_tensor() {
            return;
        }

        let hd = 256usize;
        let q_heads = 16usize;
        let kv_heads = 1usize;
        let page_size = 32usize;
        let ctx = 192usize;
        let tokens = 2usize;
        let layout = KvPoolLayout::new(KvFormat::Bf16, 1, page_size, kv_heads, hd).unwrap();
        let pool = KvPagePool::new(&dev, layout, 6).unwrap();

        let q_bytes = vec![0u8; tokens * q_heads * hd * size_of::<f32>() + 16];
        let q_full = dev.buffer_from_bytes(&q_bytes).unwrap();
        let q_ok = dev
            .buffer_view(&q_full, 0, tokens * q_heads * hd * size_of::<f32>())
            .unwrap();
        let q_mis = dev
            .buffer_view(&q_full, 4, tokens * q_heads * hd * size_of::<f32>())
            .unwrap();
        let pt: Vec<u32> = vec![3, 0, 5, 1, 4, 2];
        let pt_bytes: Vec<u8> = pt.iter().flat_map(|v| v.to_le_bytes()).collect();
        let pt_buf = dev.buffer_from_bytes(&pt_bytes).unwrap();
        let out_a = dev
            .buffer(tokens * q_heads * hd * size_of::<f32>())
            .unwrap();
        let out_b = dev
            .buffer(tokens * q_heads * hd * size_of::<f32>())
            .unwrap();

        let launch = PagedGqaSparseTensorLaunch {
            layer: 0,
            q_heads,
            kv_heads,
            head_dim: hd,
            tokens,
            q_stride: q_heads * hd,
            out_stride: q_heads * hd,
            p0: ctx - tokens,
            max_seq_len: ctx,
            topk: 0,
            use_indices: false,
            use_key_counts: false,
            index_kv_heads: 1,
            scale: 1.0 / (hd as f32).sqrt(),
        };

        // 1. Misaligned q buffer must fail with GpuError::Encode.
        {
            let enc = dev.encode().unwrap();
            let err = encode_paged_gqa_sparse_tensor(
                &enc,
                &layout,
                launch,
                &q_mis,
                pool.buffer(),
                &pt_buf,
                None,
                None,
                None,
                &out_a,
            );
            assert!(
                matches!(err, Err(GpuError::Encode(_))),
                "misaligned 4B offset must be rejected by 16B alignment contract"
            );
        }

        // 2. Populate deterministic non-zero Q and KV, then compare serial vs `with_concurrent`
        //    (Split-KV active: base_tgs=2 < 64, attend=192 > 64 -> 3 splits + barrier + combine).
        let q_vals: Vec<f32> = (0..tokens * q_heads * hd)
            .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.01)
            .collect();
        q_ok.clone()
            .write_bytes(
                &q_vals
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        let mut pool_raw = vec![0u8; pool.buffer().len()];
        for pos in 0..ctx {
            let phys = pt[pos / page_size] as usize;
            let in_page = pos % page_size;
            let sb = phys * layout.slot_bytes();
            for d in 0..hd {
                let kv = (((pos * 31 + d * 13) % 89) as f32 - 44.0) * 0.01;
                let vv = (((pos * 19 + d * 7 + 5) % 83) as f32 - 41.0) * 0.01;
                let kb = ((kv.to_bits().wrapping_add(0x7FFF)) >> 16) as u16;
                let vb = ((vv.to_bits().wrapping_add(0x7FFF)) >> 16) as u16;
                let ko = sb + layout.k_offset(0) as usize + (in_page * hd + d) * 2;
                let vo = sb + layout.v_offset(0) as usize + (in_page * hd + d) * 2;
                pool_raw[ko..ko + 2].copy_from_slice(&kb.to_le_bytes());
                pool_raw[vo..vo + 2].copy_from_slice(&vb.to_le_bytes());
            }
        }
        pool.buffer().clone().write_bytes(&pool_raw).unwrap();

        let enc_serial = dev.encode().unwrap();
        encode_paged_gqa_sparse_tensor(
            &enc_serial,
            &layout,
            launch,
            &q_ok,
            pool.buffer(),
            &pt_buf,
            None,
            None,
            None,
            &out_a,
        )
        .unwrap();
        enc_serial.finish().unwrap();

        let (num_splits, _) = paged_gqa_sparse_split_plan(tokens, kv_heads, q_heads, ctx);
        assert!(num_splits > 1, "expected Split-KV to activate");
        let (po_bytes, ps_bytes) =
            paged_gqa_sparse_split_scratch_bytes(tokens, q_heads, hd, num_splits).unwrap();
        let exp_po = dev.buffer(po_bytes).unwrap();
        let exp_ps = dev.buffer(ps_bytes).unwrap();

        let enc_conc = dev.encode().unwrap();
        enc_conc
            .with_concurrent(|| {
                encode_paged_gqa_sparse_tensor_with_scratch(
                    &enc_conc,
                    &layout,
                    launch,
                    &q_ok,
                    pool.buffer(),
                    &pt_buf,
                    None,
                    None,
                    None,
                    &out_b,
                    Some((&exp_po, &exp_ps)),
                )?;
                Ok(())
            })
            .unwrap();
        enc_conc.finish().unwrap();

        let got_serial = out_a.read_f32().unwrap();
        let got_conc = out_b.read_f32().unwrap();
        assert_eq!(
            got_serial, got_conc,
            "concurrent Split-KV + barrier + combine must be bit-identical to serial"
        );
    }

    #[test]
    #[ignore = "manual Apple10 microbenchmark; run with --ignored --nocapture"]
    fn paged_gqa_sparse_apple10_microbench() {
        let mut kernels: Vec<&'static str> = Vec::new();
        kernels.extend_from_slice(DSA_MQA_PAGED_KERNELS);
        kernels.extend_from_slice(PAGED_GQA_SPARSE_TENSOR_KERNELS);
        let Ok(dev) = Device::open(&kernels) else {
            return;
        };
        if !dev.supports_paged_gqa_sparse_tensor() {
            return;
        }
        let layers = 8usize;
        let hd = 256usize;
        let q_heads = 16usize;
        let kv_heads = 1usize;
        let page_size = 32usize;
        // 8 distinct layers x 16,384 tokens -> 128 MiB BF16 / 65 MiB Int8 (cold DRAM >> 48 MiB SLC).
        let ctx = 16_384usize;
        let topk = 2048usize;
        let num_pages = ctx / page_size;
        let pt: Vec<u32> = (0..num_pages as u32)
            .map(|i| (i * 131 + 17) % (num_pages as u32))
            .collect();
        let pt_buf = dev
            .buffer_from_bytes(&pt.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
            .unwrap();
        let scale = 1.0f32 / (hd as f32).sqrt();

        // DVFS warmup pass so M=1 is measured at steady GPU clock.
        {
            let layout =
                KvPoolLayout::new(KvFormat::Bf16, layers, page_size, kv_heads, hd).unwrap();
            let pool = KvPagePool::new(&dev, layout, num_pages).unwrap();
            let q_buf = dev.buffer(256 * q_heads * hd * size_of::<f32>()).unwrap();
            let out_buf = dev.buffer(256 * q_heads * hd * size_of::<f32>()).unwrap();
            let idx_buf = dev.buffer(256 * topk * size_of::<i32>()).unwrap();
            let cnt_buf = dev
                .buffer_from_bytes(
                    &vec![topk as u32; 256]
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            for _ in 0..4 {
                let enc = dev.encode().unwrap();
                for l in 0..layers {
                    encode_paged_gqa_sparse_tensor(
                        &enc,
                        &layout,
                        PagedGqaSparseTensorLaunch {
                            layer: l,
                            q_heads,
                            kv_heads,
                            head_dim: hd,
                            tokens: 256,
                            q_stride: q_heads * hd,
                            out_stride: q_heads * hd,
                            p0: ctx - 256,
                            max_seq_len: ctx,
                            topk,
                            use_indices: true,
                            use_key_counts: true,
                            index_kv_heads: 1,
                            scale,
                        },
                        &q_buf,
                        pool.buffer(),
                        &pt_buf,
                        Some(&idx_buf),
                        Some(&cnt_buf),
                        None,
                        &out_buf,
                    )
                    .unwrap();
                }
                enc.finish().unwrap();
            }
        }

        for format in [KvFormat::Bf16, KvFormat::Int8] {
            let layout = KvPoolLayout::new(format, layers, page_size, kv_heads, hd).unwrap();
            let pool = KvPagePool::new(&dev, layout, num_pages).unwrap();
            let scalar_kernel = match format {
                KvFormat::Bf16 => DSA_MQA_PAGED_HD256_BF16_KERNEL,
                KvFormat::Int8 => DSA_MQA_PAGED_HD256_INT8_KERNEL,
                KvFormat::Fp32 | KvFormat::HqK4V3 => unreachable!(),
            };
            for &tokens in &[1usize, 8, 256, 2048] {
                let q_buf = dev
                    .buffer(tokens * q_heads * hd * size_of::<f32>())
                    .unwrap();
                let out_buf = dev
                    .buffer(tokens * q_heads * hd * size_of::<f32>())
                    .unwrap();
                let mut indices = vec![0i32; tokens * topk];
                for t in 0..tokens {
                    let seq_len = ctx - tokens + t + 1;
                    for j in 0..topk {
                        indices[t * topk + j] = ((j * 7 + t * 13) % seq_len) as i32;
                    }
                }
                let idx_buf = dev
                    .buffer_from_bytes(
                        &indices
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<_>>(),
                    )
                    .unwrap();
                let cnt_buf = dev
                    .buffer_from_bytes(
                        &vec![topk as u32; tokens]
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<_>>(),
                    )
                    .unwrap();
                let p0 = ctx - tokens;

                let run_scalar = || {
                    let enc = dev.encode().unwrap();
                    for l in 0..layers {
                        let sp = DsaMqaPagedParams {
                            slot_bytes: layout.slot_bytes() as u64,
                            k_offset: layout.k_offset(l),
                            v_offset: layout.v_offset(l),
                            k_scale_offset: layout.k_scale_offset(l),
                            v_scale_offset: layout.v_scale_offset(l),
                            page_size: page_size as u32,
                            qheads: q_heads as u32,
                            tokens: tokens as u32,
                            q_stride: (q_heads * hd) as u32,
                            out_stride: (q_heads * hd) as u32,
                            p0: p0 as u32,
                            topk: topk as u32,
                            use_indices: 1,
                            scale,
                            pad0: 0,
                        };
                        enc.bind(0, &q_buf);
                        enc.bind(1, pool.buffer());
                        enc.bind(2, &pt_buf);
                        enc.bind(3, &idx_buf);
                        enc.bind(4, &cnt_buf);
                        enc.bind(5, &out_buf);
                        enc.set_bytes(6, sp.as_bytes());
                        enc.dispatch_threadgroups(scalar_kernel, q_heads, tokens, 256)
                            .unwrap();
                    }
                    enc.finish().unwrap();
                };
                let run_tensor = || {
                    let enc2 = dev.encode().unwrap();
                    for l in 0..layers {
                        encode_paged_gqa_sparse_tensor(
                            &enc2,
                            &layout,
                            PagedGqaSparseTensorLaunch {
                                layer: l,
                                q_heads,
                                kv_heads,
                                head_dim: hd,
                                tokens,
                                q_stride: q_heads * hd,
                                out_stride: q_heads * hd,
                                p0,
                                max_seq_len: ctx,
                                topk,
                                use_indices: true,
                                use_key_counts: true,
                                index_kv_heads: 1,
                                scale,
                            },
                            &q_buf,
                            pool.buffer(),
                            &pt_buf,
                            Some(&idx_buf),
                            Some(&cnt_buf),
                            None,
                            &out_buf,
                        )
                        .unwrap();
                    }
                    enc2.finish().unwrap();
                };

                for _ in 0..2 {
                    run_scalar();
                    run_tensor();
                }

                let iters = if tokens <= 8 {
                    11
                } else if tokens <= 256 {
                    5
                } else {
                    3
                };
                let mut scalar_ms = Vec::with_capacity(iters);
                let mut tensor_ms = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let t0 = std::time::Instant::now();
                    run_scalar();
                    scalar_ms.push(t0.elapsed().as_secs_f64() * 1e3);

                    let t1 = std::time::Instant::now();
                    run_tensor();
                    tensor_ms.push(t1.elapsed().as_secs_f64() * 1e3);
                }
                scalar_ms.sort_by(|a, b| a.total_cmp(b));
                tensor_ms.sort_by(|a, b| a.total_cmp(b));
                let s_med = scalar_ms[iters / 2];
                let t_med = tensor_ms[iters / 2];
                let kv_bytes_per_tok = match format {
                    KvFormat::Bf16 => topk * hd * 2 * 2,
                    KvFormat::Int8 => topk * (hd * 2 + 8),
                    KvFormat::Fp32 | KvFormat::HqK4V3 => unreachable!(),
                };
                let eff_gb_s = (layers * tokens * kv_bytes_per_tok) as f64 / (t_med * 1e6);
                let max_tg = dev
                    .max_threads_per_threadgroup(match format {
                        KvFormat::Bf16 => ATTN_PAGED_GQA_SPARSE_TENSOR_HD256_BF16_KERNEL,
                        KvFormat::Int8 => ATTN_PAGED_GQA_SPARSE_TENSOR_HD256_INT8_KERNEL,
                        KvFormat::Fp32 | KvFormat::HqK4V3 => unreachable!(),
                    })
                    .unwrap_or(0);
                eprintln!(
                    "PGQA_COLD_BENCH fmt={format:?} M={tokens:4} (8L, ctx={ctx}, topk={topk}, HD=256, 16Q/1KV, max_tg={max_tg}): scalar={s_med:.3} ms, tensor={t_med:.3} ms, speedup={:.2}x, eff_bw={eff_gb_s:.1} GB/s",
                    s_med / t_med
                );
            }
        }
        // Also report max_threads_per_threadgroup for HD=128 kernels.
        for &k in PAGED_GQA_SPARSE_TENSOR_KERNELS {
            eprintln!(
                "PGQA_PSO {k}: max_threads_per_threadgroup={:?}",
                dev.max_threads_per_threadgroup(k)
            );
        }
    }
}
