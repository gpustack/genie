//! Model-agnostic host dispatch wrappers for Compressed IndexPool / Dynamic
//! Sparse Attention (DSA) kernels (`nn_dsa_indexer.metal`).

#![forbid(unsafe_code)]

use std::mem::size_of;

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
