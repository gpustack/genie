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
