//! Model-agnostic host dispatch wrappers for 4-stream Hyper-Connections (`iHC`)
//! and N-gram Lookup Gating (`Engram`) GPU kernels (`nn_ihc_engram.metal`).

#![forbid(unsafe_code)]

use std::mem::size_of;

use super::{Buffer, Encoder, GpuError};

/// Library stem for 4-stream iHC and Engram GPU kernels (`genie.metallib`).
pub const IHC_ENGRAM_KERNEL_STEM: &str = "nn_ihc_engram";

/// Number of residual streams in the 4-stream iHC architecture.
pub const IHC_NUM_STREAMS: usize = 4;

/// Canonical RMSNorm epsilon (`2^-23 = 1.1920929e-7`) for Engram per-head and gate norms.
pub const ENGRAM_EPS: f32 = 1.192_092_9e-7;

/// Canonical Engram lookup head count (`16`) and per-head dimension (`96`).
pub const DEFAULT_ENGRAM_NUM_HEADS: usize = 16;
pub const DEFAULT_ENGRAM_HEAD_DIM: usize = 96;

pub const IHC_EXPAND_4STREAM_KERNEL: &str = "ihc_expand_4stream_f32";
pub const IHC_PRE_REDUCE_KERNEL: &str = "ihc_pre_reduce_f32";
pub const IHC_PRE_REDUCE_BLK4_KERNEL: &str = "ihc_pre_reduce_blk4_f32";
pub const IHC_PRE_REDUCE_SPLITK_PART_KERNEL: &str = "ihc_pre_reduce_splitk_part_f32";
pub const IHC_PRE_REDUCE_SPLITK_REDUCE_KERNEL: &str = "ihc_pre_reduce_splitk_reduce_f32";
pub const IHC_POST_SCATTER_KERNEL: &str = "ihc_post_scatter_f32";
pub const IHC_HEAD_REDUCE_KERNEL: &str = "ihc_head_reduce_f32";
pub const NGRAM_PER_HEAD_NORM_F32_KERNEL: &str = "ngram_per_head_norm_f32";
pub const NGRAM_PER_HEAD_NORM_BF16_KERNEL: &str = "ngram_per_head_norm_bf16_to_f32";
pub const NGRAM_GATE_APPLY_4STREAM_KERNEL: &str = "ngram_gate_apply_4stream_f32";

/// Default Sinkhorn-Knopp iteration count for 4-stream mHC (`20`).
pub const DEFAULT_MHC_SINKHORN_ITERS: usize = 20;

/// Default additive epsilon (`1e-6`) for 4-stream mHC Sinkhorn and `pre` weights.
pub const DEFAULT_MHC_EPS: f32 = 1.0e-6;

/// Default post-branch magnitude multiplier (`2.0`) for 4-stream mHC.
pub const DEFAULT_MHC_MAGNITUDE: f32 = 2.0;

/// Default RMSNorm epsilon (`1e-20`) for direct Engram gating.
pub const DEFAULT_DIRECT_ENGRAM_RMS_EPS: f32 = 1.0e-20;

/// Default dot-product magnitude floor (`1e-6`) for direct Engram gating.
pub const DEFAULT_DIRECT_ENGRAM_GATE_FLOOR: f32 = 1.0e-6;

/// Values per GGML `IQ4_NL` block (`32`).
pub const IQ4_NL_BLOCK_VALUES: usize = 32;

/// Encoded byte size per GGML `IQ4_NL` block (`18 B`).
pub const IQ4_NL_BLOCK_BYTES: usize = 18;

pub const MHC_SINKHORN_MIXES_KERNEL: &str = "mhc_sinkhorn_mixes_f32";
pub const MHC_PRE_COLLAPSE_KERNEL: &str = "mhc_pre_collapse_f32";
pub const MHC_STREAM_MEAN_KERNEL: &str = "mhc_stream_mean_f32";
pub const MHC_POST_COMBINE_KERNEL: &str = "mhc_post_combine_f32";
pub const IQ4_NL_UNPACK_ROWS_F32_KERNEL: &str = "iq4_nl_unpack_rows_f32";
pub const IQ4_NL_UNPACK_ROWS_F16_KERNEL: &str = "iq4_nl_unpack_rows_f16";
pub const ENGRAM_DIRECT_GATE_APPLY_KERNEL: &str = "engram_direct_gate_apply_f32";

/// Every MSL entry point compiled from `nn_ihc_engram.metal`.
pub const IHC_ENGRAM_KERNELS: &[&str] = &[
    IHC_EXPAND_4STREAM_KERNEL,
    IHC_PRE_REDUCE_KERNEL,
    IHC_PRE_REDUCE_BLK4_KERNEL,
    IHC_PRE_REDUCE_SPLITK_PART_KERNEL,
    IHC_PRE_REDUCE_SPLITK_REDUCE_KERNEL,
    IHC_POST_SCATTER_KERNEL,
    IHC_HEAD_REDUCE_KERNEL,
    NGRAM_PER_HEAD_NORM_F32_KERNEL,
    NGRAM_PER_HEAD_NORM_BF16_KERNEL,
    NGRAM_GATE_APPLY_4STREAM_KERNEL,
    MHC_SINKHORN_MIXES_KERNEL,
    MHC_PRE_COLLAPSE_KERNEL,
    MHC_STREAM_MEAN_KERNEL,
    MHC_POST_COMBINE_KERNEL,
    IQ4_NL_UNPACK_ROWS_F32_KERNEL,
    IQ4_NL_UNPACK_ROWS_F16_KERNEL,
    ENGRAM_DIRECT_GATE_APPLY_KERNEL,
];

/// Lagged Sinkhorn-20 mHC and direct `IQ4_NL` Engram entry points in `nn_ihc_engram.metal`.
pub const MHC_DIRECT_ENGRAM_KERNELS: &[&str] = &[
    MHC_SINKHORN_MIXES_KERNEL,
    MHC_PRE_COLLAPSE_KERNEL,
    MHC_STREAM_MEAN_KERNEL,
    MHC_POST_COMBINE_KERNEL,
    IQ4_NL_UNPACK_ROWS_F32_KERNEL,
    IQ4_NL_UNPACK_ROWS_F16_KERNEL,
    ENGRAM_DIRECT_GATE_APPLY_KERNEL,
];

/// Collect all iHC and Engram GPU kernels for [`super::Device::open`].
pub fn required_ihc_engram_kernels() -> Vec<&'static str> {
    IHC_ENGRAM_KERNELS.to_vec()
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

/// Element format of raw Engram lookup rows fed into `encode_ngram_per_head_norm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NgramRowDtype {
    /// Raw BF16 (`u16`) rows read directly from `engrams/*.safetensors`.
    Bf16,
    /// Decoded FP32 (`f32`) rows.
    F32,
}

/// Shape and hyperparameters for 4-stream iHC (`ihc_pre_reduce` and `ihc_head_reduce`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IhcShape {
    pub tokens: usize,
    pub hidden_size: usize,
    pub rms_eps: f32,
    pub hc_eps: f32,
    pub hc_magnitude: f32,
}

metal_params! {
    /// Mirrors `struct IhcParams` in `crates/metal/kernels/nn_ihc_engram.metal`.
    struct IhcParams {
        tokens: u32,
        hidden_size: u32,
        rms_eps: f32,
        hc_eps: f32,
        hc_magnitude: f32,
        num_splits: u32,
        pad1: u32,
        pad2: u32,
    }
}

metal_params! {
    /// Mirrors `struct IhcPostParams` in `crates/metal/kernels/nn_ihc_engram.metal`.
    struct IhcPostParams {
        tokens: u32,
        hidden_size: u32,
        branch_stride: u32,
        pad0: u32,
    }
}

metal_params! {
    /// Mirrors `struct NgramNormParams` in `crates/metal/kernels/nn_ihc_engram.metal`.
    struct NgramNormParams {
        tokens: u32,
        num_heads: u32,
        head_dim: u32,
        eps: f32,
    }
}

metal_params! {
    /// Mirrors `struct NgramGateParams` in `crates/metal/kernels/nn_ihc_engram.metal`.
    struct NgramGateParams {
        tokens: u32,
        hidden_size: u32,
        valid_heads: u32,
        has_bias: u32,
        eps: f32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

metal_params! {
    /// Mirrors `constant uint2& dims` in `ihc_expand_4stream_f32`.
    struct IhcExpandDims {
        tokens: u32,
        hidden_size: u32,
    }
}

impl IhcShape {
    pub fn new(
        tokens: usize,
        hidden_size: usize,
        rms_eps: f32,
        hc_eps: f32,
        hc_magnitude: f32,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || hidden_size == 0 {
            return Err(GpuError::Encode(
                "IhcShape requires non-zero tokens and hidden_size".to_owned(),
            ));
        }
        if !rms_eps.is_finite()
            || rms_eps <= 0.0
            || !hc_eps.is_finite()
            || !hc_magnitude.is_finite()
        {
            return Err(GpuError::Encode(
                "IhcShape requires finite hyperparameters and positive rms_eps".to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            hidden_size,
            rms_eps,
            hc_eps,
            hc_magnitude,
        })
    }

    fn to_params(self) -> IhcParams {
        IhcParams {
            tokens: self.tokens as u32,
            hidden_size: self.hidden_size as u32,
            rms_eps: self.rms_eps,
            hc_eps: self.hc_eps,
            hc_magnitude: self.hc_magnitude,
            num_splits: 0,
            pad1: 0,
            pad2: 0,
        }
    }

    fn to_params_with_splits(self, num_splits: u32) -> IhcParams {
        let mut out = self.to_params();
        out.num_splits = num_splits;
        out
    }
}

/// Shape descriptor for `ngram_per_head_norm`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NgramNormShape {
    pub tokens: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
}

impl NgramNormShape {
    pub fn new(
        tokens: usize,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || num_heads == 0 || head_dim == 0 || !eps.is_finite() || eps <= 0.0 {
            return Err(GpuError::Encode(
                "NgramNormShape requires non-zero dims and positive finite eps".to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            num_heads,
            head_dim,
            eps,
        })
    }

    fn to_params(self) -> NgramNormParams {
        NgramNormParams {
            tokens: self.tokens as u32,
            num_heads: self.num_heads as u32,
            head_dim: self.head_dim as u32,
            eps: self.eps,
        }
    }
}

/// Shape descriptor for `ngram_gate_apply_4stream`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NgramGateShape {
    pub tokens: usize,
    pub hidden_size: usize,
    pub valid_heads: usize,
    pub eps: f32,
}

impl NgramGateShape {
    pub fn new(
        tokens: usize,
        hidden_size: usize,
        valid_heads: usize,
        eps: f32,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || hidden_size == 0 || valid_heads == 0 || !eps.is_finite() || eps <= 0.0 {
            return Err(GpuError::Encode(
                "NgramGateShape requires non-zero dims and positive finite eps".to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            hidden_size,
            valid_heads,
            eps,
        })
    }

    fn to_params(self, has_bias: bool) -> NgramGateParams {
        NgramGateParams {
            tokens: self.tokens as u32,
            hidden_size: self.hidden_size as u32,
            valid_heads: self.valid_heads as u32,
            has_bias: u32::from(has_bias),
            eps: self.eps,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        }
    }
}

/// Broadcast `[tokens, hidden_size]` FP32 embeddings into `[tokens, 4, hidden_size]` FP32 streams.
pub fn encode_ihc_expand_4stream(
    encoder: &Encoder<'_>,
    tokens: usize,
    hidden_size: usize,
    src_f32: &Buffer,
    dst_4stream_f32: &Buffer,
) -> Result<(), GpuError> {
    if tokens == 0 || hidden_size == 0 {
        return Err(GpuError::Encode(
            "encode_ihc_expand_4stream requires non-zero tokens and hidden_size".to_owned(),
        ));
    }
    let elems = tokens * hidden_size;
    check_min_bytes(
        src_f32,
        elems * size_of::<f32>(),
        "ihc_expand_4stream src_f32",
    )?;
    check_min_bytes(
        dst_4stream_f32,
        elems * IHC_NUM_STREAMS * size_of::<f32>(),
        "ihc_expand_4stream dst_4stream_f32",
    )?;
    let dims = IhcExpandDims {
        tokens: tokens as u32,
        hidden_size: hidden_size as u32,
    };
    encoder.bind(0, src_f32);
    encoder.bind(1, dst_4stream_f32);
    encoder.set_bytes(2, dims.as_bytes());
    encoder.dispatch_1d(IHC_EXPAND_4STREAM_KERNEL, elems)
}

/// Encode `ihc_pre_reduce`: unweighted RMSNorm over `4 * hidden_size` + `hc_fn [8, 4 * H]` linear +
/// sigmoid `pre`/`post` mixes + FP32 4-stream reduce -> `cur_out [T, H]` and `post_out [T, 4]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_ihc_pre_reduce(
    encoder: &Encoder<'_>,
    shape: IhcShape,
    x_4stream: &Buffer,
    hc_fn: &Buffer,
    hc_scale: &Buffer,
    hc_base: &Buffer,
    cur_out: &Buffer,
    post_out: &Buffer,
) -> Result<(), GpuError> {
    let flat_dim = IHC_NUM_STREAMS * shape.hidden_size;
    check_min_bytes(
        x_4stream,
        shape.tokens * flat_dim * size_of::<f32>(),
        "ihc_pre_reduce x_4stream",
    )?;
    check_min_bytes(
        hc_fn,
        8 * flat_dim * size_of::<f32>(),
        "ihc_pre_reduce hc_fn",
    )?;
    check_min_bytes(hc_scale, 2 * size_of::<f32>(), "ihc_pre_reduce hc_scale")?;
    check_min_bytes(hc_base, 8 * size_of::<f32>(), "ihc_pre_reduce hc_base")?;
    check_min_bytes(
        cur_out,
        shape.tokens * shape.hidden_size * size_of::<f32>(),
        "ihc_pre_reduce cur_out",
    )?;
    check_min_bytes(
        post_out,
        shape.tokens * IHC_NUM_STREAMS * size_of::<f32>(),
        "ihc_pre_reduce post_out",
    )?;

    // Split-K `float4` path saturates wide GPUs for small-M (`tokens <= 16`) by
    // staging `num_splits * 9` partial floats in the unwritten `cur_out` rows.
    let use_splitk = shape.tokens <= 16
        && shape.hidden_size >= 512
        && shape.hidden_size.is_multiple_of(4)
        && encoder
            .device
            .pipelines
            .contains_key(IHC_PRE_REDUCE_SPLITK_PART_KERNEL)
        && encoder
            .device
            .pipelines
            .contains_key(IHC_PRE_REDUCE_SPLITK_REDUCE_KERNEL);
    if use_splitk {
        let max_by_buf = (shape.hidden_size / 9).max(1);
        let num_splits = (shape.hidden_size / 128).clamp(2, 32).min(max_by_buf);
        let params = shape.to_params_with_splits(num_splits as u32);
        encoder.bind(0, x_4stream);
        encoder.bind(1, hc_fn);
        encoder.bind(2, cur_out);
        encoder.set_bytes(3, params.as_bytes());
        encoder.dispatch_threadgroups(
            IHC_PRE_REDUCE_SPLITK_PART_KERNEL,
            num_splits,
            shape.tokens.div_ceil(4),
            128,
        )?;
        encoder.bind(0, x_4stream);
        encoder.bind(1, hc_scale);
        encoder.bind(2, hc_base);
        encoder.bind(3, cur_out);
        encoder.bind(4, post_out);
        encoder.set_bytes(5, params.as_bytes());
        return encoder.dispatch_threadgroups(
            IHC_PRE_REDUCE_SPLITK_REDUCE_KERNEL,
            shape.tokens,
            1,
            256,
        );
    }

    encoder.bind(0, x_4stream);
    encoder.bind(1, hc_fn);
    encoder.bind(2, hc_scale);
    encoder.bind(3, hc_base);
    encoder.bind(4, cur_out);
    encoder.bind(5, post_out);
    encoder.set_bytes(6, shape.to_params().as_bytes());
    if shape.tokens >= 4 {
        encoder.dispatch_threadgroups(IHC_PRE_REDUCE_BLK4_KERNEL, shape.tokens.div_ceil(4), 1, 256)
    } else {
        encoder.dispatch_threadgroups(IHC_PRE_REDUCE_KERNEL, shape.tokens, 1, 256)
    }
}

/// Encode `ihc_post_scatter`: updates `x_4stream [T, 4, H]` in-place via `x[t, h] += branch_out[t] * post[t, h]`.
pub fn encode_ihc_post_scatter(
    encoder: &Encoder<'_>,
    tokens: usize,
    hidden_size: usize,
    x_4stream: &Buffer,
    branch_out: &Buffer,
    post: &Buffer,
) -> Result<(), GpuError> {
    if tokens == 0 || hidden_size == 0 {
        return Err(GpuError::Encode(
            "encode_ihc_post_scatter requires non-zero tokens and hidden_size".to_owned(),
        ));
    }
    check_min_bytes(
        x_4stream,
        tokens * IHC_NUM_STREAMS * hidden_size * size_of::<f32>(),
        "ihc_post_scatter x_4stream",
    )?;
    check_min_bytes(
        branch_out,
        tokens * hidden_size * size_of::<f32>(),
        "ihc_post_scatter branch_out",
    )?;
    check_min_bytes(
        post,
        tokens * IHC_NUM_STREAMS * size_of::<f32>(),
        "ihc_post_scatter post",
    )?;
    let params = IhcPostParams {
        tokens: tokens as u32,
        hidden_size: hidden_size as u32,
        branch_stride: hidden_size as u32,
        pad0: 0,
    };
    encoder.bind(0, x_4stream);
    encoder.bind(1, branch_out);
    encoder.bind(2, post);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(
        IHC_POST_SCATTER_KERNEL,
        hidden_size.div_ceil(1024),
        tokens,
        256,
    )
}

/// Encode `ihc_head_reduce`: collapses final `x_4stream [T, 4, H]` via `hc_head_fn [4, 4 * H]` -> `out [T, H]` FP32.
pub fn encode_ihc_head_reduce(
    encoder: &Encoder<'_>,
    shape: IhcShape,
    x_4stream: &Buffer,
    hc_head_fn: &Buffer,
    hc_head_scale: &Buffer,
    hc_head_base: &Buffer,
    out: &Buffer,
) -> Result<(), GpuError> {
    let flat_dim = IHC_NUM_STREAMS * shape.hidden_size;
    check_min_bytes(
        x_4stream,
        shape.tokens * flat_dim * size_of::<f32>(),
        "ihc_head_reduce x_4stream",
    )?;
    check_min_bytes(
        hc_head_fn,
        IHC_NUM_STREAMS * flat_dim * size_of::<f32>(),
        "ihc_head_reduce hc_head_fn",
    )?;
    check_min_bytes(
        hc_head_scale,
        size_of::<f32>(),
        "ihc_head_reduce hc_head_scale",
    )?;
    check_min_bytes(
        hc_head_base,
        IHC_NUM_STREAMS * size_of::<f32>(),
        "ihc_head_reduce hc_head_base",
    )?;
    check_min_bytes(
        out,
        shape.tokens * shape.hidden_size * size_of::<f32>(),
        "ihc_head_reduce out",
    )?;

    encoder.bind(0, x_4stream);
    encoder.bind(1, hc_head_fn);
    encoder.bind(2, hc_head_scale);
    encoder.bind(3, hc_head_base);
    encoder.bind(4, out);
    encoder.set_bytes(5, shape.to_params().as_bytes());
    encoder.dispatch_threadgroups(IHC_HEAD_REDUCE_KERNEL, shape.tokens, 1, 256)
}

/// Encode `ngram_per_head_norm`: per-head `RMSNorm(head_dim, eps)` * `lookup_per_head_norms` * `valid` -> FP32.
pub fn encode_ngram_per_head_norm(
    encoder: &Encoder<'_>,
    shape: NgramNormShape,
    row_dtype: NgramRowDtype,
    raw_rows: &Buffer,
    lookup_per_head_norms: &Buffer,
    valid_mask_u8: &Buffer,
    out_f32: &Buffer,
) -> Result<(), GpuError> {
    let total_rows = shape.tokens * shape.num_heads;
    let elems = total_rows * shape.head_dim;
    let elem_bytes = match row_dtype {
        NgramRowDtype::Bf16 => size_of::<u16>(),
        NgramRowDtype::F32 => size_of::<f32>(),
    };
    check_min_bytes(raw_rows, elems * elem_bytes, "ngram_per_head_norm raw_rows")?;
    check_min_bytes(
        lookup_per_head_norms,
        shape.num_heads * shape.head_dim * size_of::<f32>(),
        "ngram_per_head_norm lookup_per_head_norms",
    )?;
    check_min_bytes(
        valid_mask_u8,
        total_rows,
        "ngram_per_head_norm valid_mask_u8",
    )?;
    check_min_bytes(
        out_f32,
        elems * size_of::<f32>(),
        "ngram_per_head_norm out_f32",
    )?;

    encoder.bind(0, raw_rows);
    encoder.bind(1, lookup_per_head_norms);
    encoder.bind(2, valid_mask_u8);
    encoder.bind(3, out_f32);
    encoder.set_bytes(4, shape.to_params().as_bytes());
    let kernel = match row_dtype {
        NgramRowDtype::Bf16 => NGRAM_PER_HEAD_NORM_BF16_KERNEL,
        NgramRowDtype::F32 => NGRAM_PER_HEAD_NORM_F32_KERNEL,
    };
    encoder.dispatch_threadgroups(kernel, total_rows.div_ceil(8), 1, 256)
}

/// Encode `ngram_gate_apply_4stream`: sqrt-sign gated Engram residual injection across all 4 FP32 streams.
#[allow(clippy::too_many_arguments)]
pub fn encode_ngram_gate_apply_4stream(
    encoder: &Encoder<'_>,
    shape: NgramGateShape,
    x_4stream: &Buffer,
    key_projs: [&Buffer; 4],
    value_proj: &Buffer,
    kv_biases: Option<&Buffer>,
    norm_key: &Buffer,
    norm_query: &Buffer,
    unified_pre_gamma: &Buffer,
    unified_per_hc_scales: &Buffer,
    valid_mask_u8: &Buffer,
) -> Result<(), GpuError> {
    let h_bytes = shape.hidden_size * size_of::<f32>();
    let th_bytes = shape.tokens * h_bytes;
    check_min_bytes(
        x_4stream,
        IHC_NUM_STREAMS * th_bytes,
        "ngram_gate_apply x_4stream",
    )?;
    for (j, kp) in key_projs.iter().enumerate() {
        check_min_bytes(kp, th_bytes, &format!("ngram_gate_apply key_projs[{j}]"))?;
    }
    check_min_bytes(value_proj, th_bytes, "ngram_gate_apply value_proj")?;
    if let Some(b) = kv_biases {
        check_min_bytes(b, 5 * h_bytes, "ngram_gate_apply kv_biases")?;
    }
    check_min_bytes(
        norm_key,
        IHC_NUM_STREAMS * h_bytes,
        "ngram_gate_apply norm_key",
    )?;
    check_min_bytes(
        norm_query,
        IHC_NUM_STREAMS * h_bytes,
        "ngram_gate_apply norm_query",
    )?;
    check_min_bytes(
        unified_pre_gamma,
        h_bytes,
        "ngram_gate_apply unified_pre_gamma",
    )?;
    check_min_bytes(
        unified_per_hc_scales,
        IHC_NUM_STREAMS * h_bytes,
        "ngram_gate_apply unified_per_hc_scales",
    )?;
    check_min_bytes(
        valid_mask_u8,
        shape.tokens * shape.valid_heads,
        "ngram_gate_apply valid_mask_u8",
    )?;

    let bias_buf = kv_biases.unwrap_or(unified_pre_gamma);
    encoder.bind(0, x_4stream);
    encoder.bind(1, key_projs[0]);
    encoder.bind(2, key_projs[1]);
    encoder.bind(3, key_projs[2]);
    encoder.bind(4, key_projs[3]);
    encoder.bind(5, value_proj);
    encoder.bind(6, bias_buf);
    encoder.bind(7, norm_key);
    encoder.bind(8, norm_query);
    encoder.bind(9, unified_pre_gamma);
    encoder.bind(10, unified_per_hc_scales);
    encoder.bind(11, valid_mask_u8);
    encoder.set_bytes(12, shape.to_params(kv_biases.is_some()).as_bytes());
    encoder.dispatch_threadgroups(
        NGRAM_GATE_APPLY_4STREAM_KERNEL,
        IHC_NUM_STREAMS,
        shape.tokens,
        256,
    )
}

// ============================================================================
// Lagged Sinkhorn-20 4-Stream mHC & Direct 24-Head IQ4_NL Engram Gate
// ============================================================================

/// Shape and hyperparameters for [`encode_mhc_sinkhorn_mixes`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MhcSinkhornShape {
    pub tokens: usize,
    pub sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub hc_magnitude: f32,
}

impl MhcSinkhornShape {
    pub fn new(
        tokens: usize,
        sinkhorn_iters: usize,
        hc_eps: f32,
        hc_magnitude: f32,
    ) -> Result<Self, GpuError> {
        if tokens == 0 || sinkhorn_iters == 0 {
            return Err(GpuError::Encode(
                "MhcSinkhornShape requires non-zero tokens and sinkhorn_iters".to_owned(),
            ));
        }
        if !hc_eps.is_finite() || hc_eps < 0.0 || !hc_magnitude.is_finite() || hc_magnitude <= 0.0 {
            return Err(GpuError::Encode(
                "MhcSinkhornShape requires non-negative finite hc_eps and positive finite hc_magnitude"
                    .to_owned(),
            ));
        }
        Ok(Self {
            tokens,
            sinkhorn_iters,
            hc_eps,
            hc_magnitude,
        })
    }

    pub fn default_sinkhorn20(tokens: usize) -> Result<Self, GpuError> {
        Self::new(
            tokens,
            DEFAULT_MHC_SINKHORN_ITERS,
            DEFAULT_MHC_EPS,
            DEFAULT_MHC_MAGNITUDE,
        )
    }
}

/// Output element precision for [`encode_iq4_nl_unpack_rows`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Iq4NlOutDtype {
    F32,
    F16,
}

impl Iq4NlOutDtype {
    const fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => size_of::<f32>(),
            Self::F16 => size_of::<u16>(),
        }
    }
}

/// Shape descriptor for [`encode_engram_direct_gate_apply`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngramDirectGateShape {
    pub tokens: usize,
    pub hidden_size: usize,
    pub key_token_stride: usize,
    pub value_token_stride: usize,
    pub value_col_offset: usize,
    pub rms_eps: f32,
    pub gate_floor: f32,
}

impl EngramDirectGateShape {
    /// Separate contiguous `key [T, 4, H]` and `value [T, H]` buffers.
    pub fn separate_kv(
        tokens: usize,
        hidden_size: usize,
        rms_eps: f32,
        gate_floor: f32,
    ) -> Result<Self, GpuError> {
        let s = Self {
            tokens,
            hidden_size,
            key_token_stride: IHC_NUM_STREAMS * hidden_size,
            value_token_stride: hidden_size,
            value_col_offset: 0,
            rms_eps,
            gate_floor,
        };
        s.validate()?;
        Ok(s)
    }

    /// Zero-copy fused `kv [T, 5 * H]` buffer (`key` in `[0..4*H]`, `value` in `[4*H..5*H]`).
    pub fn fused_kv(
        tokens: usize,
        hidden_size: usize,
        rms_eps: f32,
        gate_floor: f32,
    ) -> Result<Self, GpuError> {
        let s = Self {
            tokens,
            hidden_size,
            key_token_stride: (IHC_NUM_STREAMS + 1) * hidden_size,
            value_token_stride: (IHC_NUM_STREAMS + 1) * hidden_size,
            value_col_offset: IHC_NUM_STREAMS * hidden_size,
            rms_eps,
            gate_floor,
        };
        s.validate()?;
        Ok(s)
    }

    fn validate(&self) -> Result<(), GpuError> {
        if self.tokens == 0 || self.hidden_size == 0 {
            return Err(GpuError::Encode(
                "EngramDirectGateShape requires non-zero tokens and hidden_size".to_owned(),
            ));
        }
        if self.key_token_stride < IHC_NUM_STREAMS * self.hidden_size {
            return Err(GpuError::Encode(
                "EngramDirectGateShape key_token_stride < 4 * hidden_size".to_owned(),
            ));
        }
        if self.value_col_offset + self.hidden_size > self.value_token_stride {
            return Err(GpuError::Encode(
                "EngramDirectGateShape value_col_offset + hidden_size > value_token_stride"
                    .to_owned(),
            ));
        }
        if !self.rms_eps.is_finite()
            || self.rms_eps <= 0.0
            || !self.gate_floor.is_finite()
            || self.gate_floor < 0.0
        {
            return Err(GpuError::Encode(
                "EngramDirectGateShape requires positive finite rms_eps and non-negative finite gate_floor"
                    .to_owned(),
            ));
        }
        Ok(())
    }
}

metal_params! {
    /// Mirrors `struct MhcSinkhornParams` in `crates/metal/kernels/nn_ihc_engram.metal`.
    struct MhcSinkhornParams {
        tokens: u32,
        sinkhorn_iters: u32,
        hc_eps: f32,
        hc_magnitude: f32,
    }
}

metal_params! {
    /// Mirrors `struct MhcCollapseParams` in `crates/metal/kernels/nn_ihc_engram.metal`.
    struct MhcCollapseParams {
        tokens: u32,
        hidden_size: u32,
        stream0_only: u32,
        pad0: u32,
    }
}

metal_params! {
    /// Mirrors `struct MhcPostCombineParams` in `crates/metal/kernels/nn_ihc_engram.metal`.
    struct MhcPostCombineParams {
        tokens: u32,
        hidden_size: u32,
        branch_stride: u32,
        pad0: u32,
    }
}

metal_params! {
    /// Mirrors `struct Iq4NlUnpackParams` in `crates/metal/kernels/nn_ihc_engram.metal`.
    struct Iq4NlUnpackParams {
        total_blocks: u32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }
}

metal_params! {
    /// Mirrors `struct EngramDirectGateParams` in `crates/metal/kernels/nn_ihc_engram.metal`.
    struct EngramDirectGateParams {
        tokens: u32,
        hidden_size: u32,
        key_token_stride: u32,
        value_token_stride: u32,
        value_col_offset: u32,
        has_keep: u32,
        rms_eps: f32,
        gate_floor: f32,
    }
}

const _: () = {
    assert!(size_of::<MhcSinkhornParams>() == 16);
    assert!(size_of::<MhcCollapseParams>() == 16);
    assert!(size_of::<MhcPostCombineParams>() == 16);
    assert!(size_of::<Iq4NlUnpackParams>() == 16);
    assert!(size_of::<EngramDirectGateParams>() == 32);
};

/// Compute `pre [T, 4]`, `post [T, 4]`, and Sinkhorn-`sinkhorn_iters` doubly-stochastic
/// `comb [T, 16]` (`[T, isrc=4, idst=4]`) from projected `mixes [T, 24]`, `hc_scale [3]`,
/// and `hc_base [24]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_mhc_sinkhorn_mixes(
    encoder: &Encoder<'_>,
    shape: MhcSinkhornShape,
    mixes_f32: &Buffer,
    hc_scale_f32: &Buffer,
    hc_base_f32: &Buffer,
    pre_out_f32: &Buffer,
    post_out_f32: &Buffer,
    comb_out_f32: &Buffer,
) -> Result<(), GpuError> {
    if shape.tokens == 0 || shape.sinkhorn_iters == 0 {
        return Err(GpuError::Encode(
            "encode_mhc_sinkhorn_mixes requires non-zero tokens and sinkhorn_iters".to_owned(),
        ));
    }
    check_min_bytes(
        mixes_f32,
        shape.tokens * 24 * size_of::<f32>(),
        "mhc_sinkhorn_mixes mixes_f32",
    )?;
    check_min_bytes(
        hc_scale_f32,
        3 * size_of::<f32>(),
        "mhc_sinkhorn_mixes hc_scale_f32",
    )?;
    check_min_bytes(
        hc_base_f32,
        24 * size_of::<f32>(),
        "mhc_sinkhorn_mixes hc_base_f32",
    )?;
    check_min_bytes(
        pre_out_f32,
        shape.tokens * IHC_NUM_STREAMS * size_of::<f32>(),
        "mhc_sinkhorn_mixes pre_out_f32",
    )?;
    check_min_bytes(
        post_out_f32,
        shape.tokens * IHC_NUM_STREAMS * size_of::<f32>(),
        "mhc_sinkhorn_mixes post_out_f32",
    )?;
    check_min_bytes(
        comb_out_f32,
        shape.tokens * 16 * size_of::<f32>(),
        "mhc_sinkhorn_mixes comb_out_f32",
    )?;

    let params = MhcSinkhornParams {
        tokens: shape.tokens as u32,
        sinkhorn_iters: shape.sinkhorn_iters as u32,
        hc_eps: shape.hc_eps,
        hc_magnitude: shape.hc_magnitude,
    };
    encoder.bind(0, mixes_f32);
    encoder.bind(1, hc_scale_f32);
    encoder.bind(2, hc_base_f32);
    encoder.bind(3, pre_out_f32);
    encoder.bind(4, post_out_f32);
    encoder.bind(5, comb_out_f32);
    encoder.set_bytes(6, params.as_bytes());
    encoder.dispatch_threadgroups(MHC_SINKHORN_MIXES_KERNEL, shape.tokens.div_ceil(4), 1, 128)
}

/// Collapse 4-stream `x [T, 4, H]` via `pre_weights [T, 4]` (`Some`), or extract
/// stream `0` (`None`, for layer 0 attention) into `out [T, H]`.
pub fn encode_mhc_pre_collapse(
    encoder: &Encoder<'_>,
    tokens: usize,
    hidden_size: usize,
    x_4stream: &Buffer,
    pre_weights: Option<&Buffer>,
    out_f32: &Buffer,
) -> Result<(), GpuError> {
    if tokens == 0 || hidden_size == 0 {
        return Err(GpuError::Encode(
            "encode_mhc_pre_collapse requires non-zero tokens and hidden_size".to_owned(),
        ));
    }
    check_min_bytes(
        x_4stream,
        tokens * IHC_NUM_STREAMS * hidden_size * size_of::<f32>(),
        "mhc_pre_collapse x_4stream",
    )?;
    if let Some(pw) = pre_weights {
        check_min_bytes(
            pw,
            tokens * IHC_NUM_STREAMS * size_of::<f32>(),
            "mhc_pre_collapse pre_weights",
        )?;
    }
    check_min_bytes(
        out_f32,
        tokens * hidden_size * size_of::<f32>(),
        "mhc_pre_collapse out_f32",
    )?;

    let pw_buf = pre_weights.unwrap_or(x_4stream);
    let params = MhcCollapseParams {
        tokens: tokens as u32,
        hidden_size: hidden_size as u32,
        stream0_only: u32::from(pre_weights.is_none()),
        pad0: 0,
    };
    encoder.bind(0, x_4stream);
    encoder.bind(1, pw_buf);
    encoder.bind(2, out_f32);
    encoder.set_bytes(3, params.as_bytes());
    encoder.dispatch_threadgroups(
        MHC_PRE_COLLAPSE_KERNEL,
        hidden_size.div_ceil(1024),
        tokens,
        256,
    )
}

/// Compute equal-weight 4-stream mean `0.25 * sum_{s=0..3} x[t, s, d]` -> `out [T, H]`.
pub fn encode_mhc_stream_mean(
    encoder: &Encoder<'_>,
    tokens: usize,
    hidden_size: usize,
    x_4stream: &Buffer,
    out_f32: &Buffer,
) -> Result<(), GpuError> {
    if tokens == 0 || hidden_size == 0 {
        return Err(GpuError::Encode(
            "encode_mhc_stream_mean requires non-zero tokens and hidden_size".to_owned(),
        ));
    }
    check_min_bytes(
        x_4stream,
        tokens * IHC_NUM_STREAMS * hidden_size * size_of::<f32>(),
        "mhc_stream_mean x_4stream",
    )?;
    check_min_bytes(
        out_f32,
        tokens * hidden_size * size_of::<f32>(),
        "mhc_stream_mean out_f32",
    )?;

    let params = MhcCollapseParams {
        tokens: tokens as u32,
        hidden_size: hidden_size as u32,
        stream0_only: 0,
        pad0: 0,
    };
    encoder.bind(0, x_4stream);
    encoder.bind(1, out_f32);
    encoder.set_bytes(2, params.as_bytes());
    encoder.dispatch_threadgroups(
        MHC_STREAM_MEAN_KERNEL,
        hidden_size.div_ceil(1024),
        tokens,
        256,
    )
}

/// Update 4-stream state via `x_out[t, idst, d] = branch_out[t, d] * post[t, idst]
/// + sum_{isrc=0..3} x_in[t, isrc, d] * comb[t, isrc * 4 + idst]` in FP32.
///
/// Safe for both in-place (`x_out == x_in`) and out-of-place (`x_out != x_in`).
#[allow(clippy::too_many_arguments)]
pub fn encode_mhc_post_combine(
    encoder: &Encoder<'_>,
    tokens: usize,
    hidden_size: usize,
    x_in_4stream: &Buffer,
    branch_out_f32: &Buffer,
    post_f32: &Buffer,
    comb_f32: &Buffer,
    x_out_4stream: &Buffer,
) -> Result<(), GpuError> {
    if tokens == 0 || hidden_size == 0 {
        return Err(GpuError::Encode(
            "encode_mhc_post_combine requires non-zero tokens and hidden_size".to_owned(),
        ));
    }
    let stream_bytes = tokens * IHC_NUM_STREAMS * hidden_size * size_of::<f32>();
    check_min_bytes(x_in_4stream, stream_bytes, "mhc_post_combine x_in_4stream")?;
    check_min_bytes(
        x_out_4stream,
        stream_bytes,
        "mhc_post_combine x_out_4stream",
    )?;
    check_min_bytes(
        branch_out_f32,
        tokens * hidden_size * size_of::<f32>(),
        "mhc_post_combine branch_out_f32",
    )?;
    check_min_bytes(
        post_f32,
        tokens * IHC_NUM_STREAMS * size_of::<f32>(),
        "mhc_post_combine post_f32",
    )?;
    check_min_bytes(
        comb_f32,
        tokens * 16 * size_of::<f32>(),
        "mhc_post_combine comb_f32",
    )?;

    let params = MhcPostCombineParams {
        tokens: tokens as u32,
        hidden_size: hidden_size as u32,
        branch_stride: hidden_size as u32,
        pad0: 0,
    };
    encoder.bind(0, x_in_4stream);
    encoder.bind(1, branch_out_f32);
    encoder.bind(2, post_f32);
    encoder.bind(3, comb_f32);
    encoder.bind(4, x_out_4stream);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(
        MHC_POST_COMBINE_KERNEL,
        hidden_size.div_ceil(1024),
        tokens,
        256,
    )
}

/// Unpack gathered raw GGML `IQ4_NL` blocks (`18 B -> 32` values, e.g. `T * 24` rows of
/// `144 B` = `T * 192` blocks -> `[T, 6144]`) directly into contiguous FP32 or FP16 activations.
pub fn encode_iq4_nl_unpack_rows(
    encoder: &Encoder<'_>,
    total_blocks: usize,
    out_dtype: Iq4NlOutDtype,
    raw_bytes: &Buffer,
    raw_offset_bytes: usize,
    out_buf: &Buffer,
) -> Result<(), GpuError> {
    if total_blocks == 0 {
        return Err(GpuError::Encode(
            "encode_iq4_nl_unpack_rows requires non-zero total_blocks".to_owned(),
        ));
    }
    let min_raw = raw_offset_bytes
        .checked_add(
            total_blocks
                .checked_mul(IQ4_NL_BLOCK_BYTES)
                .ok_or_else(|| GpuError::Encode("iq4_nl_unpack raw byte overflow".to_owned()))?,
        )
        .ok_or_else(|| GpuError::Encode("iq4_nl_unpack raw offset overflow".to_owned()))?;
    let min_out = total_blocks
        .checked_mul(IQ4_NL_BLOCK_VALUES)
        .and_then(|n| n.checked_mul(out_dtype.elem_bytes()))
        .ok_or_else(|| GpuError::Encode("iq4_nl_unpack output byte overflow".to_owned()))?;
    check_min_bytes(raw_bytes, min_raw, "iq4_nl_unpack raw_bytes")?;
    check_min_bytes(out_buf, min_out, "iq4_nl_unpack out_buf")?;

    let params = Iq4NlUnpackParams {
        total_blocks: total_blocks as u32,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    encoder.bind_at(0, raw_bytes, raw_offset_bytes);
    encoder.bind(1, out_buf);
    encoder.set_bytes(2, params.as_bytes());
    let kernel = match out_dtype {
        Iq4NlOutDtype::F32 => IQ4_NL_UNPACK_ROWS_F32_KERNEL,
        Iq4NlOutDtype::F16 => IQ4_NL_UNPACK_ROWS_F16_KERNEL,
    };
    encoder.dispatch_1d(kernel, total_blocks * 16)
}

/// Apply direct 4-stream Engram residual gate in-place on `x_4stream [T, 4, H]`
/// (no per-head lookup norm, no Conv1d).
#[allow(clippy::too_many_arguments)]
pub fn encode_engram_direct_gate_apply(
    encoder: &Encoder<'_>,
    shape: EngramDirectGateShape,
    x_4stream: &Buffer,
    key_f32: &Buffer,
    value_f32: &Buffer,
    engram_gate_f32: &Buffer,
    keep_f32: Option<&Buffer>,
) -> Result<(), GpuError> {
    shape.validate()?;
    let h_bytes = shape.hidden_size * size_of::<f32>();
    check_min_bytes(
        x_4stream,
        shape.tokens * IHC_NUM_STREAMS * h_bytes,
        "engram_direct_gate x_4stream",
    )?;
    let key_elems =
        (shape.tokens - 1) * shape.key_token_stride + IHC_NUM_STREAMS * shape.hidden_size;
    check_min_bytes(
        key_f32,
        key_elems * size_of::<f32>(),
        "engram_direct_gate key_f32",
    )?;
    let val_elems =
        (shape.tokens - 1) * shape.value_token_stride + shape.value_col_offset + shape.hidden_size;
    check_min_bytes(
        value_f32,
        val_elems * size_of::<f32>(),
        "engram_direct_gate value_f32",
    )?;
    check_min_bytes(
        engram_gate_f32,
        IHC_NUM_STREAMS * h_bytes,
        "engram_direct_gate engram_gate_f32",
    )?;
    if let Some(k) = keep_f32 {
        check_min_bytes(
            k,
            shape.tokens * size_of::<f32>(),
            "engram_direct_gate keep_f32",
        )?;
    }

    let keep_buf = keep_f32.unwrap_or(engram_gate_f32);
    let params = EngramDirectGateParams {
        tokens: shape.tokens as u32,
        hidden_size: shape.hidden_size as u32,
        key_token_stride: shape.key_token_stride as u32,
        value_token_stride: shape.value_token_stride as u32,
        value_col_offset: shape.value_col_offset as u32,
        has_keep: u32::from(keep_f32.is_some()),
        rms_eps: shape.rms_eps,
        gate_floor: shape.gate_floor,
    };
    encoder.bind(0, x_4stream);
    encoder.bind(1, key_f32);
    encoder.bind(2, value_f32);
    encoder.bind(3, engram_gate_f32);
    encoder.bind(4, keep_buf);
    encoder.set_bytes(5, params.as_bytes());
    encoder.dispatch_threadgroups(
        ENGRAM_DIRECT_GATE_APPLY_KERNEL,
        IHC_NUM_STREAMS,
        shape.tokens,
        256,
    )
}
