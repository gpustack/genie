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
